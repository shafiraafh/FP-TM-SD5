"""Melatih pipeline klasifikasi teks (supervised) dan menyimpan semua artefak untuk dashboard.

Contoh:
    python train.py --csv "PRDECT-ID Dataset.csv"                    # klasifikasi Sentiment (default)
    python train.py --csv "PRDECT-ID Dataset.csv" --target emotion   # klasifikasi Emotion (terpisah)
    python train.py --csv a.csv b.csv                                # beberapa CSV (kolom sama), mis. data yang berisi Neutral
    python train.py --csv "PRDECT-ID Dataset.csv" --quick            # grid kecil untuk uji cepat

Alur: bersihkan data -> split stratified 70/15/15 -> tuning tiap algoritma pada data VALIDASI
-> pilih model terbaik dari Macro F1 validasi -> evaluasi akhir di data TEST -> simpan artefak.
Data test tidak pernah dipakai untuk memilih model."""
import argparse
import datetime
import os
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, PredefinedSplit, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import (DATA_DIR, MIN_CLASS_COUNT, MODEL_DIR, SEED, SPLIT, TARGETS, TEXT_COL,
                    artifact_path, data_path)
from preprocessing import clean_text


# ------------------------------------------------------------------ data preparation
def read_csv_any(path):
    """Baca CSV dengan fallback encoding (utf-8, utf-8-sig, latin-1)."""
    last = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as e:
            last = e
    raise last


def load_frames(paths, target_col):
    """Gabungkan satu atau beberapa CSV. Setiap file wajib punya kolom teks dan kolom target."""
    frames = []
    for p in paths:
        f = read_csv_any(p)
        missing = [c for c in (TEXT_COL, target_col) if c not in f.columns]
        if missing:
            raise SystemExit(f"File {p} tidak punya kolom {missing}. Kolom yang ada: {list(f.columns)}")
        frames.append(f)
    return pd.concat(frames, ignore_index=True), list(frames[0].columns)


def prepare_data(raw, target_key):
    """Bersihkan data dan hitung log tiap tahap. Mengembalikan (dataframe, log, daftar_kelas).

    Tahap: raw -> hapus teks/label kosong dan label tidak valid -> hapus duplikat teks mentah
    -> hapus teks kosong setelah preprocessing -> hapus duplikat (dan kontradiksi label) pada teks bersih.
    Duplikat dihapus SEBELUM split agar ulasan yang sama tidak muncul di train dan test sekaligus."""
    tcfg = TARGETS[target_key]
    ycol, valid = tcfg["column"], tcfg["valid"]
    log = {"raw": len(raw), "missing_by_col": raw.isna().sum().to_dict(),
           "raw_class_counts": raw[ycol].value_counts(dropna=False).astype(int).to_dict()}
    df = raw.copy()

    blank = df[TEXT_COL].isna() | (df[TEXT_COL].astype(str).str.strip() == "") | df[ycol].isna()
    log["n_missing"] = int(blank.sum())
    df = df[~blank].copy()

    canon = {v.lower(): v for v in valid}
    df[ycol] = df[ycol].astype(str).str.strip().str.lower().map(canon)
    invalid = df[ycol].isna()
    log["n_invalid_label"] = int(invalid.sum())
    df = df[~invalid].copy()
    log["after_missing"] = len(df)

    n = len(df)
    df = df.drop_duplicates(subset=[TEXT_COL]).reset_index(drop=True)
    log["n_dup_raw"] = n - len(df)
    log["after_dup"] = len(df)

    df["clean"] = df[TEXT_COL].map(clean_text)
    n = len(df)
    df = df[df["clean"].str.len() > 0].reset_index(drop=True)
    log["n_empty_clean"] = n - len(df)
    log["after_preprocess"] = len(df)

    n = len(df)
    conflict = df.groupby("clean")[ycol].transform("nunique") > 1
    log["n_conflict_clean"] = int(conflict.sum())
    df = df[~conflict].drop_duplicates(subset=["clean"]).reset_index(drop=True)
    log["n_dup_clean"] = n - log["n_conflict_clean"] - len(df)
    log["final"] = len(df)

    counts = df[ycol].value_counts()
    classes = [c for c in valid if c in counts.index]
    too_small = [c for c in classes if counts[c] < MIN_CLASS_COUNT]
    if len(classes) < 2 or too_small:
        raise SystemExit(f"Kelas tidak cukup untuk dilatih. Jumlah per kelas: {counts.to_dict()} (minimum {MIN_CLASS_COUNT}).")
    log["class_counts"] = {c: int(counts[c]) for c in classes}
    return df, log, classes


def split_data(df, ycol):
    """Split stratified train/validation/test sesuai SPLIT. Mengembalikan tiga DataFrame."""
    tr_val, test = train_test_split(df, test_size=SPLIT[2], stratify=df[ycol], random_state=SEED)
    train, val = train_test_split(tr_val, test_size=SPLIT[1] / (SPLIT[0] + SPLIT[1]), stratify=tr_val[ycol], random_state=SEED)
    return train, val, test


# ------------------------------------------------------------------ model
def build_pipeline(clf):
    """TF-IDF (dengan preprocessing Indonesia di dalamnya) + classifier. Seluruh langkah di-fit hanya pada data latih."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)),
        ("clf", clf),
    ])


def model_specs(quick, n_jobs):
    """Daftar algoritma beserta grid hyperparameter. Parameter TF-IDF ikut di-tuning.

    SVM memakai LinearSVC yang dikalibrasi (CalibratedClassifierCV) agar punya predict_proba;
    kalibrasi dilakukan di dalam data latih saja."""
    ngram = [(1, 2)] if quick else [(1, 1), (1, 2)]
    min_df = [2] if quick else [2, 3]
    tf = {"tfidf__ngram_range": ngram, "tfidf__min_df": min_df}
    pick = (lambda full, small: small) if quick else (lambda full, small: full)
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000),
                                {**tf, "clf__C": pick([0.3, 1, 3, 10, 30], [1, 10]), "clf__class_weight": [None, "balanced"]}),
        "SVM (Linear)": (CalibratedClassifierCV(LinearSVC(random_state=SEED), method="sigmoid", cv=3),
                         {**tf, "clf__estimator__C": pick([0.1, 0.3, 1, 3], [0.3, 1]),
                          "clf__estimator__class_weight": [None, "balanced"]}),
        "Multinomial Naive Bayes": (MultinomialNB(), {**tf, "clf__alpha": pick([0.05, 0.1, 0.3, 1.0, 2.0], [0.1, 0.5])}),
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=n_jobs),
                          {**tf, "clf__n_estimators": [200 if quick else 300],
                           "clf__max_depth": [None] if quick else [None, 60], "clf__min_samples_leaf": [1, 2]}),
    }


def fmt_params(params):
    """Ubah dict parameter sklearn menjadi teks ringkas, mis. 'ngram_range=(1, 2), min_df=2, C=10'."""
    return ", ".join(f"{k.split('__')[-1]}={v}" for k, v in params.items())


def evaluate(pipe, X, y, classes):
    """Hitung seluruh metrik klasifikasi untuk satu split: accuracy, macro/weighted P-R-F1,
    classification report (per kelas), dan confusion matrix (baris = aktual, kolom = prediksi)."""
    pred = pipe.predict(X)
    out = {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=classes, average=avg, zero_division=0)
        out.update({f"{avg}_precision": float(p), f"{avg}_recall": float(r), f"{avg}_f1": float(f)})
    out["report"] = classification_report(y, pred, labels=classes, output_dict=True, zero_division=0)
    out["confusion"] = confusion_matrix(y, pred, labels=classes).tolist()
    out["majority_baseline"] = float(y.value_counts(normalize=True).max())
    return out


def tune_and_fit(name, estimator, grid, tr, va, ycol, classes, n_jobs):
    """Tuning satu algoritma pada data validasi, lalu fit ulang konfigurasi terbaik pada data latih saja.

    GridSearchCV memakai PredefinedSplit: tiap konfigurasi dilatih di train dan dinilai (Macro F1) di validation.
    refit=False, jadi data validation tidak ikut melatih model akhir dan test tidak tersentuh."""
    X = pd.concat([tr[TEXT_COL], va[TEXT_COL]]).reset_index(drop=True)
    y = pd.concat([tr[ycol], va[ycol]]).reset_index(drop=True)
    fold = np.r_[np.full(len(tr), -1), np.zeros(len(va), dtype=int)]
    gs = GridSearchCV(build_pipeline(estimator), grid, scoring="f1_macro", cv=PredefinedSplit(fold),
                      refit=False, n_jobs=n_jobs, error_score="raise")
    gs.fit(X, y)
    res = gs.cv_results_
    best = int(np.argmin(res["rank_test_score"]))
    history = [{"model": name, "params": fmt_params(p), "val_macro_f1": float(s), "fit_seconds": float(t),
                "selected": i == best} for i, (p, s, t) in enumerate(zip(res["params"], res["mean_test_score"], res["mean_fit_time"]))]
    pipe = clone(build_pipeline(estimator)).set_params(**res["params"][best])
    t0 = time.time()
    pipe.fit(tr[TEXT_COL], tr[ycol])
    return pipe, res["params"][best], history, time.time() - t0


def term_statistics(pipe, df, ycol, classes, k=15):
    """Kata paling khas tiap kelas pada data berlabel (deskriptif, bukan hasil clustering).

    'mean' = rata-rata bobot TF-IDF di kelas tsb. 'distinct' = selisih rata-rata bobot kelas tsb
    dengan rata-rata bobot di kelas lain, sehingga kata umum yang muncul di semua kelas turun peringkatnya."""
    tf = pipe.named_steps["tfidf"]
    terms = np.array(tf.get_feature_names_out())
    M = tf.transform(df[TEXT_COL])
    out = {}
    for c in classes:
        m = (df[ycol] == c).values
        mean_c = np.asarray(M[m].mean(axis=0)).ravel()
        mean_o = np.asarray(M[~m].mean(axis=0)).ravel()
        diff = mean_c - mean_o
        top_m, top_d = mean_c.argsort()[::-1][:k], diff.argsort()[::-1][:k]
        out[c] = {"mean": [(terms[i], float(mean_c[i])) for i in top_m],
                  "distinct": [(terms[i], float(diff[i])) for i in top_d]}
    return out


# ------------------------------------------------------------------ main
def main(a):
    """Jalankan seluruh proses training untuk satu target dan simpan artefak."""
    tcfg = TARGETS[a.target]
    ycol = tcfg["column"]
    raw, original_columns = load_frames(a.csv, ycol)
    print(f"[1/5] Data mentah: {len(raw)} baris, target = {ycol}")
    print("      Missing per kolom:", {k: v for k, v in raw.isna().sum().items() if v} or "tidak ada")

    df, log, classes = prepare_data(raw, a.target)
    print("      Jumlah data per tahap:", {k: log[k] for k in ("raw", "after_missing", "after_dup", "after_preprocess", "final")})
    print(f"      Dibuang: kosong={log['n_missing']}, label tidak valid={log['n_invalid_label']}, duplikat teks={log['n_dup_raw']}, "
          f"teks kosong setelah cleaning={log['n_empty_clean']}, duplikat teks bersih={log['n_dup_clean']}, label bertentangan={log['n_conflict_clean']}")
    print("      Distribusi kelas:", log["class_counts"])
    if a.target == "sentiment" and "Neutral" not in classes:
        print("      Catatan: tidak ada label Neutral di data, maka klasifikasi dijalankan sebagai binary.")

    train, val, test = split_data(df, ycol)
    split_of = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        for i in part.index:
            split_of[i] = name
    df["split"] = df.index.map(split_of)
    split_counts = {n: {c: int((p[ycol] == c).sum()) for c in classes} for n, p in (("train", train), ("val", val), ("test", test))}
    print(f"[2/5] Split stratified: train={len(train)}, validation={len(val)}, test={len(test)}")

    print("[3/5] Tuning pada data validasi (metrik: Macro F1)")
    models, history, fitted = {}, [], {}
    for name, (est, grid) in model_specs(a.quick, a.n_jobs).items():
        t0 = time.time()
        pipe, params, hist, fit_sec = tune_and_fit(name, est, grid, train, val, ycol, classes, a.n_jobs)
        fitted[name] = pipe
        history += hist
        models[name] = {"best_params": fmt_params(params), "n_configs": len(hist), "fit_seconds": fit_sec,
                        "val": evaluate(pipe, val[TEXT_COL], val[ycol], classes),
                        "test": evaluate(pipe, test[TEXT_COL], test[ycol], classes)}
        v = models[name]["val"]
        print(f"      {name:<26} val macroF1={v['macro_f1']:.4f}  acc={v['accuracy']:.4f}  ({len(hist)} konfigurasi, {time.time() - t0:.0f}s)  {models[name]['best_params']}")

    # Pemilihan model HANYA dari validasi. Test dihitung untuk pelaporan, tidak dipakai memilih.
    best_name = max(models, key=lambda n: (models[n]["val"]["macro_f1"], models[n]["val"]["accuracy"]))
    best = fitted[best_name]
    print(f"[4/5] Model terbaik (validasi): {best_name}")
    t = models[best_name]["test"]
    print(f"      Test: accuracy={t['accuracy']:.4f}, macro F1={t['macro_f1']:.4f}, weighted F1={t['weighted_f1']:.4f}")

    proba = best.predict_proba(df[TEXT_COL])
    df["predicted"] = best.classes_[proba.argmax(axis=1)]
    df["confidence"] = proba.max(axis=1)
    terms = term_statistics(best, df, ycol, classes)

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    tf = best.named_steps["tfidf"]
    artifacts = {
        "version": 2, "target": a.target, "target_column": ycol, "text_column": TEXT_COL, "classes": classes,
        "pipeline": best, "best_model": best_name, "best_params": models[best_name]["best_params"],
        "config": {"seed": SEED, "split": SPLIT, "selection_metric": "macro_f1 (validation)", "quick": a.quick,
                   "tfidf": {"ngram_range": tf.ngram_range, "min_df": tf.min_df, "max_df": tf.max_df, "sublinear_tf": tf.sublinear_tf,
                             "vocabulary_size": len(tf.vocabulary_)}},
        "metrics": {"val": models[best_name]["val"], "test": models[best_name]["test"]},
        "models": models, "history": history, "log": log,
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)}, "split_counts": split_counts,
        "term_stats": terms, "original_columns": original_columns,
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }
    joblib.dump(artifacts, artifact_path(a.target))
    df.to_csv(data_path(a.target), index=False)
    print(f"[5/5] Tersimpan: {artifact_path(a.target)}, {data_path(a.target)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Training klasifikasi teks PRDECT-ID")
    ap.add_argument("--csv", nargs="+", required=True, help="Satu atau beberapa file CSV dengan kolom 'Customer Review' dan kolom target")
    ap.add_argument("--target", choices=list(TARGETS), default="sentiment", help="Target klasifikasi (dilatih terpisah)")
    ap.add_argument("--quick", action="store_true", help="Grid hyperparameter kecil untuk uji cepat")
    ap.add_argument("--n-jobs", type=int, default=-1, help="Jumlah proses paralel untuk GridSearchCV")
    main(ap.parse_args())
