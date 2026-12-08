"""Melatih pipeline clustering dan menyimpan semua artefak untuk Streamlit.
Jalankan: python train.py --csv "PRDECT-ID Dataset.csv" --k 5
Opsi --search-k memilih k lewat silhouette (metrik internal, bukan ground truth)."""
import argparse, os
import joblib, numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (silhouette_score, davies_bouldin_score, normalized_mutual_info_score,
                             adjusted_rand_score, homogeneity_completeness_v_measure)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from preprocessing import clean_text

TEXT, SEED = "Customer Review", 42


def build(k):
    return make_pipeline(
        TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True),
        TruncatedSVD(n_components=100, random_state=SEED),
        Normalizer(copy=False),
        KMeans(n_clusters=k, n_init=10, random_state=SEED),
    )


def main(a):
    try:
        df = pd.read_csv(a.csv)
    except UnicodeDecodeError:
        df = pd.read_csv(a.csv, encoding="latin-1")
    log = {"raw": len(df)}
    df = df.dropna(subset=[TEXT]); log["drop_nan"] = len(df)
    df = df.drop_duplicates(subset=[TEXT]).reset_index(drop=True); log["drop_dup"] = len(df)
    df["clean"] = df[TEXT].map(clean_text)
    df = df[df["clean"].str.len() > 0].reset_index(drop=True); log["final"] = len(df)
    print("Jumlah data per tahap:", log)

    k = a.k
    if a.search_k:
        scores = {}
        for kk in range(2, 16):
            p = build(kk).fit(df[TEXT])
            X = p[:-1].transform(df[TEXT])
            scores[kk] = silhouette_score(X, p[-1].labels_, metric="cosine")
            print(f"k={kk} silhouette={scores[kk]:.4f}")
        k = max(scores, key=scores.get)
    pipe = build(k).fit(df[TEXT])
    X = pipe[:-1].transform(df[TEXT])
    df["cluster"] = pipe[-1].labels_

    metrics = {"k": k, "n_docs": len(df),
               "silhouette": silhouette_score(X, df["cluster"], metric="cosine"),
               "davies_bouldin": davies_bouldin_score(X, df["cluster"])}
    for gt in ["Emotion", "Sentiment", "Category"]:
        if gt in df:
            h, c, v = homogeneity_completeness_v_measure(df[gt], df["cluster"])
            metrics[gt] = {"NMI": normalized_mutual_info_score(df[gt], df["cluster"]),
                           "ARI": adjusted_rand_score(df[gt], df["cluster"]),
                           "Homogeneity": h, "Completeness": c, "V-measure": v}

    # top terms per cluster dari rata-rata TF-IDF
    tfidf = pipe[0]; terms = np.array(tfidf.get_feature_names_out())
    M = tfidf.transform(df[TEXT]); top = {}
    for c in range(k):
        mean = np.asarray(M[(df["cluster"] == c).values].mean(axis=0)).ravel()
        top[c] = terms[mean.argsort()[::-1][:10]].tolist()

    # koordinat 2D untuk scatter
    sample = df.sample(min(2500, len(df)), random_state=SEED).copy()
    xy = PCA(n_components=2, random_state=SEED).fit_transform(pipe[:-1].transform(sample[TEXT]))
    sample["x"], sample["y"] = xy[:, 0], xy[:, 1]

    os.makedirs("models", exist_ok=True); os.makedirs("data/processed", exist_ok=True)
    joblib.dump({"pipeline": pipe, "top_terms": top, "metrics": metrics, "log": log}, "models/artifacts.joblib")
    df.to_csv("data/processed/clustered.csv", index=False)
    sample[["x", "y", "cluster", TEXT]].to_csv("data/processed/scatter.csv", index=False)
    print("Selesai. Metrik:", metrics)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--search-k", action="store_true")
    main(ap.parse_args())
