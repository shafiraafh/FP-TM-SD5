"""Tokopedia Review Intelligence: dashboard Streamlit untuk Text Classification (PRDECT-ID).
Jalankan: streamlit run app.py
Butuh hasil train.py: models/<target>_artifacts.joblib dan data/processed/<target>_classified.csv.
Dashboard ini hanya membaca model dan data yang sudah ada. Tidak ada training ulang."""
import datetime
import html
import io
import os
import re

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

import ui
from config import DEFAULT_TARGET, TARGETS, TEXT_COL, artifact_path, data_path
from preprocessing import NEGATIONS, clean_text  # clean_text wajib diimpor agar pipeline bisa di-unpickle
from ui import card, card_title, chips, empty_state, ff, fi, kpi, note, pct, pill, show

TEXT = TEXT_COL
REQUIRED_KEYS = {"pipeline", "classes", "target_column", "best_model", "metrics", "models", "log", "split_sizes",
                 "split_counts", "term_stats", "history", "config"}

st.set_page_config(page_title="Tokopedia Review Intelligence", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()
fragment = getattr(st, "fragment", lambda f: f)

AVAILABLE = [t for t in TARGETS if os.path.exists(artifact_path(t)) and os.path.exists(data_path(t))]
if not AVAILABLE:
    ui.page_head("Setup", "Model artifacts not found",
                 "Run <code>python train.py --csv &quot;PRDECT-ID Dataset.csv&quot;</code> first, then reload this page.")
    st.stop()
if st.session_state.get("target") not in AVAILABLE:
    st.session_state["target"] = DEFAULT_TARGET if DEFAULT_TARGET in AVAILABLE else AVAILABLE[0]
TARGET = st.session_state["target"]
STAMP = (os.path.getmtime(artifact_path(TARGET)), os.path.getmtime(data_path(TARGET)))


# ================================================================== data & model
@st.cache_resource(show_spinner="Loading model and data")
def load_bundle(target, stamp):
    """Muat artefak model dan CSV hasil training. Mengembalikan (artefak, dataframe, pesan_error)."""
    try:
        art = joblib.load(artifact_path(target))
        df = pd.read_csv(data_path(target))
    except Exception as e:  # noqa: BLE001
        return None, None, f"{type(e).__name__}: {e}"
    if not isinstance(art, dict) or REQUIRED_KEYS - set(art):
        return None, None, ("The artifact file does not hold complete classification results. It may come from the old clustering version. "
                            "Run train.py again.")
    tcol = art["target_column"]
    if tcol not in df or "split" not in df:
        return None, None, f"CSV hasil training tidak punya kolom '{tcol}' atau 'split'. Jalankan ulang train.py."
    df[tcol] = df[tcol].astype(str)
    df["clean"] = df["clean"].fillna("").astype(str) if "clean" in df else df[TEXT].map(clean_text)
    if "Customer Rating" in df:
        df["Customer Rating"] = pd.to_numeric(df["Customer Rating"], errors="coerce")
    return art, df, None


art, df, load_err = load_bundle(TARGET, STAMP)
if load_err:
    ui.page_head("Setup", "Could not load the model artifacts", html.escape(load_err))
    st.stop()

pipe, classes, log, models = art["pipeline"], list(art["classes"]), art["log"], art["models"]
TCOL, TL = art["target_column"], TARGETS[TARGET]["label"]
tl = TL.lower()
BEST, metrics = art["best_model"], art["metrics"]["test"]
COLOR = {c: ui.class_color(TARGET, c, i) for i, c in enumerate(classes)}
MCOLOR = {m: ui.MODEL_COLORS[i % len(ui.MODEL_COLORS)] for i, m in enumerate(models)}
LABEL_COLS = [c for c in ("Sentiment", "Emotion", "Category") if c in df]
HAS_PRED = "predicted" in df
IS_PROB = hasattr(pipe, "predict_proba")
SPLIT_NAMES = {"train": "Training", "val": "Validation", "test": "Testing"}
SPLIT_COLORS = {"train": ui.GREEN, "val": ui.BLUE, "test": ui.ORANGE}
counts = df[TCOL].value_counts().reindex(classes).fillna(0).astype(int)


# ================================================================== inference
def class_scores(pipeline, texts):
    """Skor tiap kelas untuk daftar teks. Memakai predict_proba bila ada; jika tidak, decision_function
    (skor margin, BUKAN probabilitas). Mengembalikan (DataFrame berkolom kelas sesuai urutan dashboard, is_probability)."""
    texts = [str(t) for t in texts]
    cls = list(pipeline.classes_)
    if hasattr(pipeline, "predict_proba"):
        S, is_prob = np.asarray(pipeline.predict_proba(texts)), True
    else:
        S, is_prob = np.asarray(pipeline.decision_function(texts)), False
        if S.ndim == 1:
            S = np.c_[-S, S]
    return pd.DataFrame(S, columns=cls)[classes], is_prob


def predict_df(texts):
    """Prediksi untuk banyak teks: kolom predicted, confidence, dan p_<kelas>.
    Confidence = probabilitas tertinggi; bila model tanpa probabilitas, selisih skor tertinggi dan kedua."""
    S, is_prob = class_scores(pipe, texts)
    if is_prob:
        conf = S.max(axis=1)
    else:
        srt = np.sort(S.values, axis=1)
        conf = pd.Series(srt[:, -1] - srt[:, -2], index=S.index)
    out = pd.DataFrame({"predicted": S.idxmax(axis=1), "confidence": conf})
    return pd.concat([out, S.add_prefix("p_")], axis=1)


@st.cache_data(show_spinner="Classifying reviews")
def cached_predict(texts, target, stamp):
    """Versi ter-cache dari predict_df. target dan stamp hanya menjadi kunci cache agar hasil model lama tidak terpakai."""
    return predict_df(list(texts))


def word_influence(text, pred, max_words=150):
    """Seberapa besar tiap kata menopang kelas prediksi, lewat oklusi: buang satu kata, lihat penurunan skor kelas itu.
    Skor diukur dalam log-odds (bukan probabilitas mentah) agar tetap berubah ketika probabilitas sudah mendekati 100%.
    Mengembalikan (potongan_teks, daftar_penurunan) atau (potongan_teks, None) bila teks terlalu panjang."""
    parts = re.split(r"(\w+)", text)
    idx = list(range(1, len(parts), 2))
    if not idx or len(idx) > max_words:
        return parts, None
    variants = []
    for i in idx:
        q = parts.copy()
        q[i] = ""
        variants.append("".join(q))
    S, is_prob = class_scores(pipe, [text] + variants)
    s = S[pred].to_numpy(dtype=float)
    if is_prob:
        s = np.clip(s, 1e-6, 1 - 1e-6)
        s = np.log(s / (1 - s))
    return parts, (s[0] - s[1:]).tolist()


def read_csv_upload(up):
    """Baca CSV unggahan dengan beberapa encoding dan deteksi pemisah. Melempar ValueError dengan pesan yang jelas."""
    raw = up.getvalue()
    if not raw.strip():
        raise ValueError("The file is empty.")
    last = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            d = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=enc)
            if d.empty or len(d.columns) == 0:
                raise ValueError("The file has no data rows.")
            return d
        except UnicodeDecodeError as e:
            last = e
        except pd.errors.ParserError as e:
            raise ValueError(f"Could not parse the CSV: {e}") from e
    raise ValueError(f"Could not decode the file: {last}")


# ================================================================== helper tampilan
@st.cache_data(show_spinner=False)
def wc_image(target, cls, color, stamp):
    """Word cloud dari teks bersih satu kelas. Argumen dipakai sebagai kunci cache."""
    text = " ".join(df.loc[df[TCOL] == cls, "clean"])
    return WordCloud(width=900, height=460, mode="RGBA", background_color=None, max_words=60, color_func=lambda *a, **k: color,
                     prefer_horizontal=0.95, relative_scaling=0.5, collocations=False).generate(text).to_image()


@st.cache_data(show_spinner=False)
def class_profile(target, stamp):
    """Karakteristik teks per kelas: panjang ulasan, panjang teks bersih, rating, dan porsi ulasan yang memuat negasi."""
    d = df
    neg = d["clean"].map(lambda s: any(t in NEGATIONS for t in s.split()))
    rows = {"Avg. words per review": d[TEXT].astype(str).str.split().str.len(),
            "Avg. words after cleaning": d["clean"].str.split().str.len(),
            "Avg. characters": d[TEXT].astype(str).str.len(),
            "Reviews with negation (%)": neg.astype(float) * 100}
    if "Customer Rating" in d:
        rows["Avg. customer rating"] = d["Customer Rating"]
    prof = pd.DataFrame({k: v.groupby(d[TCOL]).mean() for k, v in rows.items()}).reindex(classes)
    return prof


def tags(row):
    """HTML tag kecil berisi label lain dan rating untuk satu baris data."""
    out = ""
    for k in ("Sentiment", "Emotion"):
        if k != TCOL and k in row and pd.notna(row[k]):
            out += f'<span class="tag">{html.escape(str(row[k]))}</span>'
    r = row.get("Customer Rating")
    if r is not None and pd.notna(r):
        out += f'<span class="tag">rating {int(r)}</span>'
    return out


def review_card(row):
    """HTML kartu ulasan dengan label aktual sebagai badge."""
    c = row[TCOL]
    return (f'<div class="review" style="border-left-color:{COLOR.get(c, ui.GREY)}">{html.escape(str(row[TEXT]))}'
            f'<div class="meta-line">{pill(f"Actual: {c}", COLOR.get(c, ui.GREY))}{tags(row)}</div></div>')


def class_select(key, label):
    """Pilihan kelas yang bertahan saat pindah halaman."""
    if st.session_state.get("class_sel") not in classes:
        st.session_state["class_sel"] = classes[0]
    if st.session_state.get(f"{key}_w") not in classes:
        st.session_state[f"{key}_w"] = st.session_state["class_sel"]
    return st.selectbox(label, classes, key=f"{key}_w",
                        on_change=lambda: st.session_state.update(class_sel=st.session_state[f"{key}_w"]))


def hbar(labels, values, colors, text, h, x_max=None):
    """Bar horizontal sederhana dengan label nilai di ujung batang."""
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors, text=text, textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(showticklabels=False, range=[0, (x_max if x_max is not None else max(values)) * 1.2 or 1])
    show(fig, h)


# ================================================================== sidebar & navigasi
PAGES = ["Overview", "Classification Exploration", "Review Analyzer", "Model Evaluation", "Data Explorer"]
st.session_state.setdefault("page", PAGES[0])


def go_to(p):
    """Pindah halaman aktif."""
    st.session_state["page"] = p


with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">T</div><div><div class="name">Review Intelligence</div>'
                '<div class="sub">Text Classification · PRDECT-ID</div></div></div><div class="nav-label">Dashboard</div>',
                unsafe_allow_html=True)
    for p in PAGES:
        ui.nav_button(p, f"nav_{p}", st.session_state["page"] == p, lambda p=p: go_to(p))
    if len(AVAILABLE) > 1:
        st.markdown('<div class="nav-label" style="margin-top:1.2rem">Classification target</div>', unsafe_allow_html=True)
        st.selectbox("Classification target", AVAILABLE, key="target", label_visibility="collapsed",
                     format_func=lambda t: TARGETS[t]["label"])
    st.markdown('<div class="side-note"><b>Dataset</b><br>PRDECT-ID, Tokopedia product reviews in Indonesian. Source: '
                '<a href="https://data.mendeley.com/datasets/574v66hf2v/1" target="_blank">Mendeley Data</a>.<br><br>'
                'The model learns from labeled reviews (train), is tuned on validation data, and gets its final score on a held-out test set.</div>',
                unsafe_allow_html=True)


# ================================================================== PAGE 1: OVERVIEW
def page_overview():
    """Ringkasan data, split, dan performa model terbaik."""
    ui.page_head("Overview", "Tokopedia Review Intelligence",
                 f"Understanding customer {tl} from Indonesian e-commerce reviews through supervised machine learning.")
    cfg = art["config"]["tfidf"]
    trained = datetime.datetime.fromtimestamp(os.path.getmtime(artifact_path(TARGET))).strftime("%d %b %Y, %H:%M")
    sp = art["config"]["split"]
    meta = [("Dataset", "PRDECT-ID (Mendeley Data)"), ("Target", f"{TL} · {len(classes)} classes"),
            ("Method", f"TF-IDF → {BEST}"),
            ("Config", f"n-gram {cfg['ngram_range'][0]}-{cfg['ngram_range'][1]} · min_df {cfg['min_df']} · "
                       f"split {round(sp[0] * 100)}/{round(sp[1] * 100)}/{round(sp[2] * 100)} · seed {art['config']['seed']}"),
            ("Model file updated", trained)]
    st.markdown('<div class="meta-row">' + "".join(f'<span class="meta"><b>{a}</b>{b}</span>' for a, b in meta) + "</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.markdown(kpi("Total reviews analyzed", fi(log["final"]), "after cleaning and deduplication"), unsafe_allow_html=True)
    c2.markdown(kpi("Total training data", fi(art["split_sizes"]["train"]), f"{round(sp[0] * 100)}% of the final data"), unsafe_allow_html=True)
    c3.markdown(kpi(f"Number of {tl} classes", len(classes), " · ".join(classes)), unsafe_allow_html=True)
    c4, c5, c6 = st.columns(3)
    c4.markdown(kpi("Best model", BEST, "chosen by validation Macro F1"), unsafe_allow_html=True)
    c5.markdown(kpi("Test accuracy", pct(metrics["accuracy"]), f"{fi(metrics['n'])} held-out reviews"), unsafe_allow_html=True)
    c6.markdown(kpi("Macro F1-score", ff(metrics["macro_f1"]), "test set · every class counts equally"), unsafe_allow_html=True)

    left, right = st.columns([1.15, 1])
    with left, card("flow"):
        card_title("Data processing overview", "Number of reviews at each stage of data preparation.")
        stages = [("Raw dataset", log["raw"]), ("After missing-value removal", log["after_missing"]),
                  ("After duplicate removal", log["after_dup"]), ("After text preprocessing", log["after_preprocess"]),
                  ("Final dataset", log["final"])]
        hbar([a for a, _ in stages], [b for _, b in stages], [ui.GREY] * (len(stages) - 1) + [ui.GREEN], [fi(b) for _, b in stages], 300)
        st.caption(f"Removed: {fi(log['n_missing'] + log['n_invalid_label'])} missing or invalid · {fi(log['n_dup_raw'])} duplicate reviews · "
                   f"{fi(log['n_empty_clean'])} empty after cleaning · {fi(log['n_dup_clean'] + log['n_conflict_clean'])} duplicate cleaned texts.")
    with right, card("donut"):
        card_title(f"{TL} distribution", f"Share of reviews per {tl} class in the final dataset.")
        fig = go.Figure(go.Pie(labels=classes, values=counts.values, hole=0.62, sort=False,
                               marker=dict(colors=[COLOR[c] for c in classes], line=dict(color="#fff", width=2)),
                               textinfo="percent", hovertemplate="%{label}: %{value} reviews (%{percent})<extra></extra>"))
        fig.add_annotation(text=f"<b>{fi(counts.sum())}</b><br>reviews", showarrow=False, font=dict(size=14))
        fig.update_layout(legend=dict(orientation="v", x=1.0, y=0.5))
        show(fig, 300)

    left, right = st.columns([1, 1.4])
    sizes = art["split_sizes"]
    with left, card("split"):
        card_title("Dataset split distribution", "Stratified split. Test data is never used for tuning.")
        keys = list(SPLIT_NAMES)
        fig = go.Figure(go.Bar(x=[SPLIT_NAMES[k] for k in keys], y=[sizes[k] for k in keys], marker_color=[SPLIT_COLORS[k] for k in keys],
                               text=[f"{fi(sizes[k])}<br>{pct(sizes[k] / sum(sizes.values()))}" for k in keys], textposition="outside"))
        fig.update_yaxes(showgrid=False, showticklabels=False, range=[0, max(sizes.values()) * 1.25])
        show(fig, 320)
    with right, card("splitcmp"):
        card_title(f"{TL} distribution by split", "Share of each class inside training, validation, and testing. Similar bars mean the split is stratified.")
        fig = go.Figure()
        for c in classes:
            share = [art["split_counts"][k][c] / sizes[k] for k in keys]
            fig.add_bar(x=[SPLIT_NAMES[k] for k in keys], y=share, name=c, marker_color=COLOR[c], text=[pct(s) for s in share], textposition="outside",
                        customdata=[art["split_counts"][k][c] for k in keys], hovertemplate="%{x}, " + c + ": %{customdata} reviews (%{y:.1%})<extra></extra>")
        fig.update_layout(barmode="group")
        fig.update_yaxes(tickformat=".0%", range=[0, max(counts / counts.sum()) * 1.25])
        show(fig, 320)

    st.markdown('<div class="card-title" style="margin:.4rem 0 .7rem">Highlight insights</div>', unsafe_allow_html=True)
    big, small = counts.idxmax(), counts.idxmin()
    ratio = counts.max() / max(counts.min(), 1)
    level = "mild" if ratio < 1.5 else "moderate" if ratio < 3 else "strong"
    ins = [(f"Most frequent {tl}", big, f"{fi(counts[big])} reviews, {pct(counts[big] / counts.sum())} of the data."),
           (f"Least frequent {tl}", small, f"{fi(counts[small])} reviews, {pct(counts[small] / counts.sum())} of the data."),
           ("Class imbalance", f"{ratio:.2f}×", f"Largest class has {ratio:.2f} times as many reviews as the smallest: {level} imbalance."),
           ("Total reviews analyzed", fi(log["final"]), f"From {fi(log['raw'])} raw rows in the dataset.")]
    for col, (a, b, c_) in zip(st.columns(len(ins)), ins):
        col.markdown(ui.insight(a, b, c_), unsafe_allow_html=True)
    base = metrics["majority_baseline"]
    extra = " Neutral is not shown because the dataset has no Neutral label." if TARGET == "sentiment" and "Neutral" not in classes else ""
    note(f"A model that always guesses the most frequent class would reach {pct(base)} accuracy on the test set; "
         f"{BEST} reaches {pct(metrics['accuracy'])} with Macro F1 {ff(metrics['macro_f1'])}.{extra}")


# ================================================================== PAGE 2: CLASSIFICATION EXPLORATION
def page_exploration():
    """Eksplorasi pola kata dan karakteristik teks pada data berlabel."""
    ui.page_head("Classification Exploration", f"Explore each {tl} class",
                 "This page explores word patterns in reviews that already have a label. It does not look for new groups; "
                 "the classes come from the dataset annotations the model learns from.")
    with card("select"):
        a, b = st.columns([1, 3])
        with a:
            c = class_select("expl", f"{TL} class")
        sub = df[df[TCOL] == c]
        ts = art["term_stats"][c]
        with b:
            st.markdown(f'<div class="small-label">Most distinctive words of {html.escape(c)}</div>{chips([t for t, _ in ts["distinct"][:10]])}',
                        unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi(f"{TL} class", c, "selected"), unsafe_allow_html=True)
    k2.markdown(kpi("Total reviews", fi(len(sub)), "with this actual label"), unsafe_allow_html=True)
    k3.markdown(kpi("Proportion", pct(len(sub) / len(df)), "of all reviews"), unsafe_allow_html=True)
    if "Customer Rating" in df and sub["Customer Rating"].notna().any():
        k4.markdown(kpi("Avg. customer rating", ff(sub["Customer Rating"].mean(), 2), f"all data: {ff(df['Customer Rating'].mean(), 2)}"), unsafe_allow_html=True)
    else:
        k4.markdown(kpi("Avg. customer rating", "n/a", "column not available"), unsafe_allow_html=True)

    l, r = st.columns([1.3, 1])
    with l, card("dist"):
        card_title(f"{TL} distribution", f"Number of reviews per {tl} class. The selected class is fully colored.")
        fig = go.Figure(go.Bar(x=classes, y=counts.values, text=[fi(v) for v in counts.values], textposition="outside",
                               marker_color=[COLOR[x] if x == c else ui.hex_rgba(COLOR[x], .35) for x in classes]))
        fig.update_yaxes(showgrid=False, showticklabels=False, range=[0, counts.max() * 1.18])
        show(fig, 300)
    with r, card("prop"):
        card_title(f"{TL} proportion", "Share of all labeled reviews.")
        fig = go.Figure(go.Pie(labels=classes, values=counts.values, hole=0.6, sort=False, textinfo="percent",
                               marker=dict(colors=[COLOR[x] for x in classes], line=dict(color="#fff", width=2)),
                               pull=[0.04 if x == c else 0 for x in classes]))
        fig.update_layout(legend=dict(orientation="v", x=1.0, y=0.5))
        show(fig, 300)

    l, r = st.columns(2)
    with l, card("wc"):
        card_title("Word cloud", f"Built from the preprocessed text of reviews labeled {html.escape(c)}.")
        st.image(wc_image(TARGET, c, COLOR[c], STAMP))
    with r, card("terms"):
        card_title("Top words by TF-IDF", "Weights come from the trained TF-IDF vectorizer, computed over the labeled reviews of this class.")
        mode = st.radio("Rank words by", ["Most distinctive", "Highest mean weight"], horizontal=True, key="term_mode",
                        help="Distinctive = mean TF-IDF weight in this class minus the mean in the other classes. "
                             "It pushes down common words that appear in every class.")
        items = ts["distinct" if mode == "Most distinctive" else "mean"][:10]
        hbar([t for t, _ in items], [w for _, w in items], COLOR[c], [ff(w) for _, w in items], 300)

    with card("profile"):
        card_title("Text characteristics by class", "Average properties of the reviews in each class, from the labeled data.")
        prof = class_profile(TARGET, STAMP)
        a, b = st.columns([1, 1.2])
        metric = a.selectbox("Characteristic", list(prof.columns), key="prof_metric")
        fig = go.Figure(go.Bar(x=classes, y=prof[metric].values, marker_color=[COLOR[x] for x in classes],
                               text=[ff(v, 1) for v in prof[metric].values], textposition="outside"))
        fig.update_yaxes(showgrid=False, showticklabels=False, range=[0, prof[metric].max() * 1.2])
        with b:
            show(fig, 280)
        with a:
            st.dataframe(prof.round(2), height=38 * (len(prof) + 1) + 3,
                         column_config={k: st.column_config.NumberColumn(k, format="%.2f") for k in prof.columns})

    with card("cmp"):
        card_title("Distinctive words side by side", "Top 10 most distinctive words of every class.")
        kw = pd.DataFrame({x: [t for t, _ in art["term_stats"][x]["distinct"][:10]] for x in classes}, index=range(1, 11))
        kw.index.name = "Rank"
        st.dataframe(kw, height=390)

    st.markdown('<div class="card-title" style="margin:.4rem 0 .3rem">Review examples by actual label</div>'
                '<div class="card-sub">Real reviews from the dataset with their annotated label.</div>', unsafe_allow_html=True)
    a, b, c3 = st.columns([1, 1, 2])
    n = a.slider("Number of reviews", 2, 10, 6, key="ex_n")
    each = b.toggle("One per class", key="ex_each", help="Show one example of every class instead of several from the selected class.")
    if c3.button("Show different examples", key="ex_shuffle"):
        st.session_state["ex_seed"] = st.session_state.get("ex_seed", 0) + 1
    seed = st.session_state.get("ex_seed", 0)
    pool = pd.concat([df[df[TCOL] == x].sample(1, random_state=seed) for x in classes]) if each else sub.sample(min(n, len(sub)), random_state=seed)
    q1, q2 = st.columns(2)
    for j, (_, row) in enumerate(pool.iterrows()):
        (q1 if j % 2 == 0 else q2).markdown(review_card(row), unsafe_allow_html=True)


# ================================================================== PAGE 3: REVIEW ANALYZER
EXAMPLES = {
    "sentiment": {"Positive": "Barang bagus banget, kualitas sesuai harga dan pengiriman cepat.",
                  "Negative": "Barang rusak, tidak sesuai deskripsi dan penjual tidak bertanggung jawab.",
                  "Neutral": "Barang sudah sampai. Ukurannya sesuai, bahannya biasa saja."},
    "emotion": {"Happy": "Alhamdulillah barang sampai dengan selamat, puas banget dengan pelayanannya.",
                "Love": "Suka banget sama produknya, pasti beli lagi di toko ini.",
                "Sadness": "Kecewa, barang yang datang tidak sesuai pesanan dan sudah cacat.",
                "Fear": "Khawatir barangnya palsu, takut tidak bisa dipakai dan tidak ada garansi.",
                "Anger": "Kesal banget, penjual lambat dan tidak mau tanggung jawab, parah!"},
}
EX = {k: v for k, v in EXAMPLES[TARGET].items() if k in classes}  # contoh hanya untuk kelas yang benar-benar dilatih


def _example_changed():
    """Isi kotak teks dengan contoh yang dipilih."""
    ex = st.session_state.get("rv_example")
    if ex in EX:
        st.session_state["rv_text"] = EX[ex]
        st.session_state["_rv_saved"] = EX[ex]


def analyzer_single():
    """Klasifikasi satu ulasan: kelas prediksi, confidence, probabilitas tiap kelas, dan kata penting."""
    if st.session_state.get("rv_example") not in ["Custom text"] + list(EX):
        st.session_state["rv_example"] = "Custom text"  # contoh dari target lain tidak berlaku
    if "rv_text" not in st.session_state:
        saved = st.session_state.get("_rv_saved", next(iter(EX.values())))
        st.session_state["rv_text"] = saved
        st.session_state["rv_example"] = next((k for k, v in EX.items() if v == saved), "Custom text")
    with card("input"):
        card_title("Review input", f"Write an Indonesian product review, then press Predict to classify its {tl}.")
        st.selectbox("Try an example", ["Custom text"] + list(EX), key="rv_example", on_change=_example_changed)
        txt = st.text_area("Review text", key="rv_text", height=110, placeholder="Tulis ulasan produk di sini...",
                           on_change=lambda: st.session_state.update(_rv_saved=st.session_state["rv_text"]))
        clicked = st.button("Predict", type="primary", key="rv_predict")
    if clicked:
        if txt.strip():
            st.session_state["rv_done"] = txt
        else:
            st.session_state.pop("rv_done", None)
            st.warning("Please type a review first.")
    done = st.session_state.get("rv_done")
    if not done:
        empty_state("Waiting for a review", f"Type or paste a review above and press Predict to see its predicted {tl}.")
        return
    if txt != done:
        st.caption("Showing the result for the last submitted text. Press Predict to update it.")
    cleaned = clean_text(done)
    if not cleaned:
        empty_state("Nothing left after preprocessing", "The text only contained stopwords or symbols. Try a longer sentence.")
        return

    res = predict_df([done]).iloc[0]
    pred = res["predicted"]
    probs = [(c, float(res[f"p_{c}"])) for c in classes]
    parts, drops = word_influence(done, pred)
    floor = 0.15 if IS_PROB else 0.05
    body = ui.highlight_html(parts, drops, COLOR[pred], floor) if drops else html.escape(done)
    conf_pill = pill(f"confidence {ui.prob_pct(res['confidence'])}" if IS_PROB else f"score margin {res['confidence']:.2f}", COLOR[pred])
    key_words = []
    if drops:
        words = [p for p in parts[1::2]]
        seen = set()
        for w, d in sorted(zip(words, drops), key=lambda x: -x[1]):
            if d > floor and w.lower() not in seen and len(key_words) < 6:
                seen.add(w.lower())
                key_words.append(w)
    l, r = st.columns([1.1, 1])
    with l, card("pred"):
        card_title("Prediction result")
        st.markdown(f'<div class="small-label">Predicted {tl}</div><div class="pred" style="color:{COLOR[pred]}">{html.escape(pred)}</div>'
                    f'<div class="small-label">{"Prediction confidence" if IS_PROB else "Decision score"}</div><div>{conf_pill}</div>'
                    f'<div class="small-label">Original review (important words highlighted)</div><div class="rv-text">{body}</div>'
                    f'<div class="small-label">Cleaned review (after preprocessing)</div><div class="mono">{html.escape(cleaned)}</div>'
                    + (f'<div class="small-label">Words that most support this prediction</div>{chips(key_words)}' if key_words else "")
                    + '<div style="height:.5rem"></div>', unsafe_allow_html=True)
        if drops:
            st.caption("Highlights show the words whose removal weakens the model's confidence in the predicted class the most "
                       "(measured in log-odds). It explains the model, not the reviewer's intent.")
        else:
            st.caption("Word highlighting is skipped for very long reviews.")
    with r, card("probs"):
        card_title(f"Probability per {tl} class" if IS_PROB else "Decision score per class",
                   f"From predict_proba of {BEST}." if IS_PROB else "Decision scores are margins, not probabilities.")
        st.markdown(ui.prob_bars([(c, p, COLOR[c] if c == pred else ui.hex_rgba(COLOR[c], .4), ui.prob_pct(p) if IS_PROB else f"{p:.2f}")
                                  for c, p in probs]), unsafe_allow_html=True)
        if IS_PROB and res["confidence"] < 0.6:
            note("The top class has less than 60% probability, so this review is a close call. Treat the label with caution.", warn=True)


def analyzer_batch():
    """Klasifikasi banyak ulasan dari CSV. Hanya inference, tanpa retraining."""
    with card("upload"):
        card_title("Classify a new dataset", f"Upload a CSV, choose the review column, and each row gets a predicted {tl}. No retraining happens.")
        use_sample = st.toggle("Use 300 held-out test reviews from the dataset as a demo", key="batch_demo")
        up = None if use_sample else st.file_uploader("CSV file", type="csv")
    d = None
    if use_sample:
        d = df[df["split"] == "test"][[TEXT, TCOL]].sample(min(300, int((df["split"] == "test").sum())), random_state=1).reset_index(drop=True)
    elif up is not None:
        try:
            d = read_csv_upload(up)
        except ValueError as e:
            st.error(str(e))
    if d is None:
        empty_state("No file yet", "Upload a CSV with a review column to get started, or switch on the demo toggle.")
        return
    d = d.reset_index(drop=True)
    d.columns = [str(c) for c in d.columns]
    cols = list(d.columns)
    default = cols.index(TEXT) if TEXT in cols else int(np.argmax([d[c].astype(str).str.len().mean() for c in cols]))
    col = st.selectbox("Review column", cols, index=default)

    text = d[col]
    blank = text.isna() | (text.astype(str).str.strip() == "")
    cleaned = text.astype(str).map(clean_text).where(~blank, "")
    empty_after = ~blank & (cleaned == "")
    keep = ~(blank | empty_after)
    if not keep.any():
        empty_state("No usable rows", "Every row was empty, or contained only stopwords and symbols, so there is nothing to classify.")
        return
    work = d[keep]
    res = cached_predict(tuple(work[col].astype(str)), TARGET, STAMP).set_index(work.index)

    a, b, c3 = st.columns(3)
    a.markdown(kpi("Rows classified", fi(keep.sum()), f"of {fi(len(d))} rows in the file"), unsafe_allow_html=True)
    b.markdown(kpi("Rows skipped", fi((~keep).sum()), f"{fi(blank.sum())} empty · {fi(empty_after.sum())} empty after preprocessing"), unsafe_allow_html=True)
    c3.markdown(kpi(f"{TL} classes found", res["predicted"].nunique(), f"out of {len(classes)}"), unsafe_allow_html=True)

    out = pd.DataFrame({"row_in_file": work.index + 1, "Original review": work[col].astype(str).values, "Cleaned review": cleaned[keep].values,
                        f"Predicted {tl}": res["predicted"].values, "Confidence": res["confidence"].values})
    if use_sample:
        out.insert(3, f"Actual {tl}", work[TCOL].values)
    for c in classes:
        out[f"P({c})" if IS_PROB else f"Score({c})"] = res[f"p_{c}"].values
    pcol = f"Predicted {tl}"
    vc = out[pcol].value_counts().reindex(classes).fillna(0).astype(int)

    l, r = st.columns([1.3, 1])
    with l, card("bdist"):
        card_title(f"Predicted {tl} distribution")
        fig = go.Figure(go.Bar(x=classes, y=vc.values, marker_color=[COLOR[c] for c in classes], text=vc.values, textposition="outside"))
        fig.update_yaxes(showgrid=False, showticklabels=False, range=[0, max(vc.max(), 1) * 1.18])
        show(fig, 280)
    with r, card("bdonut"):
        card_title("Share")
        fig = go.Figure(go.Pie(labels=classes, values=vc.values, hole=0.6, sort=False,
                               marker=dict(colors=[COLOR[c] for c in classes], line=dict(color="#fff", width=2)), textinfo="percent"))
        fig.update_layout(showlegend=False)
        show(fig, 280)
    with card("btable"):
        card_title("Results", "Confidence is the highest class probability." if IS_PROB else "Confidence is the score margin between the top two classes.")
        pick = st.multiselect(f"Filter by predicted {tl}", classes, key="batch_filter")
        shown = out[out[pcol].isin(pick)] if pick else out
        st.dataframe(shown, hide_index=True, height=360,
                     column_config={"Confidence": st.column_config.ProgressColumn("Confidence", format="%.2f", min_value=0, max_value=1) if IS_PROB
                                    else st.column_config.NumberColumn("Confidence", format="%.2f")})
        e1, e2, _ = st.columns([1, 1, 2])
        e1.download_button("Download all results (CSV)", out.to_csv(index=False).encode("utf-8-sig"), f"{TARGET}_predictions.csv", "text/csv")
        e2.download_button("Download filtered (CSV)", shown.to_csv(index=False).encode("utf-8-sig"), f"{TARGET}_predictions_filtered.csv", "text/csv",
                           disabled=shown.empty)
    if use_sample:
        st.caption("Demo rows come from the held-out test split, so the model has never seen them during training or tuning.")


def page_analyzer():
    """Halaman Review Analyzer dengan mode single dan batch."""
    ui.page_head("Review Analyzer", f"Classify the {tl} of new reviews", "Paste one review, or upload a file. Everything runs through the already trained model.")
    mode = st.radio("Mode", ["Single review", "Batch (upload CSV)"], horizontal=True, label_visibility="collapsed", key="an_mode")
    if mode == "Single review":
        analyzer_single()
    else:
        analyzer_batch()


# ================================================================== PAGE 4: MODEL EVALUATION
@fragment
def confusion_view(m, mname, split_name):
    """Heatmap confusion matrix: sumbu X = prediksi, sumbu Y = label aktual, sel = jumlah ulasan."""
    with card("cm"):
        card_title("Confusion matrix", f"{mname} on the {split_name.lower()} set. Rows are actual labels, columns are predicted labels.")
        as_pct = st.toggle("Show % of each actual class instead of counts", key="cm_pct")
        cm = np.array(m["confusion"])
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        text = [[f"{share[i][j] * 100:.1f}%" if as_pct else str(cm[i][j]) for j in range(len(classes))] for i in range(len(classes))]
        fig = go.Figure(go.Heatmap(z=share, x=classes, y=classes, text=text, texttemplate="%{text}", textfont=dict(size=15),
                                   colorscale=[[0, "#FFFFFF"], [1, ui.GREEN]], zmin=0, zmax=1, showscale=False, xgap=3, ygap=3,
                                   customdata=cm, hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{customdata} reviews (%{z:.1%} of actual)<extra></extra>"))
        fig.update_xaxes(title="Predicted label", side="bottom", type="category")
        fig.update_yaxes(title="Actual label", autorange="reversed", type="category")
        show(fig, max(320, 90 * len(classes) + 90))
        st.caption("Color shows the share of each actual class. The diagonal holds the correct predictions.")


def page_evaluation():
    """Evaluasi klasifikasi: perbandingan model, confusion matrix, classification report, dan panduan membaca hasil."""
    ui.page_head("Model Evaluation", f"How well does the model classify {tl}?",
                 "Models are tuned on validation data. The test set is only used for the final report, never to choose a model.")
    with card("pick"):
        a, b, _ = st.columns([1.2, 1, 1.4])
        order = sorted(models, key=lambda n: -models[n]["val"]["macro_f1"])
        mname = a.selectbox("Model", order, key="ev_model", format_func=lambda n: f"{n} (best)" if n == BEST else n)
        split_label = b.radio("Evaluation set", ["Test", "Validation"], horizontal=True, key="ev_split")
    split = "test" if split_label == "Test" else "val"
    m = models[mname][split]

    cols = st.columns(5)
    for col, (lab, key, nt) in zip(cols, [("Accuracy", "accuracy", "share of correct predictions"), ("Precision (macro)", "macro_precision", "average over classes"),
                                          ("Recall (macro)", "macro_recall", "average over classes"), ("F1-score (macro)", "macro_f1", "average over classes"),
                                          ("F1-score (weighted)", "weighted_f1", "weighted by class size")]):
        col.markdown(kpi(lab, ff(m[key]), nt), unsafe_allow_html=True)
    st.caption(f"{mname} · {split_label.lower()} set · {fi(m['n'])} reviews.")

    with card("cmpchart"):
        card_title("Model performance comparison", f"All algorithms on the {split_label.lower()} set. The best model is marked with ★ (chosen by validation Macro F1).")
        names = {"accuracy": "Accuracy", "macro_precision": "Macro Precision", "macro_recall": "Macro Recall", "macro_f1": "Macro F1"}
        fig = go.Figure()
        for n in order:
            vals = [models[n][split][k] for k in names]
            fig.add_bar(x=list(names.values()), y=vals, name=n + (" ★" if n == BEST else ""), marker_color=MCOLOR[n],
                        text=[ff(v) for v in vals], textposition="outside")
        fig.update_layout(barmode="group")
        lo = min(models[n][split][k] for n in models for k in names)
        fig.update_yaxes(range=[max(0, lo - 0.1), 1.03], tickformat=".2f")
        show(fig, 360)
        st.caption("The vertical axis starts below 1.0 zoomed in to make small differences visible; read the printed values.")

    l, r = st.columns([1, 1])
    with l:
        confusion_view(m, mname, split_label)
    with r, card("report"):
        card_title("Classification report", f"Per-class precision, recall, F1-score, and support ({split_label.lower()} set).")
        rep = m["report"]
        rows = [{"Class": c, "Precision": rep[c]["precision"], "Recall": rep[c]["recall"], "F1-score": rep[c]["f1-score"], "Support": int(rep[c]["support"])}
                for c in classes]
        rows += [{"Class": lab, "Precision": rep[k]["precision"], "Recall": rep[k]["recall"], "F1-score": rep[k]["f1-score"], "Support": int(rep[k]["support"])}
                 for lab, k in (("Macro avg", "macro avg"), ("Weighted avg", "weighted avg"))]
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=38 * (len(rows) + 1) + 3,
                     column_config={"Precision": st.column_config.NumberColumn(format="%.3f"), "Recall": st.column_config.NumberColumn(format="%.3f"),
                                    "F1-score": st.column_config.NumberColumn(format="%.3f"), "Support": st.column_config.NumberColumn(format="%d")})
        weakest = min(classes, key=lambda c: rep[c]["f1-score"])
        st.caption(f"Overall accuracy {ff(m['accuracy'])}. Lowest F1 is for {weakest} ({ff(rep[weakest]['f1-score'])}).")

    with card("modeltable"):
        card_title("Model comparison", "Validation and test results side by side. The best model is picked from validation Macro F1 only.")
        rows = [{"Model": n + (" ★" if n == BEST else ""), "Best parameters": models[n]["best_params"],
                 "Val accuracy": models[n]["val"]["accuracy"], "Val Macro F1": models[n]["val"]["macro_f1"],
                 "Test accuracy": models[n]["test"]["accuracy"], "Test Macro F1": models[n]["test"]["macro_f1"],
                 "Test Weighted F1": models[n]["test"]["weighted_f1"], "Fit time (s)": models[n]["fit_seconds"]} for n in order]
        fmt = "%.3f"
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=38 * (len(rows) + 1) + 3,
                     column_config={**{k: st.column_config.NumberColumn(format=fmt) for k in ("Val accuracy", "Val Macro F1", "Test accuracy", "Test Macro F1", "Test Weighted F1")},
                                    "Fit time (s)": st.column_config.NumberColumn(format="%.1f"),
                                    "Best parameters": st.column_config.TextColumn(width="large")})
        note(f"{BEST} was selected because it has the highest validation Macro F1 ({ff(models[BEST]['val']['macro_f1'])}). "
             "Differences of a few thousandths between models are within normal variation for a test set of this size.")

    with card("history"):
        card_title("Hyperparameter search history", "Validation Macro F1 of every configuration tried. Each dot is one configuration.")
        hist = pd.DataFrame(art["history"])
        sel = st.multiselect("Models", list(models), default=list(models), key="hist_models")
        h = hist[hist["model"].isin(sel)]
        if h.empty:
            empty_state("Nothing selected", "Pick at least one model.")
        else:
            fig = px.strip(h, x="model", y="val_macro_f1", color="model", color_discrete_map=MCOLOR, hover_data={"params": True, "model": False})
            fig.update_traces(marker=dict(size=9, opacity=0.8))
            fig.update_layout(showlegend=False)
            fig.update_xaxes(title=None)
            fig.update_yaxes(title="Validation Macro F1", tickformat=".2f")
            show(fig, 320)
            top = h.sort_values("val_macro_f1", ascending=False).head(15)[["model", "params", "val_macro_f1", "fit_seconds", "selected"]]
            st.dataframe(top.rename(columns={"model": "Model", "params": "Parameters", "val_macro_f1": "Val Macro F1", "fit_seconds": "Fit time (s)", "selected": "Chosen"}),
                         hide_index=True, column_config={"Val Macro F1": st.column_config.NumberColumn(format="%.4f"),
                                                          "Fit time (s)": st.column_config.NumberColumn(format="%.2f")})

    with card("interp"):
        card_title("How to read these results")
        st.markdown(
            "**Accuracy** is the share of reviews classified correctly. It can look high when one class dominates, so compare it with the majority-class baseline.\n\n"
            "**Precision** answers: of the reviews the model labeled as a class, how many truly belong to it? **Recall** answers: of the reviews that truly belong "
            "to a class, how many did the model find? **F1-score** is the harmonic mean of the two, so it is low when either one is low.\n\n"
            "**Macro F1** averages the F1 of every class with equal weight. It is the main metric here because a model that ignores a smaller class is penalized, "
            "which matters most when class sizes are unequal. **Weighted F1** averages F1 by class size, so large classes count more.\n\n"
            "**Confusion matrix** lists, for every actual class (rows), how many reviews were predicted as each class (columns). The diagonal holds correct predictions; "
            "off-diagonal cells show which classes the model confuses.\n\n"
            f"The test set has {fi(models[BEST]['test']['n'])} reviews, so each extra mistake moves accuracy by about {100 / models[BEST]['test']['n']:.2f} percentage points.")


# ================================================================== PAGE 5: DATA EXPLORER
def page_data():
    """Jelajah dataset hasil preprocessing, label aktual, dan prediksi model."""
    ui.page_head("Data Explorer", "Browse the classified dataset", "Filter, search, and export reviews together with their actual and predicted labels.")
    orig_cols = [c for c in art["original_columns"] if c in df]
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Total rows", fi(len(df)), "after cleaning"), unsafe_allow_html=True)
    k2.markdown(kpi("Total columns", len(df.columns), f"{len(orig_cols)} original + added"), unsafe_allow_html=True)
    k3.markdown(kpi("Missing values", fi(int(df[orig_cols].isna().sum().sum())), "after cleaning · see table below"), unsafe_allow_html=True)
    k4.markdown(kpi(f"{TL} classes", len(classes), " · ".join(classes)), unsafe_allow_html=True)

    with card("filters"):
        card_title("Filters")
        f1, f2, f3, f4 = st.columns(4)
        sel = {}
        for box, name in zip((f1, f2, f3), [c for c in ("Sentiment", "Emotion", "Category") if c in df]):
            sel[name] = box.multiselect(name + (" (target)" if name == TCOL else ""), sorted(df[name].dropna().unique()), key=f"f_{name}")
        fsplit = f4.multiselect("Data split", list(SPLIT_NAMES), format_func=lambda k: SPLIT_NAMES[k], key="f_split")
        g1, g2, g3 = st.columns([1, 1, 2])
        fpred = g1.multiselect(f"Predicted {tl}", classes, key="f_pred") if HAS_PRED else []
        wrong = g2.toggle("Only misclassified", key="f_wrong", disabled=not HAS_PRED) if HAS_PRED else False
        q = g3.text_input("Search in reviews", key="f_q", placeholder="e.g. cepat, rusak, kurir")
    m = pd.Series(True, index=df.index)
    for name, vals in sel.items():
        if vals:
            m &= df[name].isin(vals)
    if fsplit:
        m &= df["split"].isin(fsplit)
    if fpred:
        m &= df["predicted"].isin(fpred)
    if wrong:
        m &= df["predicted"] != df[TCOL]
    if q.strip():
        m &= df[TEXT].astype(str).str.contains(q.strip(), case=False, regex=False, na=False)
    out = df[m]

    l, r = st.columns([1.6, 1])
    with l, card("table"):
        card_title("Data table", f"Showing {fi(len(out))} of {fi(len(df))} reviews.")
        if out.empty:
            empty_state("No reviews match", "Loosen the filters or change the search text.")
        else:
            show_cols = [c for c in [TEXT, "clean", TCOL, "predicted", "confidence", "split", "Sentiment", "Emotion", "Category", "Customer Rating"] if c in out.columns]
            show_cols = list(dict.fromkeys(show_cols))
            cfg = {TEXT: st.column_config.TextColumn("Original review", width="medium"), "clean": st.column_config.TextColumn("Cleaned review", width="medium"),
                   TCOL: st.column_config.TextColumn(f"Actual {tl}", width="small"), "predicted": st.column_config.TextColumn(f"Predicted {tl}", width="small"),
                   "confidence": st.column_config.NumberColumn("Confidence", format="%.2f", width="small"),
                   "split": st.column_config.TextColumn("Split", width="small")}
            st.dataframe(out[show_cols], hide_index=True, height=440, column_config=cfg)
            if HAS_PRED:
                st.caption("Predictions on the training split are on data the model has already seen. Use the test split to judge accuracy.")
    with r:
        with card("classcount"):
            card_title(f"Reviews per {tl} class", "Based on the current filters.")
            vc = out[TCOL].value_counts().reindex(classes).fillna(0).astype(int)
            fig = go.Figure(go.Bar(x=classes, y=vc.values, marker_color=[COLOR[c] for c in classes], text=vc.values, textposition="outside"))
            fig.update_yaxes(showgrid=False, showticklabels=False, range=[0, max(vc.max(), 1) * 1.2])
            show(fig, 220)
        with card("missing"):
            card_title("Missing values", "Per column: in the raw file, and in the dataset used for training.")
            raw_missing = log.get("missing_by_col", {})
            mv = pd.DataFrame({"Column": orig_cols, "Raw file": [int(raw_missing.get(c, 0)) for c in orig_cols],
                               "After cleaning": [int(df[c].isna().sum()) for c in orig_cols]})
            st.dataframe(mv, hide_index=True, height=min(38 * (len(mv) + 1) + 3, 300))
    with card("export"):
        card_title("Export")
        e1, e2, _ = st.columns([1, 1, 2])
        e1.download_button("Filtered data (CSV)", out.to_csv(index=False).encode("utf-8-sig"), f"filtered_{TARGET}_reviews.csv", "text/csv", disabled=out.empty)
        e2.download_button("Full classification result (CSV)", df.to_csv(index=False).encode("utf-8-sig"), f"{TARGET}_classification_results_full.csv", "text/csv")


# ================================================================== router (hanya halaman aktif yang dijalankan)
PAGE_FUNCS = {"Overview": page_overview, "Classification Exploration": page_exploration, "Review Analyzer": page_analyzer,
              "Model Evaluation": page_evaluation, "Data Explorer": page_data}
PAGE_FUNCS[st.session_state["page"]]()
