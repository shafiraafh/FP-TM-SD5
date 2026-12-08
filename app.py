"""Prototipe Streamlit: Text Clustering ulasan produk Tokopedia (PRDECT-ID).
Jalankan: streamlit run app.py
Butuh: models/artifacts.joblib dan data/processed/clustered.csv (hasil train.py)."""
import html
import os
import re

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from wordcloud import WordCloud

from preprocessing import clean_text  # wajib diimpor agar pipeline bisa di-unpickle

TEXT = "Customer Review"
INK, MUTED, LINE = "#1B1F23", "#6B7078", "#DDD8CE"
CARD, ACCENT = "#FBFAF7", "#1F5C4D"
PALETTE = ["#1F5C4D", "#C8553D", "#3D5A80", "#D9A441", "#7A5C8E", "#5B8E7D",
           "#A44A3F", "#4F6D7A", "#8C7A3E", "#9A6A8A", "#3F7D9B", "#7B6F5E"]

st.set_page_config(page_title="Klaster Ulasan Tokopedia", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------- tampilan
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root {{ --ink:{INK}; --muted:{MUTED}; --line:{LINE}; --card:{CARD}; --accent:{ACCENT}; }}
.stApp, .stApp p, .stApp li, .stApp label, .stApp td, .stApp th, .stApp button,
.stApp textarea, .stApp input, .stApp div[data-baseweb] {{ font-family:'IBM Plex Sans',sans-serif; }}
.block-container {{ padding-top:2.4rem; max-width:1240px; }}
#MainMenu, footer {{ visibility:hidden; }}
header[data-testid="stHeader"] {{ background:transparent; }}

.eyebrow {{ font:500 .72rem 'IBM Plex Mono',monospace; letter-spacing:.14em; text-transform:uppercase; color:var(--accent); margin-bottom:.5rem; }}
.title {{ font:600 2.35rem/1.15 'Fraunces',serif; letter-spacing:-.015em; color:var(--ink); margin:0 0 .6rem 0; }}
.lede {{ max-width:46rem; color:var(--muted); font-size:1.02rem; line-height:1.6; margin:0 0 1.6rem 0; }}
.sec {{ margin:2rem 0 .9rem 0; padding-top:.9rem; border-top:1px solid var(--line); }}
.sec h3 {{ font:600 1.25rem 'Fraunces',serif; margin:0; color:var(--ink); padding:0; }}
.sec p {{ color:var(--muted); font-size:.9rem; margin:.25rem 0 0 0; }}

button[data-baseweb="tab"] {{ padding:.7rem 0; margin-right:1.7rem; font-weight:500; background:transparent; }}
[data-baseweb="tab-list"] {{ gap:.2rem; border-bottom:1px solid var(--line); }}
[data-baseweb="tab-highlight"] {{ background:var(--accent); height:2px; }}
[data-baseweb="tab-border"] {{ display:none; }}

.kpi {{ background:var(--card); border:1px solid var(--line); border-top:2px solid var(--ink); padding:.9rem 1rem .8rem; }}
.k-label {{ font:500 .68rem 'IBM Plex Mono',monospace; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); }}
.k-value {{ font:600 2rem/1.2 'Fraunces',serif; color:var(--ink); font-variant-numeric:tabular-nums; margin-top:.25rem; }}
.k-note {{ font-size:.78rem; color:var(--muted); margin-top:.1rem; min-height:1rem; }}

.chip {{ display:inline-block; border:1px solid var(--line); background:var(--card); padding:.12rem .55rem; margin:0 .3rem .35rem 0;
         font:400 .8rem 'IBM Plex Mono',monospace; color:var(--ink); }}
.tag {{ display:inline-block; font:500 .68rem 'IBM Plex Mono',monospace; letter-spacing:.06em; text-transform:uppercase;
        color:var(--muted); border:1px solid var(--line); padding:.05rem .4rem; margin-right:.35rem; }}
.quote {{ border-left:2px solid var(--line); padding:.15rem 0 .15rem .9rem; margin:0 0 .95rem 0; font-size:.93rem; line-height:1.55; }}
.quote .meta {{ display:block; margin-top:.3rem; }}
.result {{ background:var(--card); border:1px solid var(--line); padding:1.1rem 1.3rem; }}
.result .r-head {{ font:600 1.5rem 'Fraunces',serif; margin-bottom:.5rem; }}
.review-text {{ font-size:1.02rem; line-height:1.7; margin:.7rem 0 .2rem; }}
.review-text mark {{ background:rgba(31,92,77,.16); color:var(--ink); padding:0 .12rem; border-bottom:2px solid var(--accent); }}
.side-title {{ font:500 .7rem 'IBM Plex Mono',monospace; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); margin:.2rem 0 .7rem; }}
.step {{ display:flex; gap:.7rem; margin-bottom:.85rem; }}
.step .n {{ font:500 .78rem 'IBM Plex Mono',monospace; color:var(--accent); padding-top:.12rem; }}
.step .t {{ font-weight:600; font-size:.9rem; }}
.step .d {{ font-size:.8rem; color:var(--muted); line-height:1.4; }}
.src {{ font-size:.8rem; color:var(--muted); line-height:1.5; border-top:1px solid var(--line); padding-top:.9rem; margin-top:1.2rem; }}
.src a {{ color:var(--accent); }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- utilitas
def fi(x):
    return f"{int(x):,}".replace(",", ".")


def ff(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def section(title, note=""):
    st.markdown(f'<div class="sec"><h3>{title}</h3>{f"<p>{note}</p>" if note else ""}</div>',
                unsafe_allow_html=True)


def kpi(label, value, note=""):
    return (f'<div class="kpi"><div class="k-label">{label}</div>'
            f'<div class="k-value">{value}</div><div class="k-note">{note}</div></div>')


def chips(terms):
    return "".join(f'<span class="chip">{html.escape(t)}</span>' for t in terms)


def tags(row):
    parts = [row.get("Sentiment"), row.get("Emotion")]
    r = row.get("Customer Rating")
    if r is not None and pd.notna(r):
        parts.append(f"rating {int(r)}")
    return "".join(f'<span class="tag">{html.escape(str(p))}</span>' for p in parts if pd.notna(p))


def style(fig, h=340):
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", colorway=PALETTE,
                      font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=13),
                      legend=dict(orientation="h", y=-0.18, title=None))
    fig.update_xaxes(showgrid=False, linecolor=LINE, tickcolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, linecolor=LINE)
    return fig


_NEW_ST = tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 50)


def show(fig, h=340, target=st):
    """Tampilkan grafik Plotly tanpa memicu warning use_container_width di Streamlit baru."""
    fig = style(fig, h)
    cfg = {"displayModeBar": False}
    if _NEW_ST:
        target.plotly_chart(fig, width="stretch", config=cfg)
    else:
        target.plotly_chart(fig, use_container_width=True, config=cfg)


# ---------------------------------------------------------------- data/model
if not os.path.exists("models/artifacts.joblib") or not os.path.exists("data/processed/clustered.csv"):
    st.error("Artefak belum ada. Jalankan `python train.py --csv <dataset.csv>` terlebih dahulu.")
    st.stop()


@st.cache_resource(show_spinner="Memuat model")
def load():
    art = joblib.load("models/artifacts.joblib")
    df = pd.read_csv("data/processed/clustered.csv")
    cache = "data/processed/features.npz"
    newest = max(os.path.getmtime("models/artifacts.joblib"), os.path.getmtime("data/processed/clustered.csv"))
    if os.path.exists(cache) and os.path.getmtime(cache) >= newest:
        z = np.load(cache)
        X, xy = z["X"], z["xy"]
    else:
        X = art["pipeline"][:-1].transform(df[TEXT].astype(str))
        xy = PCA(n_components=2, random_state=42).fit_transform(X)
        try:
            np.savez(cache, X=X, xy=xy)
        except OSError:
            pass
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df["cluster_s"] = "C" + df["cluster"].astype(str)
    df["snippet"] = df[TEXT].astype(str).str.slice(0, 110)
    if "Customer Rating" in df:
        df["Customer Rating"] = pd.to_numeric(df["Customer Rating"], errors="coerce")
    return art, df, X


art, df, X = load()
pipe, top, metrics, log = art["pipeline"], art["top_terms"], art["metrics"], art.get("log", {})
K = metrics["k"]
clusters = sorted(top)
COLOR = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(clusters)}
GT = [g for g in ["Sentiment", "Emotion", "Category"] if g in df]
sizes = df["cluster"].value_counts().sort_index()
centers = pipe[-1].cluster_centers_
centers_n = centers / np.linalg.norm(centers, axis=1, keepdims=True)


def lab(c):
    return f"C{c} · " + ", ".join(top[c][:3])


@st.cache_data(show_spinner=False)
def wc_image(c, color):
    text = " ".join(df.loc[df.cluster == c, "clean"].fillna("").astype(str))
    wc = WordCloud(width=900, height=480, mode="RGBA", background_color=None, max_words=60,
                   color_func=lambda *a, **k: color, prefer_horizontal=0.95,
                   relative_scaling=0.5, collocations=False).generate(text)
    return wc.to_image()


# ---------------------------------------------------------------- sidebar
tf, svd = pipe[0], pipe[1]
with st.sidebar:
    st.markdown('<div class="side-title">Pipeline</div>', unsafe_allow_html=True)
    steps = [("01", "Preprocessing", "Case folding, normalisasi slang, huruf berulang, stopword. Negasi dipertahankan."),
             ("02", "TF-IDF", f"n-gram {tf.ngram_range[0]}-{tf.ngram_range[1]}, min_df {tf.min_df}, sublinear tf."),
             ("03", "Reduksi LSA", f"TruncatedSVD {svd.n_components} komponen, normalisasi L2."),
             ("04", "K-Means", f"k = {K}, seed 42, n_init 10.")]
    for n_, t, d in steps:
        st.markdown(f'<div class="step"><div class="n">{n_}</div><div><div class="t">{t}</div>'
                    f'<div class="d">{d}</div></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="src"><b>Dataset</b><br>PRDECT-ID, ulasan produk Tokopedia berbahasa Indonesia, '
                '29 kategori. Sumber: <a href="https://data.mendeley.com/datasets/574v66hf2v/1" '
                'target="_blank">Mendeley Data</a>.<br><br>Label Emotion, Sentiment, dan Category '
                'tidak dipakai untuk melatih model, hanya untuk evaluasi.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- header
st.markdown("""
<div class="eyebrow">Text Mining · Final Project</div>
<div class="title">Memetakan ulasan produk Tokopedia</div>
<p class="lede">Ulasan berbahasa Indonesia dikelompokkan tanpa label memakai TF-IDF, LSA, dan K-Means.
Prototipe ini memungkinkan kamu mencoba satu ulasan, mengunggah berkas, menelusuri isi tiap cluster,
dan membaca hasil evaluasinya.</p>
""", unsafe_allow_html=True)

PAGES = ["Ringkasan", "Analisis ulasan", "Unggah data", "Peta cluster", "Evaluasi"]
if hasattr(st, "segmented_control"):
    page = st.segmented_control("Halaman", PAGES, default=PAGES[0], key="page",
                                label_visibility="collapsed") or PAGES[0]
else:
    page = st.radio("Halaman", PAGES, horizontal=True, label_visibility="collapsed")

# ================================================================ RINGKASAN
if page == PAGES[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("Ulasan dianalisis", fi(metrics["n_docs"]), "setelah pembersihan"), unsafe_allow_html=True)
    c2.markdown(kpi("Jumlah cluster", K, "k-means"), unsafe_allow_html=True)
    c3.markdown(kpi("Silhouette", ff(metrics["silhouette"]), "jarak cosine"), unsafe_allow_html=True)
    if "Sentiment" in metrics:
        c4.markdown(kpi("NMI vs Sentiment", ff(metrics["Sentiment"]["NMI"]), "evaluasi eksternal"), unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        section("Alur jumlah data", "Garis putus-putus menandai syarat minimum 5.000 instance.")
        if log:
            stages = [("Data mentah", log.get("raw")), ("Hapus nilai kosong", log.get("drop_nan")),
                      ("Hapus duplikat", log.get("drop_dup")), ("Akhir preprocessing", log.get("final"))]
            stages = [(a, b) for a, b in stages if b is not None]
            fig = go.Figure(go.Bar(x=[b for _, b in stages], y=[a for a, _ in stages], orientation="h",
                                   marker_color=[LINE] * (len(stages) - 1) + [ACCENT],
                                   text=[fi(b) for _, b in stages], textposition="outside"))
            fig.add_vline(x=5000, line_dash="dash", line_color=INK, line_width=1)
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(range=[0, max(b for _, b in stages) * 1.15])
            show(fig, 280, st)
    with right:
        section("Ukuran cluster")
        fig = go.Figure(go.Bar(x=[f"C{c}" for c in sizes.index], y=sizes.values,
                               marker_color=[COLOR[c] for c in sizes.index],
                               text=[fi(v) for v in sizes.values], textposition="outside"))
        fig.update_yaxes(showgrid=False, showticklabels=False, range=[0, sizes.max() * 1.15])
        show(fig, 280, st)

    section("Isi tiap cluster", "Kata kunci diambil dari rata-rata bobot TF-IDF dokumen di cluster tersebut.")
    rows = []
    for c in clusters:
        sub = df[df.cluster == c]
        row = {"Cluster": f"C{c}", "Ulasan": len(sub), "Porsi": len(sub) / len(df) * 100,
               "Kata kunci": ", ".join(top[c][:6])}
        if "Sentiment" in df:
            vc = sub["Sentiment"].value_counts(normalize=True)
            row["Sentimen dominan"] = f"{vc.index[0]} ({vc.iloc[0] * 100:.0f}%)"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        "Porsi": st.column_config.ProgressColumn("Porsi", format="%.1f%%", min_value=0, max_value=100)})

# ================================================================ ANALISIS ULASAN
if page == PAGES[1]:
    section("Analisis satu ulasan", "Tulis ulasan, lalu tekan Ctrl+Enter. Hasil muncul otomatis.")
    examples = {
        "Pujian pengiriman": "Barang sampai lebih cepat dari estimasi, packing rapi dan aman. Penjual ramah, recommended banget!",
        "Keluhan kualitas": "Kecewa banget, barang tidak sesuai deskripsi dan cepat rusak. Tidak akan beli lagi.",
        "Pertanyaan ukuran": "Ukurannya agak kekecilan, tapi bahannya adem dan jahitannya rapi.",
    }
    choice = st.selectbox("Contoh cepat", ["Tulis sendiri"] + list(examples))
    txt = st.text_area("Teks ulasan", value=examples.get(choice, ""), height=120, key=f"ta_{choice}")

    if txt.strip():
        if not clean_text(txt):
            st.warning("Teks kosong setelah preprocessing. Coba kalimat yang lebih panjang.")
        else:
            v = pipe[:-1].transform([txt])
            sims = (v @ centers_n.T).ravel()
            pred = int(pipe.predict([txt])[0])
            terms = {w for t in top[pred] for w in t.split()}
            body = "".join(f"<mark>{html.escape(p)}</mark>" if p.lower() in terms else html.escape(p)
                           for p in re.split(r"(\w+)", txt))
            a, b = st.columns([1.15, 1])
            with a:
                st.markdown(
                    f'<div class="result" style="border-left:4px solid {COLOR[pred]}">'
                    f'<div class="k-label">Cluster terdekat</div>'
                    f'<div class="r-head">C{pred}</div>{chips(top[pred])}'
                    f'<div class="k-label" style="margin-top:.9rem">Teks dengan kata kunci cluster ditandai</div>'
                    f'<div class="review-text">{body}</div>'
                    f'<div class="k-label" style="margin-top:.9rem">Setelah preprocessing</div>'
                    f'<div class="review-text" style="font:400 .85rem IBM Plex Mono,monospace">{html.escape(clean_text(txt))}</div>'
                    f'</div>', unsafe_allow_html=True)
            with b:
                st.markdown('<div class="k-label">Kedekatan ke tiap centroid (cosine)</div>', unsafe_allow_html=True)
                fig = go.Figure(go.Bar(x=sims, y=[f"C{c}" for c in clusters], orientation="h",
                                       marker_color=[COLOR[c] if c == pred else LINE for c in clusters],
                                       text=[ff(s, 2) for s in sims], textposition="outside"))
                fig.update_yaxes(autorange="reversed")
                fig.update_xaxes(showgrid=False, showticklabels=False,
                                 range=[min(0, sims.min()) - 0.02, max(1, sims.max()) + 0.15])
                show(fig, 40 * K + 40, st)

            section("Ulasan paling mirip di dataset", "Berdasarkan kedekatan cosine di ruang LSA.")
            near = np.argsort(-(X @ v.ravel()))[:5]
            for i in near:
                r = df.iloc[i]
                st.markdown(f'<div class="quote" style="border-left-color:{COLOR[int(r.cluster)]}">'
                            f'{html.escape(str(r[TEXT]))}<span class="meta"><span class="tag">C{int(r.cluster)}</span>'
                            f'{tags(r)}</span></div>', unsafe_allow_html=True)

# ================================================================ UNGGAH DATA
if page == PAGES[2]:
    section("Klasterisasi berkas", "Unggah CSV yang memuat kolom teks ulasan. Setiap baris diberi cluster.")
    use_sample = st.toggle("Pakai 300 ulasan dari dataset sebagai contoh")
    up = None if use_sample else st.file_uploader("Berkas CSV", type="csv")
    d = None
    if use_sample:
        d = df[[TEXT]].sample(300, random_state=1).reset_index(drop=True)
    elif up is not None:
        try:
            d = pd.read_csv(up)
        except UnicodeDecodeError:
            up.seek(0)
            d = pd.read_csv(up, encoding="latin-1")
    if d is not None:
        col = st.selectbox("Kolom teks", d.columns, index=list(d.columns).index(TEXT) if TEXT in d.columns else 0)
        d = d.dropna(subset=[col]).copy()
        keep = d[col].astype(str).map(clean_text).str.len() > 0
        skipped = int((~keep).sum())
        d = d[keep].copy()
        if d.empty:
            st.warning("Tidak ada baris teks yang bisa diproses.")
        else:
            d["cluster"] = pipe.predict(d[col].astype(str))
            d["kata_kunci"] = d["cluster"].map(lambda c: ", ".join(top[c][:4]))
            k1, k2, k3 = st.columns(3)
            k1.markdown(kpi("Baris diproses", fi(len(d))), unsafe_allow_html=True)
            k2.markdown(kpi("Baris dilewati", fi(skipped), "kosong setelah preprocessing"), unsafe_allow_html=True)
            k3.markdown(kpi("Cluster terisi", d["cluster"].nunique(), f"dari {K}"), unsafe_allow_html=True)
            vc = d["cluster"].value_counts().sort_index()
            fig = go.Figure(go.Bar(x=[f"C{c}" for c in vc.index], y=vc.values,
                                   marker_color=[COLOR[c] for c in vc.index]))
            fig.update_yaxes(showgrid=True)
            show(fig, 240, st)
            pick = st.multiselect("Saring cluster", clusters, format_func=lambda c: f"C{c}")
            shown = d[d["cluster"].isin(pick)] if pick else d
            st.dataframe(shown, hide_index=True)
            st.download_button("Unduh hasil (CSV)", d.to_csv(index=False).encode("utf-8-sig"),
                               "hasil_clustering.csv", "text/csv")

# ================================================================ PETA CLUSTER
if page == PAGES[3]:
    @st.fragment
    def scatter_view():
        section("Peta ulasan", "Proyeksi PCA 2D dari ruang LSA. Arahkan kursor untuk membaca ulasannya.")
        by = st.radio("Warnai berdasarkan", ["Cluster"] + GT, horizontal=True)
        if by == "Cluster":
            fig = px.scatter(df, x="x", y="y", color="cluster_s",
                             hover_data={"snippet": True, "x": False, "y": False, "cluster_s": False},
                             color_discrete_map={f"C{c}": COLOR[c] for c in clusters},
                             category_orders={"cluster_s": [f"C{c}" for c in clusters]})
        else:
            fig = px.scatter(df, x="x", y="y", color=by, hover_data={"snippet": True, "x": False, "y": False})
        fig.update_traces(marker=dict(size=5, opacity=0.7))
        fig.update_xaxes(showticklabels=False, title=None, showgrid=False, zeroline=False)
        fig.update_yaxes(showticklabels=False, title=None, showgrid=False)
        show(fig, 520, st)

    @st.fragment
    def profile_view():
        section("Profil cluster")
        c = st.selectbox("Pilih cluster", clusters, format_func=lab)
        sub = df[df.cluster == c]
        left, right = st.columns([1, 1.1])
        with left:
            st.image(wc_image(c, COLOR[c]))
            st.markdown(chips(top[c]), unsafe_allow_html=True)
        with right:
            m1, m2, m3 = st.columns(3)
            m1.markdown(kpi("Ulasan", fi(len(sub))), unsafe_allow_html=True)
            m2.markdown(kpi("Porsi", f"{len(sub) / len(df) * 100:.1f}%".replace(".", ",")), unsafe_allow_html=True)
            if "Customer Rating" in df and sub["Customer Rating"].notna().any():
                m3.markdown(kpi("Rata-rata rating", ff(sub["Customer Rating"].mean(), 2),
                                f"seluruh data {ff(df['Customer Rating'].mean(), 2)}"), unsafe_allow_html=True)
            if GT:
                g = st.radio("Komposisi berdasarkan", GT, horizontal=True, key="comp")
                sh = sub[g].value_counts(normalize=True).head(8)
                allv = df[g].value_counts(normalize=True).reindex(sh.index)
                fig = go.Figure()
                fig.add_bar(y=sh.index, x=sh.values, orientation="h", name=f"C{c}", marker_color=COLOR[c])
                fig.add_bar(y=allv.index, x=allv.values, orientation="h", name="Seluruh data", marker_color=LINE)
                fig.update_layout(barmode="group")
                fig.update_yaxes(autorange="reversed")
                fig.update_xaxes(tickformat=".0%")
                show(fig, 260, st)

        st.markdown('<div class="k-label" style="margin:1rem 0 .6rem">Ulasan paling representatif (terdekat dengan centroid)</div>',
                    unsafe_allow_html=True)
        idx = np.where(df.cluster.values == c)[0]
        best = idx[np.argsort(-(X[idx] @ centers_n[c]))[:6]]
        q1, q2 = st.columns(2)
        for n_, i in enumerate(best):
            r = df.iloc[i]
            (q1 if n_ % 2 == 0 else q2).markdown(
                f'<div class="quote" style="border-left-color:{COLOR[c]}">{html.escape(str(r[TEXT]))}'
                f'<span class="meta">{tags(r)}</span></div>', unsafe_allow_html=True)

    scatter_view()
    profile_view()

# ================================================================ EVALUASI
if page == PAGES[4]:
    section("Metrik internal", "Dihitung tanpa label. Pada TF-IDF/LSA teks pendek, silhouette rendah itu wajar.")
    e1, e2, e3 = st.columns(3)
    e1.markdown(kpi("Silhouette", ff(metrics["silhouette"]), "lebih tinggi lebih baik"), unsafe_allow_html=True)
    e2.markdown(kpi("Davies-Bouldin", ff(metrics["davies_bouldin"]), "lebih rendah lebih baik"), unsafe_allow_html=True)
    e3.markdown(kpi("Jumlah dokumen", fi(metrics["n_docs"])), unsafe_allow_html=True)

    section("Metrik eksternal", "Cluster dibandingkan dengan label asli. Label tidak dipakai saat pelatihan maupun memilih k.")
    ext = pd.DataFrame({g: metrics[g] for g in GT if g in metrics}).T
    a, b = st.columns([1, 1.2])
    a.dataframe(ext, column_config={c_: st.column_config.NumberColumn(format="%.3f") for c_ in ext.columns})
    long = ext[["NMI", "ARI", "V-measure"]].reset_index(names="Label").melt("Label", var_name="Metrik", value_name="Skor")
    fig = px.bar(long, x="Label", y="Skor", color="Metrik", barmode="group",
                 color_discrete_sequence=[ACCENT, "#C8553D", "#3D5A80"])
    show(fig, 260, b)
    with st.expander("Cara membaca metrik"):
        st.markdown("- **NMI, V-measure**: 0 berarti cluster tidak berkaitan dengan label, 1 berarti sama persis.\n"
                    "- **ARI**: seperti NMI tetapi dikoreksi kebetulan, bisa sedikit negatif.\n"
                    "- Ulasan e-commerce cenderung mengelompok menurut nada dan aspek layanan, "
                    "bukan menurut kategori produk, jadi skor Category biasanya paling rendah.")

    @st.fragment
    def crosstab_view():
        section("Crosstab cluster dan label")
        g1, g2 = st.columns([1, 1])
        gt = g1.selectbox("Label pembanding", GT)
        norm = g2.toggle("Persentase per cluster", value=True)
        ct = pd.crosstab(df["cluster"], df[gt], normalize="index" if norm else False)
        ct.index = [f"C{i}" for i in ct.index]
        fig = px.imshow(ct, aspect="auto", text_auto=".0%" if norm else True,
                        color_continuous_scale=[[0, "#F6F3EE"], [1, ACCENT]])
        fig.update_coloraxes(showscale=False)
        fig.update_xaxes(side="top", title=None)
        fig.update_yaxes(title=None)
        show(fig, max(260, 36 * K + 80), st)

    crosstab_view()

    section("Perbandingan skenario pengujian", "Dibaca dari results.csv. Tiap eksperimen menulis satu baris.")
    if os.path.exists("results.csv") and len(pd.read_csv("results.csv")) > 0:
        rs = pd.read_csv("results.csv")
        names = [c_ for c_ in ["scenario", "preprocessing", "features", "algorithm", "k"] if c_ in rs]
        rs["run"] = rs[names].astype(str).agg(" · ".join, axis=1)
        mets = [c_ for c_ in rs.columns if c_.startswith(("nmi", "ari")) or c_ in ("silhouette", "davies_bouldin")]
        mets = [m for m in mets if rs[m].notna().any()]
        if mets:
            m = st.selectbox("Metrik", mets)
            rr = rs.dropna(subset=[m]).sort_values(m)
            fig = go.Figure(go.Bar(x=rr[m], y=rr["run"], orientation="h", marker_color=ACCENT))
            show(fig, max(260, 28 * len(rr) + 60), st)
        st.dataframe(rs.drop(columns="run"), hide_index=True)
    else:
        st.caption("Belum ada eksperimen tercatat. Bagian ini terisi setelah results.csv berisi hasil.")
