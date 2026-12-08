"""Tokopedia Review Intelligence: dashboard Streamlit untuk hasil Text Clustering (PRDECT-ID).
Jalankan: streamlit run app.py
Butuh hasil train.py: models/artifacts.joblib dan data/processed/clustered.csv.
Dashboard ini hanya membaca model dan data yang sudah ada. Tidak ada training ulang."""
import datetime
import html
import os
import re

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from wordcloud import WordCloud

import ui
from ui import card, card_title, chips, empty_state, ff, fi, hex_rgba, kpi, note, pill, show
from preprocessing import clean_text  # wajib diimpor agar pipeline bisa di-unpickle

TEXT, ART, CSV, CACHE = "Customer Review", "models/artifacts.joblib", "data/processed/clustered.csv", "data/processed/features.npz"
HELPER_COLS = ["x", "y", "cluster_s", "snippet"]

st.set_page_config(page_title="Tokopedia Review Intelligence", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()
fragment = getattr(st, "fragment", lambda f: f)

if not (os.path.exists(ART) and os.path.exists(CSV)):
    ui.page_head("Setup", "Model artifacts not found", "Run <code>python train.py --csv &lt;dataset.csv&gt;</code> first, then reload this page.")
    st.stop()


# ================================================================== data & model
@st.cache_resource(show_spinner="Loading model and data")
def load():
    art = joblib.load(ART)
    df = pd.read_csv(CSV)
    pipe, top = art["pipeline"], art["top_terms"]
    tf, svd, norm = pipe[0], pipe[1], pipe[2]
    clusters = sorted(top)
    terms = tf.get_feature_names_out()
    newest = max(os.path.getmtime(ART), os.path.getmtime(CSV))
    X = xy = W = None
    if os.path.exists(CACHE) and os.path.getmtime(CACHE) >= newest:
        z = np.load(CACHE)
        if {"X", "xy", "W"} <= set(z.files) and len(z["X"]) == len(df) and z["W"].shape[0] == len(clusters):
            X, xy, W = z["X"], z["xy"], z["W"]
    if X is None:  # dihitung sekali, lalu disimpan ke disk
        M = tf.transform(df[TEXT].astype(str))
        X = norm.transform(svd.transform(M))
        xy = PCA(n_components=2, random_state=42).fit_transform(X)
        W = np.vstack([np.asarray(M[(df["cluster"] == c).values].mean(axis=0)).ravel() for c in clusters]).astype(np.float32)
        try:
            np.savez(CACHE, X=X, xy=xy, W=W)
        except OSError:
            pass
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df["cluster_s"] = "C" + df["cluster"].astype(str)
    df["snippet"] = df[TEXT].astype(str).str.slice(0, 110)
    if "Customer Rating" in df:
        df["Customer Rating"] = pd.to_numeric(df["Customer Rating"], errors="coerce")
    return art, df, X, W, {t: i for i, t in enumerate(terms)}


art, df, X, W, TIDX = load()
pipe, top, metrics, log = art["pipeline"], art["top_terms"], art["metrics"], art.get("log", {})
K = metrics["k"]
clusters = sorted(top)
COLOR = {c: ui.CLUSTER_COLORS[i % len(ui.CLUSTER_COLORS)] for i, c in enumerate(clusters)}
GT = [g for g in ["Sentiment", "Emotion", "Category"] if g in df]
sizes = df["cluster"].value_counts().reindex(clusters).fillna(0).astype(int)
centers = pipe[-1].cluster_centers_
centers_n = centers / np.linalg.norm(centers, axis=1, keepdims=True)
tf, svd = pipe[0], pipe[1]
ORIG_COLS = [c for c in df.columns if c not in HELPER_COLS]


def weight(c, term):
    i = TIDX.get(term)
    return float(W[c][i]) if i is not None else float("nan")


@st.cache_data(show_spinner=False)
def wc_image(c, color):
    text = " ".join(df.loc[df.cluster == c, "clean"].fillna("").astype(str))
    return WordCloud(width=900, height=460, mode="RGBA", background_color=None, max_words=60, color_func=lambda *a, **k: color,
                     prefer_horizontal=0.95, relative_scaling=0.5, collocations=False).generate(text).to_image()


def tags(row):
    out = ""
    for k in ("Sentiment", "Emotion"):
        if k in row and pd.notna(row[k]):
            out += f'<span class="tag">{html.escape(str(row[k]))}</span>'
    r = row.get("Customer Rating")
    if r is not None and pd.notna(r):
        out += f'<span class="tag">rating {int(r)}</span>'
    return out


def review_card(row, c, extra=""):
    return (f'<div class="review" style="border-left-color:{COLOR[c]}">{html.escape(str(row[TEXT]))}'
            f'<div class="meta-line">{pill(f"Cluster {c}", COLOR[c])}{tags(row)}{extra}</div></div>')


def dominant(sub, col="Sentiment"):
    if col not in sub or sub.empty:
        return None, 0.0
    vc = sub[col].value_counts(normalize=True)
    return vc.index[0], float(vc.iloc[0])


def cluster_select(key, label="Cluster"):
    """Pilihan cluster yang bertahan saat pindah halaman."""
    st.session_state.setdefault("cluster_sel", clusters[0])
    if f"{key}_w" not in st.session_state:
        st.session_state[f"{key}_w"] = st.session_state["cluster_sel"]
    return st.selectbox(label, clusters, key=f"{key}_w", format_func=lambda c: f"Cluster {c}",
                        on_change=lambda: st.session_state.update(cluster_sel=st.session_state[f"{key}_w"]))


# ================================================================== sidebar & navigasi
PAGES = ["Overview", "Cluster Exploration", "Review Analyzer", "Model Evaluation", "Data Explorer"]
st.session_state.setdefault("page", PAGES[0])


def go_to(p):
    st.session_state["page"] = p


with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">T</div><div><div class="name">Review Intelligence</div>'
                '<div class="sub">Text Clustering · PRDECT-ID</div></div></div><div class="nav-label">Dashboard</div>',
                unsafe_allow_html=True)
    for p in PAGES:
        ui.nav_button(p, f"nav_{p}", st.session_state["page"] == p, lambda p=p: go_to(p))
    st.markdown('<div class="side-note"><b>Dataset</b><br>PRDECT-ID, Tokopedia product reviews in Indonesian. Source: '
                '<a href="https://data.mendeley.com/datasets/574v66hf2v/1" target="_blank">Mendeley Data</a>.<br><br>'
                'Emotion, Sentiment, and Category labels are used for evaluation only, never for training or choosing k.</div>',
                unsafe_allow_html=True)


# ================================================================== PAGE 1: OVERVIEW
def page_overview():
    ui.page_head("Overview", "Tokopedia Review Intelligence",
                 "Discovering hidden patterns and insights from Indonesian e-commerce reviews through unsupervised learning.")
    trained = datetime.datetime.fromtimestamp(os.path.getmtime(ART)).strftime("%d %b %Y, %H:%M")
    meta = [("Dataset", "PRDECT-ID (Mendeley Data)"), ("Reviews analyzed", fi(metrics["n_docs"])),
            ("Method", "TF-IDF → LSA → K-Means"),
            ("Config", f"n-gram {tf.ngram_range[0]}-{tf.ngram_range[1]} · min_df {tf.min_df} · LSA {svd.n_components} · k = {K}"),
            ("Model file updated", trained)]
    st.markdown('<div class="meta-row">' + "".join(f'<span class="meta"><b>{a}</b>{b}</span>' for a, b in meta) + "</div>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("Total reviews analyzed", fi(metrics["n_docs"]), "after cleaning and deduplication"), unsafe_allow_html=True)
    c2.markdown(kpi("Number of clusters", K, "K-Means"), unsafe_allow_html=True)
    c3.markdown(kpi("Silhouette score", ff(metrics["silhouette"]), "cosine distance · higher is better"), unsafe_allow_html=True)
    if "Sentiment" in metrics:
        c4.markdown(kpi("NMI score (Sentiment)", ff(metrics["Sentiment"]["NMI"]), "external evaluation"), unsafe_allow_html=True)

    left, right = st.columns([1.15, 1])
    with left, card("flow"):
        card_title("Data processing overview", "Number of reviews at each stage. The dashed line marks the 5,000-instance minimum.")
        stages = [("Raw dataset", log.get("raw")), ("After missing-value removal", log.get("drop_nan")),
                  ("After duplicate removal", log.get("drop_dup")), ("After text preprocessing", log.get("final"))]
        stages = [(a, b) for a, b in stages if b is not None]
        if stages:
            fig = go.Figure(go.Bar(x=[b for _, b in stages], y=[a for a, _ in stages], orientation="h",
                                   marker_color=[ui.LAVENDER] * (len(stages) - 1) + [ui.PRIMARY],
                                   text=[fi(b) for _, b in stages], textposition="outside"))
            fig.add_vline(x=5000, line_dash="dash", line_color=ui.INK, line_width=1)
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(range=[0, max(b for _, b in stages) * 1.15], showticklabels=False)
            show(fig, 280)
        else:
            empty_state("No processing log", "The training log was not saved in artifacts.joblib.")
    with right, card("donut"):
        card_title("Cluster distribution", "Share of reviews assigned to each cluster.")
        fig = go.Figure(go.Pie(labels=[f"C{c}" for c in clusters], values=sizes.values, hole=0.62, sort=False,
                               marker=dict(colors=[COLOR[c] for c in clusters], line=dict(color="#fff", width=2)),
                               textinfo="percent", hovertemplate="%{label}: %{value} reviews (%{percent})<extra></extra>"))
        fig.add_annotation(text=f"<b>{fi(sizes.sum())}</b><br>reviews", showarrow=False, font=dict(size=14))
        fig.update_layout(legend=dict(orientation="v", x=1.0, y=0.5))
        show(fig, 280)

    left, right = st.columns([0.7, 1.9])
    with left, card("size"):
        card_title("Cluster size comparison", "Number of reviews per cluster.")
        fig = go.Figure(go.Bar(x=[f"C{c}" for c in clusters], y=sizes.values, marker_color=[COLOR[c] for c in clusters],
                               text=[fi(v) for v in sizes.values], textposition="outside"))
        fig.update_yaxes(showgrid=False, showticklabels=False, range=[0, sizes.max() * 1.18])
        show(fig, 300)
    with right, card("summary"):
        card_title("Cluster summary", "Top keywords come from the trained model. Dominant sentiment describes the cluster; it is not used to form it.")
        rows = []
        for c in clusters:
            d, s = dominant(df[df.cluster == c])
            rows.append({"Cluster": f"C{c}", "Total reviews": int(sizes[c]), "Percentage": sizes[c] / sizes.sum() * 100,
                         "Top keywords": ", ".join(top[c][:4]), "Dominant sentiment": f"{d} ({s * 100:.0f}%)" if d else "n/a"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=min(36 * (len(rows) + 1) + 3, 330),
                     column_config={"Cluster": st.column_config.TextColumn("Cluster", width="small"),
                                    "Total reviews": st.column_config.NumberColumn("Total reviews", format="%d", width="small"),
                                    "Percentage": st.column_config.ProgressColumn("Percentage", format="%.1f%%", min_value=0, max_value=100, width="small"),
                                    "Top keywords": st.column_config.TextColumn("Top keywords", width="medium"),
                                    "Dominant sentiment": st.column_config.TextColumn("Dominant sentiment", width="small")})

    st.markdown('<div class="card-title" style="margin:.4rem 0 .7rem">Highlight insights</div>', unsafe_allow_html=True)
    big, small = int(sizes.idxmax()), int(sizes.idxmin())
    ratio = sizes.max() / max(sizes.min(), 1)
    lead = max(clusters, key=lambda c: weight(c, top[c][0]) if not np.isnan(weight(c, top[c][0])) else -1)
    ins = [("Largest cluster", f"C{big}", f"{fi(sizes[big])} reviews, {sizes[big] / sizes.sum() * 100:.1f}% of the data. Keywords: {', '.join(top[big][:3])}."),
           ("Smallest cluster", f"C{small}", f"{fi(sizes[small])} reviews, {sizes[small] / sizes.sum() * 100:.1f}% of the data. Keywords: {', '.join(top[small][:3])}."),
           ("Size imbalance", f"{ratio:.1f}× ", f"The largest cluster has {ratio:.1f} times as many reviews as the smallest.")]
    if not np.isnan(weight(lead, top[lead][0])):
        ins.append(("Strongest keyword", f'"{top[lead][0]}"', f"Highest mean TF-IDF weight ({weight(lead, top[lead][0]):.3f}), found in C{lead}."))
    cols = st.columns(len(ins))
    for col, (a, b, c_) in zip(cols, ins):
        col.markdown(ui.insight(a, b, c_), unsafe_allow_html=True)
    if "Sentiment" in df:
        best = max(clusters, key=lambda c: dominant(df[df.cluster == c])[1])
        d, s = dominant(df[df.cluster == best])
        note(f"Highest share of a single sentiment: C{best}, where {s * 100:.0f}% of reviews are {d}. "
             f"Overall NMI between clusters and Sentiment is {ff(metrics['Sentiment']['NMI'])} (0 = unrelated, 1 = identical).")


# ================================================================== PAGE 2: CLUSTER EXPLORATION
@fragment
def cluster_map():
    with card("map"):
        card_title("Cluster map", "PCA projection (2D) of the LSA space. Hover to read a review.")
        by = st.radio("Color by", ["Cluster"] + GT, horizontal=True, key="map_by")
        hd = {"snippet": True, "x": False, "y": False}
        if by == "Cluster":
            fig = px.scatter(df, x="x", y="y", color="cluster_s", hover_data={**hd, "cluster_s": False},
                             color_discrete_map={f"C{c}": COLOR[c] for c in clusters}, category_orders={"cluster_s": [f"C{c}" for c in clusters]})
        else:
            fig = px.scatter(df, x="x", y="y", color=by, hover_data=hd, color_discrete_sequence=ui.LABEL_COLORS)
        fig.update_traces(marker=dict(size=5, opacity=0.75))
        fig.update_xaxes(showticklabels=False, title=None)
        fig.update_yaxes(showticklabels=False, title=None, showgrid=False)
        show(fig, 460)


def page_exploration():
    ui.page_head("Cluster Exploration", "Explore each cluster", "Inspect keywords, composition, and the most representative reviews of every cluster.")
    with card("select"):
        a, b = st.columns([1, 3])
        with a:
            c = cluster_select("expl")
        sub = df[df.cluster == c]
        with b:
            st.markdown(f'<div class="small-label">Top 10 keywords</div>{chips(top[c][:10])}', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Cluster ID", f"C{c}", "selected"), unsafe_allow_html=True)
    k2.markdown(kpi("Total reviews", fi(len(sub))), unsafe_allow_html=True)
    k3.markdown(kpi("Percentage", f"{len(sub) / len(df) * 100:.1f}%", "of all reviews"), unsafe_allow_html=True)
    if "Customer Rating" in df and sub["Customer Rating"].notna().any():
        k4.markdown(kpi("Avg. customer rating", ff(sub["Customer Rating"].mean(), 2), f"all data: {ff(df['Customer Rating'].mean(), 2)}"), unsafe_allow_html=True)
    else:
        k4.markdown(kpi("Avg. customer rating", "n/a", "column not available"), unsafe_allow_html=True)

    cluster_map()

    l, r = st.columns(2)
    with l, card("wc"):
        card_title("Word cloud", "Built from the preprocessed text of this cluster.")
        st.image(wc_image(c, COLOR[c]))
    with r, card("terms"):
        card_title("Top terms analysis", "Bar length is the mean TF-IDF weight of the term across reviews in this cluster.")
        terms = top[c][:10]
        ws = [weight(c, t) for t in terms]
        fig = go.Figure(go.Bar(x=ws, y=terms, orientation="h", marker_color=COLOR[c], text=[ff(w) for w in ws], textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(showticklabels=False, range=[0, max(ws) * 1.2])
        show(fig, 330)

    with card("comp"):
        card_title("Cluster composition", "How each cluster splits across the original labels. Labels were never used to build the clusters.")
        if not GT:
            empty_state("No label columns", "Sentiment, Emotion, or Category were not found in the dataset.")
        else:
            a, b = st.columns([2, 2])
            var = a.radio("Compare by", GT, horizontal=True, key="comp_var")
            mode = b.radio("Show", ["Share within cluster", "Number of reviews"], horizontal=True, key="comp_mode")
            d = df[["cluster", var]].copy()
            if d[var].nunique() > 8:
                keep = d[var].value_counts().head(8).index
                d[var] = d[var].where(d[var].isin(keep), "Other")
            ct = pd.crosstab(d["cluster"], d[var]).reindex(clusters).fillna(0)
            if mode.startswith("Share"):
                ct = ct.div(ct.sum(axis=1), axis=0)
            fig = go.Figure()
            for i, col in enumerate(ct.columns):
                fig.add_bar(y=[f"C{x}" for x in ct.index], x=ct[col], name=str(col), orientation="h",
                            marker_color=ui.LABEL_COLORS[i % len(ui.LABEL_COLORS)])
            fig.update_layout(barmode="stack")
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(tickformat=".0%" if mode.startswith("Share") else None)
            show(fig, 60 + 38 * K + 40)
            if var == "Category" and df["Category"].nunique() > 8:
                st.caption("Only the 8 most frequent categories are shown; the rest are grouped as Other.")

    st.markdown('<div class="card-title" style="margin:.4rem 0 .3rem">Representative reviews</div>'
                '<div class="card-sub">Reviews closest to the centroid of the selected cluster in LSA space.</div>', unsafe_allow_html=True)
    n = st.slider("Number of reviews", 5, 10, 6, key="rep_n")
    idx = np.where(df.cluster.values == c)[0]
    best = idx[np.argsort(-(X[idx] @ centers_n[c]))[:n]]
    q1, q2 = st.columns(2)
    for j, i in enumerate(best):
        r_ = df.iloc[i]
        sim = f'<span class="tag">similarity {X[i] @ centers_n[c]:.2f}</span>'
        (q1 if j % 2 == 0 else q2).markdown(review_card(r_, c, sim), unsafe_allow_html=True)

    with card("cmp"):
        card_title("Cluster comparison", "Top keywords side by side, and how much the keyword lists of two clusters overlap (Jaccard index).")
        a, b = st.columns([1.1, 1])
        kw = pd.DataFrame({f"C{x}": top[x][:10] for x in clusters}, index=range(1, 11))
        kw.index.name = "Rank"
        a.dataframe(kw, height=390)
        sets = {x: set(top[x][:10]) for x in clusters}
        M = pd.DataFrame([[len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for j in clusters] for i in clusters],
                         index=[f"C{x}" for x in clusters], columns=[f"C{x}" for x in clusters])
        fig = px.imshow(M, text_auto=".2f", aspect="auto", color_continuous_scale=[[0, "#FFFFFF"], [1, ui.PRIMARY]], zmin=0, zmax=1)
        fig.update_coloraxes(showscale=False)
        fig.update_xaxes(side="top", title=None)
        fig.update_yaxes(title=None)
        show(fig, 390, b)


# ================================================================== PAGE 3: REVIEW ANALYZER
EXAMPLES = {
    "Fast delivery, neat packaging": "Barang sampai lebih cepat dari estimasi, packing rapi dan aman. Penjual ramah, recommended banget!",
    "Disappointed with quality": "Kecewa banget, barang tidak sesuai deskripsi dan cepat rusak. Tidak akan beli lagi.",
    "Size and material": "Ukurannya agak kekecilan, tapi bahannya adem dan jahitannya rapi.",
}


def _example_changed():
    ex = st.session_state.get("rv_example")
    if ex in EXAMPLES:
        st.session_state["rv_text"] = EXAMPLES[ex]
        st.session_state["_rv_saved"] = EXAMPLES[ex]


def analyzer_single():
    if "rv_text" not in st.session_state:
        saved = st.session_state.get("_rv_saved", next(iter(EXAMPLES.values())))
        st.session_state["rv_text"] = saved
        st.session_state["rv_example"] = next((k for k, v in EXAMPLES.items() if v == saved), "Custom text")
    with card("input"):
        card_title("Review input", "Write an Indonesian product review. Results update when you press Ctrl+Enter.")
        st.selectbox("Try an example", ["Custom text"] + list(EXAMPLES), key="rv_example", on_change=_example_changed)
        txt = st.text_area("Review text", key="rv_text", height=110, placeholder="Tulis ulasan produk di sini...",
                           on_change=lambda: st.session_state.update(_rv_saved=st.session_state["rv_text"]))
    if not txt.strip():
        empty_state("Waiting for a review", "Type or paste a review above to see which cluster it belongs to.")
        return
    cleaned = clean_text(txt)
    if not cleaned:
        empty_state("Nothing left after preprocessing", "The text only contained stopwords or symbols. Try a longer sentence.")
        return
    v = pipe[:-1].transform([txt])
    sims = (v @ centers_n.T).ravel()
    pred = int(pipe.predict([txt])[0])
    kws = {w for t in top[pred] for w in t.split()}
    body = "".join(f"<mark>{html.escape(p)}</mark>" if p.lower() in kws else html.escape(p) for p in re.split(r"(\w+)", txt))
    l, r = st.columns([1.1, 1])
    with l, card("pred"):
        card_title("Prediction result")
        st.markdown(f'<div class="small-label">Predicted cluster</div><div class="pred" style="color:{COLOR[pred]}">Cluster {pred}</div>'
                    f'<div class="small-label">Top keywords of this cluster</div>{chips(top[pred])}'
                    f'<div class="small-label">Review with cluster keywords highlighted</div><div class="rv-text">{body}</div>'
                    f'<div class="small-label">Cleaned review (after preprocessing)</div><div class="mono">{html.escape(cleaned)}</div>'
                    f'<div class="small-label">Cluster similarity</div><div>{pill(f"cosine {sims[pred]:.3f}", COLOR[pred])}</div><div style="height:.5rem"></div>',
                    unsafe_allow_html=True)
    with r, card("sims"):
        card_title("Similarity to each centroid", "Cosine similarity in LSA space. The highest bar is the assigned cluster.")
        fig = go.Figure(go.Bar(x=sims, y=[f"C{c}" for c in clusters], orientation="h",
                               marker_color=[COLOR[c] if c == pred else ui.LAVENDER for c in clusters],
                               text=[ff(s, 2) for s in sims], textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(showticklabels=False, range=[min(0, sims.min()) - 0.02, max(1, sims.max()) + 0.18])
        show(fig, 60 + 38 * K + 40)
    with card("similar"):
        card_title("Similar reviews in the dataset", "The five closest reviews by cosine similarity in LSA space.")
        sc = X @ v.ravel()
        for i in np.argsort(-sc)[:5]:
            row = df.iloc[i]
            st.markdown(review_card(row, int(row.cluster), f'<span class="tag">similarity {sc[i]:.2f}</span>'), unsafe_allow_html=True)


def analyzer_batch():
    with card("upload"):
        card_title("Cluster a new dataset", "Upload a CSV, choose the review column, and each row is assigned to a cluster by the trained model. No retraining happens.")
        use_sample = st.toggle("Use 300 reviews from the dataset as a demo", key="batch_demo")
        up = None if use_sample else st.file_uploader("CSV file", type="csv")
    d = None
    if use_sample:
        d = df[[TEXT]].sample(300, random_state=1).reset_index(drop=True)
    elif up is not None:
        try:
            d = pd.read_csv(up)
        except UnicodeDecodeError:
            up.seek(0)
            d = pd.read_csv(up, encoding="latin-1")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")
    if d is None:
        empty_state("No file yet", "Upload a CSV with a review column to get started, or switch on the demo toggle.")
        return
    col = st.selectbox("Review column", d.columns, index=list(d.columns).index(TEXT) if TEXT in d.columns else 0)
    d = d.dropna(subset=[col]).copy()
    keep = d[col].astype(str).map(clean_text).str.len() > 0
    skipped = int((~keep).sum())
    d = d[keep].copy()
    if d.empty:
        empty_state("No usable rows", "Every row was empty after preprocessing.")
        return
    d["cluster"] = pipe.predict(d[col].astype(str))
    d["top_keywords"] = d["cluster"].map(lambda c: ", ".join(top[c][:4]))
    a, b, c3 = st.columns(3)
    a.markdown(kpi("Rows clustered", fi(len(d))), unsafe_allow_html=True)
    b.markdown(kpi("Rows skipped", fi(skipped), "empty after preprocessing"), unsafe_allow_html=True)
    c3.markdown(kpi("Clusters used", d["cluster"].nunique(), f"out of {K}"), unsafe_allow_html=True)
    vc = d["cluster"].value_counts().reindex(clusters).fillna(0).astype(int)
    l, r = st.columns([1.3, 1])
    with l, card("bdist"):
        card_title("Cluster distribution")
        fig = go.Figure(go.Bar(x=[f"C{c}" for c in clusters], y=vc.values, marker_color=[COLOR[c] for c in clusters],
                               text=vc.values, textposition="outside"))
        fig.update_yaxes(showgrid=False, showticklabels=False, range=[0, max(vc.max(), 1) * 1.18])
        show(fig, 280)
    with r, card("bdonut"):
        card_title("Share")
        fig = go.Figure(go.Pie(labels=[f"C{c}" for c in clusters], values=vc.values, hole=0.6, sort=False,
                               marker=dict(colors=[COLOR[c] for c in clusters], line=dict(color="#fff", width=2)), textinfo="percent"))
        fig.update_layout(showlegend=False)
        show(fig, 280)
    with card("btable"):
        card_title("Results")
        pick = st.multiselect("Filter clusters", clusters, format_func=lambda c: f"Cluster {c}", key="batch_filter")
        shown = d[d["cluster"].isin(pick)] if pick else d
        st.dataframe(shown, hide_index=True, height=360)
        st.download_button("Download results (CSV)", d.to_csv(index=False).encode("utf-8-sig"), "clustering_results.csv", "text/csv")


def page_analyzer():
    ui.page_head("Review Analyzer", "Try the model on new reviews", "Paste one review, or upload a file. Everything runs through the already trained pipeline.")
    mode = st.radio("Mode", ["Single review", "Batch (upload CSV)"], horizontal=True, label_visibility="collapsed", key="an_mode")
    if mode == "Single review":
        analyzer_single()
    else:
        analyzer_batch()


# ================================================================== PAGE 4: MODEL EVALUATION
@st.cache_data(show_spinner=False)
def read_results(mtime):
    """Return (dataframe atau None, pesan_error atau None)."""
    if not os.path.exists("results.csv"):
        return None, None
    try:
        r = pd.read_csv("results.csv")
    except Exception as e:  # noqa: BLE001
        return None, str(e)
    return (r if len(r) else None), None


@fragment
def crosstab_view():
    with card("xtab"):
        card_title("Cluster vs ground truth", "Rows are clusters, columns are original labels.")
        if not GT:
            empty_state("No label columns", "Nothing to compare against.")
            return
        a, b = st.columns([1, 1])
        g = a.selectbox("Label", GT, key="xt_label")
        norm = b.toggle("Percentage within each cluster", value=True, key="xt_norm")
        ct = pd.crosstab(df["cluster"], df[g], normalize="index" if norm else False).reindex(clusters).fillna(0)
        ct.index = [f"C{i}" for i in ct.index]
        fig = px.imshow(ct, aspect="auto", text_auto=".0%" if norm else True, color_continuous_scale=[[0, "#FFFFFF"], [1, ui.PRIMARY]])
        fig.update_coloraxes(showscale=False)
        fig.update_xaxes(side="top", title=None, tickangle=-35 if ct.shape[1] > 8 else 0)
        fig.update_yaxes(title=None)
        show(fig, max(280, 38 * K + 120))


def scenario_section():
    with card("scen"):
        card_title("Scenario comparison", "Read from results.csv. Each experiment writes one row.")
        r, err = read_results(os.path.getmtime("results.csv") if os.path.exists("results.csv") else 0)
        if err:
            empty_state("results.csv could not be read",
                        f"{html.escape(err)}<br>Check that every row has the same number of columns. Values that contain a comma must be quoted; "
                        "writing rows with pandas <code>to_csv</code> does this automatically.")
            return
        if r is None:
            empty_state("No experiments recorded yet",
                        "results.csv is empty or missing. Once the S1 (preprocessing), S2 (feature extraction), and S3 (algorithm and k) "
                        "experiments append rows, the comparison appears here automatically.")
            return
        ident = [c for c in ["scenario", "preprocessing", "features", "reducer", "algorithm", "k"] if c in r.columns]
        lower_better = {"davies_bouldin"}
        mcols = [c for c in r.columns if (c.startswith(("nmi", "ari", "v_measure", "homogeneity", "completeness")) or c in ("silhouette", "davies_bouldin"))
                 and pd.to_numeric(r[c], errors="coerce").notna().any()]
        if not mcols:
            empty_state("No metric columns", "results.csv has no recognizable metric columns yet.")
            return
        for c in mcols:
            r[c] = pd.to_numeric(r[c], errors="coerce")
        if "scenario" in r.columns:
            sel = st.multiselect("Scenarios", sorted(r["scenario"].dropna().unique()), default=sorted(r["scenario"].dropna().unique()), key="sc_sel")
            r = r[r["scenario"].isin(sel)]
        if r.empty:
            empty_state("Nothing selected", "Pick at least one scenario.")
            return
        r = r.copy()
        r["run"] = r[ident].astype(str).apply(lambda s: " | ".join(x for x in s if x not in ("nan", "")), axis=1) if ident else r.index.astype(str)
        label = lambda m: m.replace("_", " ").upper() if m.startswith(("nmi", "ari")) else m.replace("_", " ").title()
        m = st.selectbox("Primary metric (for ranking)", mcols, format_func=label, key="sc_metric")
        rr = r.dropna(subset=[m])
        if not rr.empty:
            best = rr.loc[rr[m].idxmin() if m in lower_better else rr[m].idxmax()]
            st.markdown(f'<div class="note"><b>Best by {label(m)}:</b> {html.escape(str(best["run"]))} with {best[m]:.3f} '
                        f'({"lower" if m in lower_better else "higher"} is better). A single metric does not define the best model; '
                        f'compare internal and external metrics together.</div>', unsafe_allow_html=True)
        multi = st.multiselect("Metrics to compare", mcols, default=mcols[:2], format_func=label, key="sc_multi")
        if multi:
            runs = list(r["run"])
            fig = make_subplots(rows=1, cols=len(multi), shared_yaxes=True, horizontal_spacing=0.04, subplot_titles=[label(x) for x in multi])
            scen = list(r["scenario"].dropna().unique()) if "scenario" in r.columns else [None]
            for si, sname in enumerate(scen):
                part = r if sname is None else r[r["scenario"] == sname]
                for j, mm in enumerate(multi):
                    fig.add_trace(go.Bar(y=part["run"], x=part[mm], orientation="h", name=str(sname) if sname else "runs",
                                         legendgroup=str(sname), showlegend=(j == 0), marker_color=ui.CLUSTER_COLORS[si % len(ui.CLUSTER_COLORS)],
                                         text=[ff(v) if pd.notna(v) else "" for v in part[mm]], textposition="outside"), row=1, col=j + 1)
            fig.update_yaxes(categoryorder="array", categoryarray=runs, autorange="reversed", automargin=True)
            for j, mm in enumerate(multi):
                top_v = pd.to_numeric(r[mm], errors="coerce").max()
                fig.update_xaxes(showticklabels=False, range=[0, (top_v if pd.notna(top_v) and top_v > 0 else 1) * 1.3], row=1, col=j + 1)
            fig.update_annotations(font_size=12)
            show(fig, 110 + 34 * len(runs), top=36)
            st.caption("Each panel has its own scale. Bar colors mark the scenario.")
        show_cols = ident + [c for c in mcols if c in (multi or mcols)]
        st.dataframe(r[show_cols].sort_values(m, ascending=m in lower_better), hide_index=True)


def page_evaluation():
    ui.page_head("Model Evaluation", "How good are the clusters?", "Internal metrics judge cluster structure without labels. External metrics compare clusters with the original labels.")
    st.markdown('<div class="card-title" style="margin-bottom:.6rem">Internal evaluation</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.markdown(kpi("Silhouette score", ff(metrics["silhouette"]), "higher is better · range −1 to 1"), unsafe_allow_html=True)
    b.markdown(kpi("Davies-Bouldin index", ff(metrics["davies_bouldin"]), "lower is better · min 0"), unsafe_allow_html=True)
    c.markdown(kpi("Documents evaluated", fi(metrics["n_docs"])), unsafe_allow_html=True)

    st.markdown('<div class="card-title" style="margin:.4rem 0 .6rem">External evaluation</div>', unsafe_allow_html=True)
    present = [g for g in GT if g in metrics]
    if present:
        cols = st.columns(len(present))
        for col, g in zip(cols, present):
            col.markdown(kpi(f"NMI · {g}", ff(metrics[g]["NMI"]), f"ARI {ff(metrics[g]['ARI'])} · V-measure {ff(metrics[g]['V-measure'])}"), unsafe_allow_html=True)
        ext = pd.DataFrame({g: metrics[g] for g in present}).T
        l, r = st.columns([1.2, 1])
        with l, card("extchart"):
            card_title("External metrics by ground truth", "NMI, ARI, Homogeneity, Completeness, and V-measure for each label.")
            long = ext.reset_index(names="Label").melt("Label", var_name="Metric", value_name="Score")
            fig = px.bar(long, x="Metric", y="Score", color="Label", barmode="group", color_discrete_sequence=[ui.PRIMARY, "#B77BC1", ui.PINK])
            fig.update_yaxes(range=[0, max(0.05, long["Score"].max() * 1.15)])
            show(fig, 340)
        with r, card("exttable"):
            card_title("Score table")
            st.dataframe(ext.T, height=38 * (len(ext.columns) + 1) + 8,
                         column_config={c_: st.column_config.NumberColumn(format="%.3f") for c_ in ext.T.columns})
            st.caption("Random clustering scores close to 0 on NMI and ARI.")
    else:
        empty_state("No external metrics", "artifacts.joblib has no ground-truth evaluation.")

    crosstab_view()
    scenario_section()

    with card("interp"):
        card_title("How to read these results")
        st.markdown(
            "**Internal evaluation** measures cluster structure without any labels: how compact each cluster is and how far apart clusters are. "
            "On sparse text vectors such as TF-IDF with LSA, a silhouette near zero is common and does not mean the clustering failed.\n\n"
            "**External evaluation** compares the clusters with the original Sentiment, Emotion, and Category labels. These labels were not used to train the model "
            "or to choose k. A cluster can be coherent in meaning and still score low here, because reviews often group by topic or tone rather than by label.\n\n"
            "Use both views together, and look at the keywords and example reviews of each cluster before drawing conclusions.")


# ================================================================== PAGE 5: DATA EXPLORER
def page_data():
    ui.page_head("Data Explorer", "Browse the clustered dataset", "Filter, search, and export reviews together with their assigned cluster.")
    orig = df[ORIG_COLS]
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Total rows", fi(len(df)), "after cleaning"), unsafe_allow_html=True)
    k2.markdown(kpi("Total columns", len(ORIG_COLS)), unsafe_allow_html=True)
    k3.markdown(kpi("Missing values", fi(int(orig.isna().sum().sum())), "across all columns"), unsafe_allow_html=True)
    k4.markdown(kpi("Unique clusters", df["cluster"].nunique(), f"{len(GT)} label column(s)"), unsafe_allow_html=True)

    with card("filters"):
        card_title("Filters")
        f1, f2, f3, f4 = st.columns(4)
        fc = f1.multiselect("Cluster", clusters, format_func=lambda c: f"Cluster {c}", key="f_cluster")
        fs = f2.multiselect("Sentiment", sorted(df["Sentiment"].dropna().unique()), key="f_sent") if "Sentiment" in df else []
        fe = f3.multiselect("Emotion", sorted(df["Emotion"].dropna().unique()), key="f_emo") if "Emotion" in df else []
        fk = f4.multiselect("Category", sorted(df["Category"].dropna().unique()), key="f_cat") if "Category" in df else []
        q = st.text_input("Search in reviews", key="f_q", placeholder="e.g. cepat, rusak, kurir")
    m = pd.Series(True, index=df.index)
    if fc:
        m &= df["cluster"].isin(fc)
    if fs:
        m &= df["Sentiment"].isin(fs)
    if fe:
        m &= df["Emotion"].isin(fe)
    if fk:
        m &= df["Category"].isin(fk)
    if q.strip():
        m &= df[TEXT].astype(str).str.contains(q.strip(), case=False, regex=False, na=False)
    out = df[m]

    with card("table"):
        card_title("Data table", f"Showing {fi(len(out))} of {fi(len(df))} reviews.")
        if out.empty:
            empty_state("No reviews match", "Loosen the filters or change the search text.")
        else:
            cols = [c for c in [TEXT, "clean", "cluster", "Sentiment", "Emotion", "Category", "Customer Rating"] if c in out.columns]
            cfg = {TEXT: st.column_config.TextColumn(TEXT, width="medium"), "clean": st.column_config.TextColumn("Clean", width="medium"),
                   "cluster": st.column_config.NumberColumn("Cluster", format="%d", width="small")}
            st.dataframe(out[cols], hide_index=True, height=440, column_config=cfg)
    with card("export"):
        card_title("Export")
        e1, e2, _ = st.columns([1, 1, 2])
        e1.download_button("Filtered data (CSV)", out[ORIG_COLS].to_csv(index=False).encode("utf-8-sig"), "filtered_reviews.csv", "text/csv", disabled=out.empty)
        e2.download_button("Full clustering result (CSV)", df[ORIG_COLS].to_csv(index=False).encode("utf-8-sig"), "clustering_results_full.csv", "text/csv")


# ================================================================== router (hanya halaman aktif yang dijalankan)
PAGE_FUNCS = {"Overview": page_overview, "Cluster Exploration": page_exploration, "Review Analyzer": page_analyzer,
              "Model Evaluation": page_evaluation, "Data Explorer": page_data}
PAGE_FUNCS[st.session_state["page"]]()
