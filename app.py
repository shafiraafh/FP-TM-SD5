"""Prototipe Streamlit: Text Clustering ulasan produk Tokopedia (PRDECT-ID).
Jalankan: streamlit run app.py"""
import os
import joblib, pandas as pd, plotly.express as px, streamlit as st
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from preprocessing import clean_text  # wajib diimpor agar pipeline bisa di-unpickle

TEXT = "Customer Review"
st.set_page_config(page_title="Clustering Ulasan PRDECT-ID", layout="wide")


@st.cache_resource
def load():
    art = joblib.load("models/artifacts.joblib")
    return art, pd.read_csv("data/processed/clustered.csv"), pd.read_csv("data/processed/scatter.csv")


if not os.path.exists("models/artifacts.joblib"):
    st.error("Artefak belum ada. Jalankan `python train.py --csv <dataset.csv>` dulu.")
    st.stop()

art, df, scatter = load()
pipe, top, metrics = art["pipeline"], art["top_terms"], art["metrics"]
label = lambda c: f"Cluster {c}: " + ", ".join(top[c][:4])

st.title("Text Clustering Ulasan Produk Tokopedia")
st.caption(f"Dataset PRDECT-ID (Mendeley Data) · {metrics['n_docs']:,} ulasan · k = {metrics['k']}")
t1, t2, t3, t4 = st.tabs(["Prediksi Teks", "Upload CSV", "Evaluasi", "Visualisasi"])

with t1:
    txt = st.text_area("Masukkan ulasan produk:", "Barang bagus, pengiriman cepat, packing rapi", height=120)
    if st.button("Cari cluster", type="primary") and txt.strip():
        if not clean_text(txt):
            st.warning("Teks kosong setelah preprocessing. Coba kalimat yang lebih panjang.")
        else:
            c = int(pipe.predict([txt])[0])
            st.success(label(c))
            st.write("**Teks setelah preprocessing:**", clean_text(txt))
            st.write("**Kata kunci cluster:**", ", ".join(top[c]))
            st.write("**Contoh ulasan lain di cluster ini:**")
            st.dataframe(df[df.cluster == c][[TEXT]].head(5), use_container_width=True, hide_index=True)

with t2:
    up = st.file_uploader("Unggah CSV", type="csv")
    if up:
        d = pd.read_csv(up)
        col = st.selectbox("Kolom teks", d.columns, index=list(d.columns).index(TEXT) if TEXT in d else 0)
        d = d.dropna(subset=[col]).copy()
        d = d[d[col].map(clean_text).str.len() > 0]
        d["cluster"] = pipe.predict(d[col].astype(str))
        d["label_cluster"] = d["cluster"].map(label)
        st.dataframe(d.head(100), use_container_width=True)
        st.bar_chart(d["cluster"].value_counts().sort_index())
        st.download_button("Unduh hasil", d.to_csv(index=False).encode(), "hasil_clustering.csv", "text/csv")

with t3:
    st.subheader("Metrik internal")
    a, b, c = st.columns(3)
    a.metric("Silhouette (cosine)", f"{metrics['silhouette']:.3f}")
    b.metric("Davies-Bouldin", f"{metrics['davies_bouldin']:.3f}")
    c.metric("Jumlah dokumen", f"{metrics['n_docs']:,}")
    st.subheader("Metrik eksternal (terhadap ground truth)")
    ext = pd.DataFrame({g: metrics[g] for g in ["Emotion", "Sentiment", "Category"] if g in metrics}).T
    st.dataframe(ext.style.format("{:.3f}"), use_container_width=True)
    st.subheader("Crosstab cluster × label")
    gt = st.selectbox("Label pembanding", [g for g in ["Emotion", "Sentiment", "Category"] if g in df])
    ct = pd.crosstab(df["cluster"], df[gt], normalize="index").round(2)
    st.plotly_chart(px.imshow(ct, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                              labels=dict(x=gt, y="Cluster", color="Proporsi")), use_container_width=True)
    if os.path.exists("results.csv"):
        st.subheader("Perbandingan semua skenario")
        st.dataframe(pd.read_csv("results.csv"), use_container_width=True)

with t4:
    scatter["cluster"] = scatter["cluster"].astype(str)
    st.plotly_chart(px.scatter(scatter, x="x", y="y", color="cluster", hover_data=[TEXT], opacity=0.6,
                               title="Proyeksi PCA 2D (sampel)"), use_container_width=True)
    c = st.selectbox("Cluster", sorted(top), format_func=label)
    left, right = st.columns(2)
    wc = WordCloud(width=700, height=400, background_color="white").generate(" ".join(df[df.cluster == c]["clean"]))
    fig, ax = plt.subplots(); ax.imshow(wc); ax.axis("off"); left.pyplot(fig)
    right.write("**Top terms**"); right.write(", ".join(top[c]))
    right.write(f"Jumlah ulasan: {(df.cluster == c).sum():,}")
