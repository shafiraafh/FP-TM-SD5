"""Design system dan komponen UI untuk dashboard Tokopedia Review Intelligence.
Tidak berisi logika model. Semua angka yang ditampilkan dikirim dari app.py."""
import html

import streamlit as st

# ------------------------------------------------------------------ palet
GREEN, DARK_GREEN = "#03AC0E", "#00880C"
BLUE, ORANGE, RED, YELLOW = "#0288D1", "#FFB300", "#E53935", "#FFD600"
GREY, INK, MUTED, WHITE, BG = "#BDBDBD", "#212121", "#757575", "#FFFFFF", "#F5F5F5"
PRIMARY, CARD = GREEN, WHITE
LINE, GRID = "#E0E0E0", "#EEEEEE"            # garis dan grid: turunan netral dari Grey
GREEN_TINT, GREEN_WASH = "#E8F6E9", "#F3FAF3"  # latar hijau sangat muda untuk chip, hover, dan note

# Warna kelas. Tiap kelas selalu memakai warna yang sama di semua halaman.
SENTIMENT_COLORS = {"Positive": GREEN, "Negative": RED, "Neutral": ORANGE}
EMOTION_COLORS = {"Happy": GREEN, "Love": YELLOW, "Sadness": BLUE, "Fear": ORANGE, "Anger": RED}
# Warna tiap algoritma (merah dihindari agar tidak terbaca sebagai Negative).
MODEL_COLORS = [GREEN, BLUE, ORANGE, MUTED, DARK_GREEN, GREY]
CHART_COLORS = MODEL_COLORS
FALLBACK_COLORS = [GREEN, BLUE, ORANGE, RED, MUTED, DARK_GREEN, YELLOW, GREY]

_NEW_ST = tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 50)


# ------------------------------------------------------------------ format
def fi(x):
    """Format bilangan bulat dengan pemisah ribuan."""
    return f"{int(x):,}"


def ff(x, d=3):
    """Format desimal dengan d digit."""
    return f"{x:.{d}f}"


def pct(x, d=1):
    """Format proporsi 0-1 sebagai persen."""
    return f"{x * 100:.{d}f}%"


def prob_pct(p, d=1):
    """Format probabilitas 0-1 sebagai persen; nilai ekstrem ditulis >99.9% atau <0.1% agar tidak terbaca sebagai kepastian."""
    if p > 0.9995:
        return ">99.9%"
    if p < 0.0005:
        return "<0.1%"
    return f"{p * 100:.{d}f}%"


def hex_rgba(h, a):
    """Ubah warna hex menjadi rgba() dengan alpha a."""
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def class_color(target, label, i=0):
    """Warna tetap untuk satu kelas. Sentiment dan Emotion punya peta sendiri; lainnya memakai urutan cadangan."""
    table = SENTIMENT_COLORS if target == "sentiment" else EMOTION_COLORS if target == "emotion" else {}
    return table.get(label, FALLBACK_COLORS[i % len(FALLBACK_COLORS)])


# ------------------------------------------------------------------ CSS
def inject_css():
    """Suntikkan seluruh CSS dashboard. Warna widget bawaan Streamlit diatur di .streamlit/config.toml."""
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Poppins:wght@500;600;700&display=swap');
:root {{ --primary:{GREEN}; --dark-green:{DARK_GREEN}; --blue:{BLUE}; --orange:{ORANGE}; --red:{RED}; --grey:{GREY}; --tint:{GREEN_TINT};
        --bg:{BG}; --card:{CARD}; --ink:{INK}; --line:{LINE}; --muted:{MUTED}; }}
.stApp {{ background:var(--bg); color:var(--ink); }}
.stApp, .stApp p, .stApp li, .stApp label, .stApp td, .stApp th, .stApp textarea, .stApp input,
.stApp div[data-baseweb] {{ font-family:'Inter',sans-serif; }}
.block-container {{ padding:2rem 2.4rem 3rem; max-width:1320px; }}
#MainMenu, footer {{ visibility:hidden; }}
header[data-testid="stHeader"] {{ background:transparent; }}

/* sidebar */
[data-testid="stSidebar"] {{ background:{WHITE}; border-right:1px solid var(--line); }}
[data-testid="stSidebar"] .block-container {{ padding:1.4rem 1rem; }}
.brand {{ display:flex; align-items:center; gap:.65rem; margin-bottom:1.5rem; }}
.brand .logo {{ width:34px; height:34px; border-radius:10px; background:var(--primary); color:#fff; display:flex; align-items:center;
                justify-content:center; font:700 1rem 'Poppins',sans-serif; }}
.brand .name {{ font:600 .95rem/1.2 'Poppins',sans-serif; color:var(--ink); }}
.brand .sub {{ font-size:.72rem; color:var(--muted); }}
.nav-label {{ font:500 .68rem 'Inter',sans-serif; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); margin:0 0 .5rem .3rem; }}
[data-testid="stSidebar"] .stButton button {{ justify-content:flex-start; text-align:left; border-radius:10px; padding:.55rem .8rem;
    font-weight:500; font-size:.9rem; margin-bottom:.15rem; box-shadow:none; }}
[data-testid="stSidebar"] .stButton button > div, [data-testid="stSidebar"] .stButton button p {{ text-align:left; justify-content:flex-start; width:100%; }}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"], [data-testid="stSidebar"] button[kind="secondary"] {{
    background:transparent; border:1px solid transparent; color:var(--ink); }}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover, [data-testid="stSidebar"] button[kind="secondary"]:hover {{
    background:var(--tint); border-color:transparent; color:var(--dark-green); }}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"], [data-testid="stSidebar"] button[kind="primary"] {{
    background:var(--primary); border:1px solid var(--primary); color:#fff; font-weight:600; }}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover, [data-testid="stSidebar"] button[kind="primary"]:hover {{
    background:var(--dark-green); border-color:var(--dark-green); color:#fff; }}
.side-note {{ font-size:.78rem; color:var(--muted); line-height:1.55; border-top:1px solid var(--line); padding-top:1rem; margin-top:1.4rem; }}
.side-note a {{ color:var(--dark-green); }}

/* header halaman */
.ph-eyebrow {{ font:600 .72rem 'Inter',sans-serif; letter-spacing:.12em; text-transform:uppercase; color:var(--dark-green); margin-bottom:.35rem; }}
.ph-title {{ font:600 2rem/1.2 'Poppins',sans-serif; color:var(--ink); margin:0 0 .35rem; letter-spacing:-.01em; }}
.ph-sub {{ color:var(--muted); font-size:.98rem; line-height:1.55; max-width:50rem; margin:0 0 1.2rem; }}
.meta-row {{ display:flex; flex-wrap:wrap; gap:.55rem; margin:0 0 1.4rem; }}
.meta {{ background:#fff; border:1px solid var(--line); border-radius:999px; padding:.3rem .85rem; font-size:.78rem; color:var(--ink); }}
.meta b {{ color:var(--dark-green); font-weight:600; margin-right:.3rem; }}

/* kartu */
[class*="st-key-card-"] {{ background:var(--card); border:1px solid var(--line) !important; border-radius:16px; padding:1.1rem 1.25rem .9rem;
    box-shadow:0 1px 2px rgba(33,33,33,.04), 0 4px 14px rgba(3,172,14,.05); margin-bottom:1rem; }}
.card-title {{ font:600 1.02rem 'Poppins',sans-serif; color:var(--ink); margin:0; }}
.card-sub {{ font-size:.8rem; color:var(--muted); margin:.15rem 0 .6rem; line-height:1.45; }}
.kpi {{ background:var(--card); border:1px solid var(--line); border-radius:16px; padding:1rem 1.15rem .9rem; position:relative; overflow:hidden;
        box-shadow:0 1px 2px rgba(33,33,33,.04), 0 4px 14px rgba(3,172,14,.05); margin-bottom:1rem; }}
.kpi::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--primary); }}
.kpi-label {{ font:500 .72rem 'Inter',sans-serif; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); }}
.kpi-value {{ font:600 2rem/1.25 'Poppins',sans-serif; color:var(--ink); margin:.15rem 0 .05rem; font-variant-numeric:tabular-nums; }}
.kpi-note {{ font-size:.78rem; color:var(--muted); min-height:1rem; }}
.insight {{ background:linear-gradient(180deg,#fff, {GREEN_WASH}); border:1px solid var(--line); border-radius:16px; padding:1rem 1.1rem; height:100%;
            box-shadow:0 1px 2px rgba(33,33,33,.04); margin-bottom:1rem; }}
.insight .i-label {{ font:600 .68rem 'Inter',sans-serif; letter-spacing:.09em; text-transform:uppercase; color:var(--dark-green); }}
.insight .i-head {{ font:600 1.15rem 'Poppins',sans-serif; margin:.3rem 0 .25rem; color:var(--ink); }}
.insight .i-body {{ font-size:.82rem; color:var(--muted); line-height:1.5; }}

/* elemen kecil */
.chip {{ display:inline-block; background:var(--tint); color:var(--dark-green); border-radius:8px; padding:.15rem .6rem; margin:0 .3rem .35rem 0;
         font:500 .8rem 'Inter',sans-serif; }}
.pill {{ display:inline-block; border-radius:999px; padding:.1rem .6rem; font:600 .74rem 'Inter',sans-serif; margin-right:.35rem; }}
.tag {{ display:inline-block; border:1px solid var(--line); border-radius:6px; padding:.05rem .45rem; font-size:.72rem; color:var(--muted); margin-right:.3rem; }}
.review {{ background:#fff; border:1px solid var(--line); border-left-width:4px; border-radius:12px; padding:.8rem 1rem; margin-bottom:.7rem;
           font-size:.9rem; line-height:1.55; }}
.review .meta-line {{ margin-top:.5rem; }}
.pred {{ font:600 2.4rem/1.1 'Poppins',sans-serif; margin:.1rem 0 .6rem; }}
.rv-text {{ font-size:1rem; line-height:1.75; margin:.2rem 0 .8rem; }}
.rv-text mark {{ color:var(--ink); border-radius:4px; padding:0 .2rem; }}
.mono {{ font:400 .84rem 'ui-monospace','Consolas',monospace; color:var(--ink); background:{BG}; border:1px solid var(--line); border-radius:8px; padding:.5rem .7rem; }}
.small-label {{ font:500 .7rem 'Inter',sans-serif; letter-spacing:.07em; text-transform:uppercase; color:var(--muted); margin:.6rem 0 .25rem; }}
.empty {{ border:1.5px dashed {GREY}; border-radius:16px; background:#fff; padding:1.6rem 1.4rem; text-align:center; }}
.empty .e-title {{ font:600 1rem 'Poppins',sans-serif; margin-bottom:.3rem; }}
.empty .e-body {{ color:var(--muted); font-size:.86rem; line-height:1.55; }}
.note {{ background:var(--tint); border-radius:12px; padding:.75rem 1rem; font-size:.84rem; line-height:1.55; color:var(--ink); }}
.note.warn {{ background:{hex_rgba(ORANGE, .14)}; }}
.pbar {{ display:flex; align-items:center; gap:.6rem; margin:.35rem 0; font-size:.84rem; }}
.pbar .p-name {{ width:5.5rem; color:var(--ink); }}
.pbar .p-track {{ flex:1; height:10px; background:{GRID}; border-radius:999px; overflow:hidden; }}
.pbar .p-fill {{ height:100%; border-radius:999px; }}
.pbar .p-val {{ width:3.6rem; text-align:right; font-variant-numeric:tabular-nums; color:var(--ink); font-weight:500; }}

/* widget bawaan */
[data-baseweb="select"] > div, .stTextInput input, .stTextArea textarea {{ border-radius:10px !important; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:12px; overflow:hidden; }}
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] {{ background:var(--primary); border:1px solid var(--primary); color:#fff; font-weight:600; border-radius:10px; }}
.stButton button[kind="primary"]:hover, .stButton button[data-testid="stBaseButton-primary"]:hover {{ background:var(--dark-green); border-color:var(--dark-green); color:#fff; }}
.stDownloadButton button {{ background:var(--primary); color:#fff; border:none; border-radius:10px; font-weight:600; }}
.stDownloadButton button:hover {{ background:var(--dark-green); color:#fff; }}
.stDownloadButton button:disabled {{ background:{GREY}; color:#fff; }}
hr {{ border-color:var(--line); }}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ komponen
def card(key):
    """Kartu putih dengan sudut membulat. Fallback ke container biasa di Streamlit lama."""
    try:
        return st.container(border=True, key=f"card-{key}")
    except TypeError:
        return st.container(border=True)


def card_title(title, sub=""):
    """Judul kartu dengan subjudul opsional."""
    st.markdown(f'<div class="card-title">{title}</div>' + (f'<div class="card-sub">{sub}</div>' if sub else '<div class="card-sub"></div>'),
                unsafe_allow_html=True)


def page_head(eyebrow, title, sub):
    """Header halaman: eyebrow, judul, dan deskripsi."""
    st.markdown(f'<div class="ph-eyebrow">{eyebrow}</div><div class="ph-title">{title}</div><div class="ph-sub">{sub}</div>',
                unsafe_allow_html=True)


def kpi(label, value, note=""):
    """HTML kartu KPI. Dipakai bersama st.markdown(..., unsafe_allow_html=True)."""
    return (f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
            f'<div class="kpi-note">{note}</div></div>')


def insight(label, head, body):
    """HTML kartu insight (label kecil, judul, penjelasan)."""
    return (f'<div class="insight"><div class="i-label">{label}</div><div class="i-head">{head}</div>'
            f'<div class="i-body">{body}</div></div>')


def chips(terms):
    """HTML deretan chip kata."""
    return "".join(f'<span class="chip">{html.escape(str(t))}</span>' for t in terms)


def darken(h, f=0.4):
    """Campur warna dengan warna teks agar tetap terbaca di atas latar pucat."""
    h, i = h.lstrip("#"), INK.lstrip("#")
    mix = [round(int(h[k:k + 2], 16) * (1 - f) + int(i[k:k + 2], 16) * f) for k in (0, 2, 4)]
    return "#%02x%02x%02x" % tuple(mix)


def pill(text, color):
    """HTML badge berwarna (latar transparan, teks digelapkan)."""
    return f'<span class="pill" style="background:{hex_rgba(color, .16)};color:{darken(color)}">{html.escape(str(text))}</span>'


def prob_bars(items):
    """HTML progress bar probabilitas. items = [(nama, nilai 0-1, warna, nilai_tampil)]."""
    return "".join(f'<div class="pbar"><span class="p-name">{html.escape(str(n))}</span><span class="p-track">'
                   f'<span class="p-fill" style="display:block;width:{max(v, 0) * 100:.1f}%;background:{c}"></span></span>'
                   f'<span class="p-val">{html.escape(str(shown))}</span></div>' for n, v, c, shown in items)


def highlight_html(parts, drops, color, floor=0.01):
    """Highlight kata pada teks yang sudah dipecah regex (indeks ganjil = kata).

    drops[j] adalah penurunan skor kelas prediksi jika kata ke-j dibuang; makin besar, makin pekat highlight-nya."""
    top = max([d for d in drops if d > floor], default=0)
    out, j = [], 0
    for i, p in enumerate(parts):
        if i % 2 == 1:
            d = drops[j]
            j += 1
            if d > floor and top > 0:
                out.append(f'<mark style="background:{hex_rgba(color, .18 + .42 * d / top)}">{html.escape(p)}</mark>')
                continue
        out.append(html.escape(p))
    return "".join(out)


def empty_state(title, body):
    """Kotak placeholder bergaris putus untuk kondisi kosong."""
    st.markdown(f'<div class="empty"><div class="e-title">{title}</div><div class="e-body">{body}</div></div>',
                unsafe_allow_html=True)


def note(text, warn=False):
    """Kotak catatan. warn=True memakai warna oranye."""
    st.markdown(f'<div class="note{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ plotly
def style_fig(fig, h=340):
    """Terapkan gaya Plotly seragam: font, warna deret, grid, legenda."""
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=8, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      colorway=CHART_COLORS, font=dict(family="Inter, sans-serif", color=INK, size=12),
                      legend=dict(orientation="h", y=-0.2, title=None, font=dict(size=11)),
                      hoverlabel=dict(font_family="Inter, sans-serif"))
    fig.update_xaxes(showgrid=False, linecolor=LINE, tickcolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=LINE)
    return fig


def show(fig, h=340, target=st, top=8):
    """Tampilkan grafik Plotly tanpa memicu warning use_container_width di Streamlit baru."""
    fig = style_fig(fig, h)
    fig.update_layout(margin=dict(l=0, r=0, t=top, b=0))
    cfg = {"displayModeBar": False}
    if _NEW_ST:
        target.plotly_chart(fig, width="stretch", config=cfg)
    else:
        target.plotly_chart(fig, use_container_width=True, config=cfg)


def nav_button(label, key, active, on_click):
    """Tombol navigasi sidebar; halaman aktif memakai gaya primary (hijau)."""
    kind = "primary" if active else "secondary"
    try:
        return st.button(label, key=key, type=kind, width="stretch", on_click=on_click)
    except TypeError:
        return st.button(label, key=key, type=kind, use_container_width=True, on_click=on_click)
