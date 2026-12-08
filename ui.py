"""Design system dan komponen UI untuk dashboard Tokopedia Review Intelligence.
Tidak berisi logika model. Semua angka yang ditampilkan dikirim dari app.py."""
import html

import streamlit as st

PRIMARY, LAVENDER, PINK = "#873B91", "#DCC5E5", "#E9C8DC"
BG, CARD, INK, LINE, MUTED = "#F8F7FA", "#FFFFFF", "#28242C", "#E8E4EB", "#7A7380"

# Satu warna tetap untuk tiap cluster, dipakai di semua halaman.
CLUSTER_COLORS = ["#873B91", "#E07A5F", "#3D8EB9", "#E9B44C", "#5FA777", "#C25B8F",
                  "#4F5D75", "#8D6E63", "#26A69A", "#B5838D", "#6C5CE7", "#A3B18A"]
# Palet netral-lavender untuk label ground truth (Sentiment, Emotion, Category).
LABEL_COLORS = ["#4B1F52", "#873B91", "#B77BC1", "#DCC5E5", "#E9C8DC", "#5E5A66", "#8C8A93",
                "#C9C5CE", "#A895AD", "#33293A"]

_NEW_ST = tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 50)


# ------------------------------------------------------------------ format
def fi(x):
    return f"{int(x):,}"


def ff(x, d=3):
    return f"{x:.{d}f}"


def hex_rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


# ------------------------------------------------------------------ CSS
def inject_css():
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Poppins:wght@500;600;700&display=swap');
:root {{ --primary:{PRIMARY}; --lav:{LAVENDER}; --pink:{PINK}; --bg:{BG}; --card:{CARD}; --ink:{INK}; --line:{LINE}; --muted:{MUTED}; }}
.stApp {{ background:var(--bg); color:var(--ink); }}
.stApp, .stApp p, .stApp li, .stApp label, .stApp td, .stApp th, .stApp textarea, .stApp input,
.stApp div[data-baseweb] {{ font-family:'Inter',sans-serif; }}
.block-container {{ padding:2rem 2.4rem 3rem; max-width:1320px; }}
#MainMenu, footer {{ visibility:hidden; }}
header[data-testid="stHeader"] {{ background:transparent; }}

/* sidebar */
[data-testid="stSidebar"] {{ background:#FFFFFF; border-right:1px solid var(--line); }}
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
    background:#F3EDF5; border-color:transparent; color:var(--primary); }}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"], [data-testid="stSidebar"] button[kind="primary"] {{
    background:var(--primary); border:1px solid var(--primary); color:#fff; }}
.side-note {{ font-size:.78rem; color:var(--muted); line-height:1.55; border-top:1px solid var(--line); padding-top:1rem; margin-top:1.4rem; }}
.side-note a {{ color:var(--primary); }}

/* header halaman */
.ph-eyebrow {{ font:600 .72rem 'Inter',sans-serif; letter-spacing:.12em; text-transform:uppercase; color:var(--primary); margin-bottom:.35rem; }}
.ph-title {{ font:600 2rem/1.2 'Poppins',sans-serif; color:var(--ink); margin:0 0 .35rem; letter-spacing:-.01em; }}
.ph-sub {{ color:var(--muted); font-size:.98rem; line-height:1.55; max-width:50rem; margin:0 0 1.2rem; }}
.meta-row {{ display:flex; flex-wrap:wrap; gap:.55rem; margin:0 0 1.4rem; }}
.meta {{ background:#fff; border:1px solid var(--line); border-radius:999px; padding:.3rem .85rem; font-size:.78rem; color:var(--ink); }}
.meta b {{ color:var(--primary); font-weight:600; margin-right:.3rem; }}

/* kartu */
[class*="st-key-card-"] {{ background:var(--card); border:1px solid var(--line) !important; border-radius:16px; padding:1.1rem 1.25rem .9rem;
    box-shadow:0 1px 2px rgba(40,36,44,.04), 0 4px 14px rgba(135,59,145,.05); margin-bottom:1rem; }}
.card-title {{ font:600 1.02rem 'Poppins',sans-serif; color:var(--ink); margin:0; }}
.card-sub {{ font-size:.8rem; color:var(--muted); margin:.15rem 0 .6rem; line-height:1.45; }}
.kpi {{ background:var(--card); border:1px solid var(--line); border-radius:16px; padding:1rem 1.15rem .9rem; position:relative; overflow:hidden;
        box-shadow:0 1px 2px rgba(40,36,44,.04), 0 4px 14px rgba(135,59,145,.05); margin-bottom:1rem; }}
.kpi::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--primary); }}
.kpi-label {{ font:500 .72rem 'Inter',sans-serif; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); }}
.kpi-value {{ font:600 2rem/1.25 'Poppins',sans-serif; color:var(--ink); margin:.15rem 0 .05rem; font-variant-numeric:tabular-nums; }}
.kpi-note {{ font-size:.78rem; color:var(--muted); min-height:1rem; }}
.insight {{ background:linear-gradient(180deg,#fff, #FBF8FC); border:1px solid var(--line); border-radius:16px; padding:1rem 1.1rem; height:100%;
            box-shadow:0 1px 2px rgba(40,36,44,.04); margin-bottom:1rem; }}
.insight .i-label {{ font:600 .68rem 'Inter',sans-serif; letter-spacing:.09em; text-transform:uppercase; color:var(--primary); }}
.insight .i-head {{ font:600 1.15rem 'Poppins',sans-serif; margin:.3rem 0 .25rem; color:var(--ink); }}
.insight .i-body {{ font-size:.82rem; color:var(--muted); line-height:1.5; }}

/* elemen kecil */
.chip {{ display:inline-block; background:#F3EDF5; color:var(--primary); border-radius:8px; padding:.15rem .6rem; margin:0 .3rem .35rem 0;
         font:500 .8rem 'Inter',sans-serif; }}
.pill {{ display:inline-block; border-radius:999px; padding:.1rem .6rem; font:600 .74rem 'Inter',sans-serif; margin-right:.35rem; }}
.tag {{ display:inline-block; border:1px solid var(--line); border-radius:6px; padding:.05rem .45rem; font-size:.72rem; color:var(--muted); margin-right:.3rem; }}
.review {{ background:#fff; border:1px solid var(--line); border-left-width:4px; border-radius:12px; padding:.8rem 1rem; margin-bottom:.7rem;
           font-size:.9rem; line-height:1.55; }}
.review .meta-line {{ margin-top:.5rem; }}
.pred {{ font:600 2.4rem/1.1 'Poppins',sans-serif; margin:.1rem 0 .6rem; }}
.rv-text {{ font-size:1rem; line-height:1.75; margin:.2rem 0 .8rem; }}
.rv-text mark {{ background:{hex_rgba(PRIMARY, .15)}; color:var(--ink); border-radius:4px; padding:0 .2rem; border-bottom:2px solid var(--primary); }}
.mono {{ font:400 .84rem 'ui-monospace','Consolas',monospace; color:var(--ink); background:#F8F7FA; border:1px solid var(--line); border-radius:8px; padding:.5rem .7rem; }}
.small-label {{ font:500 .7rem 'Inter',sans-serif; letter-spacing:.07em; text-transform:uppercase; color:var(--muted); margin:.6rem 0 .25rem; }}
.empty {{ border:1.5px dashed var(--lav); border-radius:16px; background:#FDFBFE; padding:1.6rem 1.4rem; text-align:center; }}
.empty .e-title {{ font:600 1rem 'Poppins',sans-serif; margin-bottom:.3rem; }}
.empty .e-body {{ color:var(--muted); font-size:.86rem; line-height:1.55; }}
.note {{ background:#F8F2FA; border-radius:12px; padding:.75rem 1rem; font-size:.84rem; line-height:1.55; color:var(--ink); }}

/* widget bawaan */
[data-baseweb="select"] > div, .stTextInput input, .stTextArea textarea {{ border-radius:10px !important; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:12px; overflow:hidden; }}
.stDownloadButton button, .stButton button[kind="primary"] {{ border-radius:10px; }}
.stDownloadButton button {{ background:var(--primary); color:#fff; border:none; }}
.stDownloadButton button:hover {{ background:#722F7B; color:#fff; }}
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
    st.markdown(f'<div class="card-title">{title}</div>' + (f'<div class="card-sub">{sub}</div>' if sub else '<div class="card-sub"></div>'),
                unsafe_allow_html=True)


def page_head(eyebrow, title, sub):
    st.markdown(f'<div class="ph-eyebrow">{eyebrow}</div><div class="ph-title">{title}</div><div class="ph-sub">{sub}</div>',
                unsafe_allow_html=True)


def kpi(label, value, note=""):
    return (f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
            f'<div class="kpi-note">{note}</div></div>')


def insight(label, head, body):
    return (f'<div class="insight"><div class="i-label">{label}</div><div class="i-head">{head}</div>'
            f'<div class="i-body">{body}</div></div>')


def chips(terms):
    return "".join(f'<span class="chip">{html.escape(str(t))}</span>' for t in terms)


def darken(h, f=0.4):
    """Campur warna dengan warna teks agar tetap terbaca di atas latar pucat."""
    h, i = h.lstrip("#"), INK.lstrip("#")
    mix = [round(int(h[k:k + 2], 16) * (1 - f) + int(i[k:k + 2], 16) * f) for k in (0, 2, 4)]
    return "#%02x%02x%02x" % tuple(mix)


def pill(text, color):
    return f'<span class="pill" style="background:{hex_rgba(color, .16)};color:{darken(color)}">{html.escape(str(text))}</span>'


def empty_state(title, body):
    st.markdown(f'<div class="empty"><div class="e-title">{title}</div><div class="e-body">{body}</div></div>',
                unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ plotly
def style_fig(fig, h=340):
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=8, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      colorway=CLUSTER_COLORS, font=dict(family="Inter, sans-serif", color=INK, size=12),
                      legend=dict(orientation="h", y=-0.2, title=None, font=dict(size=11)),
                      hoverlabel=dict(font_family="Inter, sans-serif"))
    fig.update_xaxes(showgrid=False, linecolor=LINE, tickcolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor="#F0ECF3", zeroline=False, linecolor=LINE)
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
    kind = "primary" if active else "secondary"
    try:
        return st.button(label, key=key, type=kind, width="stretch", on_click=on_click)
    except TypeError:
        return st.button(label, key=key, type=kind, use_container_width=True, on_click=on_click)
