"""Preprocessing teks ulasan berbahasa Indonesia.
Dipakai bersama oleh train.py dan app.py agar input pengguna diproses
persis seperti data latih."""
import re

SLANG = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak", "tdk": "tidak",
    "bgt": "banget", "bgt.": "banget", "mantul": "mantap", "yg": "yang", "dg": "dengan",
    "dgn": "dengan", "utk": "untuk", "udah": "sudah", "udh": "sudah", "sdh": "sudah",
    "blm": "belum", "jg": "juga", "krn": "karena", "sy": "saya", "brg": "barang",
    "trs": "terus", "tp": "tapi", "sm": "sama", "dr": "dari", "kl": "kalau",
    "tks": "terima kasih", "thx": "terima kasih", "makasih": "terima kasih",
}

# Stopword ringan. Negasi (tidak, belum, kurang, bukan, jangan) SENGAJA dipertahankan.
STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada",
    "adalah", "atau", "juga", "saya", "aku", "kami", "kita", "nya", "ya", "sih",
    "dong", "deh", "lah", "kok", "nih", "tuh", "pun", "oleh", "dalam", "akan",
    "saat", "ada", "sebagai", "para", "se",
}

_url = re.compile(r"http\S+|www\.\S+")
_non_alpha = re.compile(r"[^a-z\s]")
_repeat = re.compile(r"(.)\1{2,}")      # bagusssss -> bagus
_space = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = _url.sub(" ", text)
    text = _non_alpha.sub(" ", text)
    text = _repeat.sub(r"\1", text)
    tokens = [SLANG.get(t, t) for t in text.split()]
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return _space.sub(" ", " ".join(tokens)).strip()
