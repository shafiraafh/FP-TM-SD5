"""Konstanta bersama untuk train.py dan app.py.

File ini ada supaya nama kolom, target, dan path artefak hanya didefinisikan satu kali.
Dengan begitu training dan dashboard tidak mungkin memakai path yang berbeda."""
import os

TEXT_COL = "Customer Review"
SEED = 42
SPLIT = (0.70, 0.15, 0.15)  # train, validation, test
MIN_CLASS_COUNT = 10        # kelas dengan data lebih sedikit dianggap tidak layak dilatih

# Urutan label di sini menjadi urutan kelas di seluruh dashboard.
TARGETS = {
    "sentiment": {"column": "Sentiment", "label": "Sentiment", "valid": ("Positive", "Negative", "Neutral")},
    "emotion": {"column": "Emotion", "label": "Emotion", "valid": ("Happy", "Sadness", "Fear", "Love", "Anger")},
}
DEFAULT_TARGET = "sentiment"

MODEL_DIR = "models"
DATA_DIR = os.path.join("data", "processed")


def artifact_path(target: str) -> str:
    """Path file joblib berisi pipeline terbaik dan seluruh hasil evaluasi untuk satu target."""
    return os.path.join(MODEL_DIR, f"{target}_artifacts.joblib")


def data_path(target: str) -> str:
    """Path CSV hasil preprocessing (lengkap dengan split dan prediksi) untuk satu target."""
    return os.path.join(DATA_DIR, f"{target}_classified.csv")
