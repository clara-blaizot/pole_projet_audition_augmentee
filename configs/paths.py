from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
EAR_PHOTOS_DIR = DATA_DIR / "raw/binural-updates/ear_photos"
ANTHROPOMETRIC_DATA = DATA_DIR / "raw/CIPIC_hrtf_database/anthropometry/anthro.mat"
HRTF_DIR = DATA_DIR / "raw/cipic"
