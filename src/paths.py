from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Define other key paths relative to the project root for the whole project to use
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
NORMALIZATION_STATS_DIR = PROCESSED_DATA_DIR / "stats"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
