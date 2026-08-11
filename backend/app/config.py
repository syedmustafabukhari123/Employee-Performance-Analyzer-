from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "Dataset"
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT_DIR / "backend" / "models"))
DATA_PATH = os.getenv("DATA_PATH", "")
PCA_VARIANCE_TARGET = float(os.getenv("PCA_VARIANCE_TARGET", "0.95"))
PCA_COMPONENTS = int(os.getenv("PCA_COMPONENTS", "6"))
PCA_VISUALIZATION_COMPONENTS = int(os.getenv("PCA_VISUALIZATION_COMPONENTS", "2"))
K_MIN = int(os.getenv("K_MIN", "2"))
K_MAX = int(os.getenv("K_MAX", "8"))
