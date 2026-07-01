from pathlib import Path

BASE_DIR = Path(__file__).parent

CV_FOLDS: int = 3
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
SEED: int = 42
CONF_THRESHOLD: float = 0.5
INPUT_FILE: Path =BASE_DIR / "data" / "raw" / "flw.xlsx"
