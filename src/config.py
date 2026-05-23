from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
V3_DIR = DATA_DIR / "V3"
ECOINVENT_CANDIDATES = DATA_DIR / "ecoinvent_process_rows.json"
OUTPUT_DIR = ROOT / "outputs"

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
TOPK_OUTPUTS = 20
RETRIEVE_POOL_SIZE = 200
COSINE_THRESHOLD = 0.0
