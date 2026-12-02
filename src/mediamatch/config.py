"""Central settings so numbers in the README and resume come from one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
ART_DIR = ROOT / "artifacts"

SEED = 42
K = 10                      # top-K used for all ranking metrics
POSITIVE_THRESHOLD = 4.0    # rating >= 4 counts as "liked / engaged"
MIN_USER_RATINGS = 20
MIN_ITEM_RATINGS = 20
VAL_FRAC = 0.10             # last 10-20% of each user's history -> validation
TEST_FRAC = 0.20            # last 20% of each user's history -> test
EVAL_USER_CAP = 5000        # max users used for ranking evaluation (keeps it fast)
