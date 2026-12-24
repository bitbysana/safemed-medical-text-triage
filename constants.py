from pathlib import Path
from decouple import config

from shared.enums import RunProfile

ROOT = Path(__file__).resolve().parent
PROFILE = RunProfile(config("RUN_PROFILE", default=RunProfile.FULL))


def by_profile(full, cpu, quick):
    return {RunProfile.FULL: full, RunProfile.CPU: cpu, RunProfile.QUICK: quick}[PROFILE]


RAW_DIR = ROOT / "data/raw"
PROCESSED_DIR = ROOT / "data/processed"
PRETRAINED_DIR = ROOT / "models/pretrained/roberta-base"
FINETUNED_DIR = ROOT / "models" / by_profile("finetuned", "cpu", "quick")
OUTPUT_DIR = ROOT / "outputs" / PROFILE
SUMMARY_DIR = ROOT / "outputs/data"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"

RAW_CSV_NAME = "Combined Data.csv"
KAGGLE_DATASET = "suchintikasarkar/sentiment-analysis-for-mental-health"
KAGGLE_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"
OOD_REPO = "fancyzhx/ag_news"
OOD_FILE = "data/test-00000-of-00001.parquet"
MODEL_NAME = "FacebookAI/roberta-base"

SEED = 42
MIN_WORDS = 3
OOD_POOL_SIZE = 2000
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

EPOCHS = by_profile(full=2, cpu=2, quick=1)
MAX_LENGTH = by_profile(full=128, cpu=128, quick=64)
MAX_TRAIN_SAMPLES = by_profile(full=None, cpu=4000, quick=300)
FROZEN_LAYERS = by_profile(full=0, cpu=6, quick=6)
BATCH_SIZE = 16
WARMUP_RATIO = 0.06
WEIGHT_DECAY = 0.01
LEARNING_RATE = by_profile(full=2e-5, cpu=5e-5, quick=2e-5)

ECE_BINS = 15
DEFER_RATES = (0.10, 0.15, 0.20)
DEFAULT_DEFER_RATE = 0.15
MC_SAMPLES = by_profile(full=20, cpu=10, quick=3)
OOD_SAMPLES = by_profile(full=2000, cpu=400, quick=100)
MAX_EVAL_SAMPLES = by_profile(full=None, cpu=1000, quick=150)

FAILURE_EXAMPLES = 10
MAX_INPUT_CHARS = 5000
CRISIS_LABEL = "Suicidal"


def ensure_dirs():
    for directory in (
        RAW_DIR,
        PROCESSED_DIR,
        PRETRAINED_DIR,
        FINETUNED_DIR,
        SUMMARY_DIR,
        FIGURES_DIR,
        RESULTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
