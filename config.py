import os

ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ

DATA_DIR = "/kaggle/temp/data" if ON_KAGGLE else "data"
OUT_DIR = "/kaggle/working" if ON_KAGGLE else "outputs"
REPO = "osv5m/osv5m"
BATCH_SIZE = 256 if ON_KAGGLE else 64
SEED = 42              # same random choices on every run
MIN_PER_COUNTRY = 200  # drop countries with fewer images
CAP = 4000        # maximum images per country
MODEL = "openai/clip-vit-base-patch16"
NUM_WORKERS = 4 if ON_KAGGLE else 6

if os.environ.get("DEMO"):
    DATA_DIR = OUT_DIR = "deploy"