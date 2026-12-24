import zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download
from config import DATA_DIR, REPO

files = ["train.csv", "test.csv", "images/train/00.zip",
         "images/train/01.zip", "images/test/00.zip"]

for name in files:
    path = Path(hf_hub_download(REPO, name, repo_type="dataset", local_dir=DATA_DIR))
    if path.suffix == ".zip":
        print("Extracting", name)
        with zipfile.ZipFile(path) as z:
            z.extractall(path.parent)