import zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download
from config import DATA_DIR, REPO

files = (["train.csv", "test.csv", "images/test/00.zip"]
         + [f"images/train/{i:02d}.zip" for i in range(6)])

for name in files:
    if name.endswith(".zip") and Path(DATA_DIR, name).with_suffix("").exists():
        print("Already have", name)
        continue
    path = Path(hf_hub_download(REPO, name, repo_type="dataset", local_dir=DATA_DIR))
    if path.suffix == ".zip":
        print("Extracting", name)
        with zipfile.ZipFile(path) as z:
            z.extractall(path.parent)
        path.unlink()