import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from config import DATA_DIR, OUT_DIR, SEED

df = pd.read_csv(f"{OUT_DIR}/splits.csv", keep_default_na=False,
                 na_values=[""], low_memory=False)
vectors = np.load(f"{OUT_DIR}/embeddings.npy")
train = df[df["split"] == "train"]
picked = train.sample(frac=1, random_state=SEED).groupby("country").head(20).copy()

out = Path("deploy")
(out / "thumbs").mkdir(parents=True, exist_ok=True)
np.save(out / "embeddings.npy", vectors[picked.index.to_numpy()])

paths = []
for i, path in enumerate(picked["path"]):
    img = Image.open(Path(DATA_DIR, path)).convert("RGB")
    img.thumbnail((384, 384))
    img.save(out / "thumbs" / f"{i}.jpg", quality=80)
    paths.append(f"thumbs/{i}.jpg")
picked["path"] = paths

picked.to_csv(out / "splits.csv", index=False)
train[["latitude", "longitude", "country", "split"]].to_csv(out / "points.csv", index=False)
for name in ["mlp.pt", "calibration.json"]:
    shutil.copy(Path(OUT_DIR, name), out / name)