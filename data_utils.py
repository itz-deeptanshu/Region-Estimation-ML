from pathlib import Path
import pandas as pd
from config import DATA_DIR

COLS = ["id", "latitude", "longitude", "country",
        "region", "sequence", "creator_username"]

def load(split):
    folder = Path(DATA_DIR, "images", split)
    paths = {p.stem: p.relative_to(DATA_DIR).as_posix()
             for p in folder.rglob("*.jpg")}
    df = pd.read_csv(f"{DATA_DIR}/{split}.csv", dtype={"id": str},
                     usecols=lambda c: c in COLS,
                     keep_default_na=False, na_values=[""])
    df["path"] = df["id"].map(paths)
    return df.dropna(subset=["path", "country"])