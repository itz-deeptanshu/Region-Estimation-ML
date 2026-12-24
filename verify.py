from pathlib import Path
import pandas as pd
from PIL import Image
from config import DATA_DIR

print(pd.read_csv(f"{DATA_DIR}/train.csv", nrows=3).T)

df = pd.read_csv(f"{DATA_DIR}/train.csv", dtype={"id": str},
                 usecols=["id", "latitude", "longitude", "country"])

paths = {p.stem: p for p in Path(DATA_DIR, "images", "train").rglob("*.jpg")}
have = df[df["id"].isin(paths)]
print("Images with metadata:", len(have))
print(have["country"].value_counts().head(10))

row = have.iloc[0]
print(row)
Image.open(paths[row["id"]]).show()