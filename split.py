from pathlib import Path
import numpy as np
import pandas as pd
from config import OUT_DIR, SEED, CAP, MIN_PER_COUNTRY
from data_utils import load

df = load("train")
counts = df["country"].value_counts()
df = df[df["country"].isin(counts[counts >= MIN_PER_COUNTRY].index)]

# shuffle, then keep at most CAP per country
df = df.sample(frac=1, random_state=SEED).groupby("country").head(CAP).copy()

# send whole photographers to validation, about 10% of images
df["group"] = df["creator_username"].fillna(df["sequence"])
sizes = df["group"].value_counts().sample(frac=1, random_state=SEED)

val_groups, total = [], 0
for name, n in sizes.items():
    if total + n <= len(df) // 10:
        val_groups.append(name)
        total += n

df["split"] = np.where(df["group"].isin(val_groups), "val", "train")
print("Countries in train:", df.loc[df["split"] == "train", "country"].nunique(), "of", df["country"].nunique())

test = load("test")
test["split"] = "test"

new = pd.concat([df, test])
old_file = Path(OUT_DIR, "splits.csv")
if old_file.exists():
    old = pd.read_csv(old_file, usecols=["path"])
    assert old["path"].tolist() == new["path"].tolist(), "Row order changed!"
new.to_csv(old_file, index=False)

print(df["split"].value_counts())
print("Test images:", len(test))
print("Test from known countries:", test["country"].isin(df["country"]).mean())