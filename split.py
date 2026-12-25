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

# send 10% of sequences to validation
rng = np.random.default_rng(SEED)
seqs = df["sequence"].unique().tolist()
val_seqs = rng.choice(seqs, size=len(seqs) // 10, replace=False)
df["split"] = np.where(df["sequence"].isin(val_seqs), "val", "train")

train_s = set(df.loc[df["split"] == "train", "sequence"])
val_s = set(df.loc[df["split"] == "val", "sequence"])
assert not train_s & val_s, "Sequence leakage!"

test = load("test")
test["split"] = "test"

Path(OUT_DIR).mkdir(exist_ok=True)
pd.concat([df, test]).to_csv(f"{OUT_DIR}/splits.csv", index=False)

print(df["split"].value_counts())
print("Test images:", len(test))
print("Test from known countries:", test["country"].isin(df["country"]).mean())