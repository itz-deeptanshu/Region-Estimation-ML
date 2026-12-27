import numpy as np
import pandas as pd
import torch
from config import OUT_DIR
from model import Head

df = pd.read_csv(f"{OUT_DIR}/splits.csv", keep_default_na=False,
                 na_values=[""], low_memory=False)
val = df[df["split"] == "val"]
vectors = np.load(f"{OUT_DIR}/embeddings.npy")

ckpt = torch.load(f"{OUT_DIR}/mlp.pt", map_location="cpu")
model = Head(len(ckpt["names"]), ckpt["hidden"])
model.load_state_dict(ckpt["state"])
model.eval()
with torch.no_grad():
    ids = model(torch.from_numpy(vectors[val.index.to_numpy()])).argmax(1)
pred = np.array(ckpt["names"], dtype=object)[ids.numpy()]

for c in ["IN", "BD", "NP"]:
    mask = val["country"].to_numpy() == c
    n = ((df["split"] == "train") & (df["country"] == c)).sum()
    print(f"\n{c}: {n} training, {mask.sum()} validation photos")
    if mask.any():
        print(pd.Series(pred[mask]).value_counts(normalize=True).head(4).round(3))