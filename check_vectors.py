from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from config import DATA_DIR, OUT_DIR

df = pd.read_csv(f"{OUT_DIR}/splits.csv",
                 keep_default_na=False, na_values=[""])
vectors = np.load(f"{OUT_DIR}/embeddings.npy")

train = np.where(df["split"] == "train")[0]
query = df[df["split"] == "val"].sample(1).index[0]

sims = vectors[train] @ vectors[query]
order = np.argsort(sims)[::-1][:5]
matches = train[order]

fig, axes = plt.subplots(1, 6, figsize=(18, 4))
titles = [f"QUERY: {df.country[query]}"] + [
    f"{df.country[i]} ({sims[j]:.2f})" for i, j in zip(matches, order)]

for ax, i, title in zip(axes, [query, *matches], titles):
    ax.imshow(Image.open(Path(DATA_DIR, df.path[i])))
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()