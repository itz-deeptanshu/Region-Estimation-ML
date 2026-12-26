import numpy as np
import pandas as pd
import torch
from config import OUT_DIR
from metrics import evaluate

def neighbours(queries, bank, k=200, batch=512):
    sims, idx = [], []
    for start in range(0, len(queries), batch):
        top = (queries[start:start + batch] @ bank.T).topk(k)
        sims.append(top.values.cpu())
        idx.append(top.indices.cpu())
    return torch.cat(sims), torch.cat(idx)

def predict(sims, idx, codes, names, train, k, temp):
    labels = codes[idx[:, :k]]
    weights = torch.softmax(sims[:, :k] / temp, dim=1)
    scores = torch.zeros(len(sims), len(names)).scatter_add_(1, labels, weights)
    top3 = scores.topk(3, dim=1).indices

    first = (labels == top3[:, :1]).float().argmax(dim=1)
    nearest = idx[torch.arange(len(idx)), first].numpy()
    lat = train["latitude"].to_numpy()[nearest]
    lon = train["longitude"].to_numpy()[nearest]
    return names[top3.numpy()], lat, lon

df = pd.read_csv(f"{OUT_DIR}/splits.csv",
                 keep_default_na=False, na_values=[""])
vectors = torch.from_numpy(np.load(f"{OUT_DIR}/embeddings.npy")).to("cuda")
train = df[df["split"] == "train"]
val = df[df["split"] == "val"]

codes, names = pd.factorize(train["country"])
codes, names = torch.from_numpy(codes), np.asarray(names, dtype=object)

sims, idx = neighbours(vectors[val.index.to_numpy()],
                       vectors[train.index.to_numpy()])

results = {}
for k in [1, 10, 50, 200]:
    for temp in [0.01, 0.03, 0.07]:
        m = evaluate(val, *predict(sims, idx, codes, names, train, k, temp))
        results[(k, temp)] = m["top1"]
        print(f"k={k:<4} temp={temp:<5} top1={m['top1']:.3f}")

k, temp = max(results, key=results.get)
top3, lat, lon = predict(sims, idx, codes, names, train, k, temp)

def show(title, mask):
    m = evaluate(val[mask], top3[mask], lat[mask], lon[mask])
    print(f"\n{title} ({mask.sum()} photos)")
    for key, value in m.items():
        print(f"  {key}: {value:.3f}")

show(f"BEST k={k} temp={temp}", np.ones(len(val), dtype=bool))

seen = val["creator_username"].isin(train["creator_username"]).to_numpy()
show("Photographer also in training", seen)
show("Photographer not in training", ~seen)