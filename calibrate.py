import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from config import OUT_DIR, SEED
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
    logits = model(torch.from_numpy(vectors[val.index.to_numpy()]))
index = {c: i for i, c in enumerate(ckpt["names"])}
y = torch.tensor(val["country"].map(index).to_numpy(copy=True))

group = val["creator_username"].fillna(val["sequence"]).astype(str)
sizes = group.value_counts().sample(frac=1, random_state=SEED)
chosen, total = [], 0
for name, n in sizes.items():
    if total + n <= len(val) // 2:
        chosen.append(name)
        total += n
fit = torch.from_numpy(group.isin(chosen).to_numpy(copy=True))
check = ~fit
print("fit:", fit.sum().item(), "check:", check.sum().item())

temps = np.arange(0.5, 5.01, 0.01)
losses = [F.cross_entropy(logits[fit] / t, y[fit]).item() for t in temps]
T = float(temps[np.argmin(losses)])

def confidence(mask, t):
    conf, pred = F.softmax(logits[mask] / t, dim=1).max(1)
    return conf.numpy(), (pred == y[mask]).numpy()

plt.plot([0, 1], [0, 1], "k--", label="perfect")
for label, t in [("before", 1.0), ("after", T)]:
    conf, correct = confidence(check, t)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece, xs, ys = 0, [], []
    for b in np.unique(bins):
        m = bins == b
        ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
        xs.append(conf[m].mean())
        ys.append(correct[m].mean())
    plt.plot(xs, ys, "o-", label=f"{label} (ECE {ece:.3f})")
    print(f"{label}: ECE {ece:.3f}")
plt.xlabel("Confidence")
plt.ylabel("Accuracy")
plt.legend()
Path("assets").mkdir(exist_ok=True)
plt.savefig("assets/reliability.png", dpi=150)
plt.show()

conf, correct = confidence(fit, T)
threshold = next((float(t) for t in np.arange(0.05, 0.96, 0.01)
                  if (conf >= t).any() and correct[conf >= t].mean() >= 0.75), 0.95)

conf, correct = confidence(check, T)
print(f"\nT = {T:.2f}, threshold = {threshold:.2f}")
for t in [0, 0.2, 0.4, 0.6, 0.8, threshold]:
    m = conf >= t
    if m.any():
        print(f"threshold {t:.2f}: answers {m.mean():.1%}, correct {correct[m].mean():.1%}")

Path(OUT_DIR, "calibration.json").write_text(
    json.dumps({"temperature": T, "threshold": threshold}))