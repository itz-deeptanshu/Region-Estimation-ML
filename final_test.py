import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from config import OUT_DIR
from metrics import evaluate
from model import Head

df = pd.read_csv(f"{OUT_DIR}/splits.csv", keep_default_na=False,
                 na_values=[""], low_memory=False)
vectors = torch.from_numpy(np.load(f"{OUT_DIR}/embeddings.npy")).to("cuda")
train, test = df[df["split"] == "train"], df[df["split"] == "test"]

ckpt = torch.load(f"{OUT_DIR}/mlp.pt", map_location="cpu")
cal = json.loads(Path(OUT_DIR, "calibration.json").read_text())
names = np.asarray(ckpt["names"], dtype=object)
head = Head(len(names), ckpt["hidden"])
head.load_state_dict(ckpt["state"])
head.to("cuda").eval()

index = {c: i for i, c in enumerate(names)}
y_train = torch.tensor(train["country"].map(index).to_numpy(copy=True), device="cuda")
x_train = vectors[torch.as_tensor(train.index.to_numpy(copy=True))]
x_test = vectors[torch.as_tensor(test.index.to_numpy(copy=True))]

with torch.no_grad():
    conf, top3 = (head(x_test) / cal["temperature"]).softmax(1).topk(3)
    nearest = []
    for i in range(0, len(x_test), 512):
        sims = x_test[i:i + 512] @ x_train.T
        sims.masked_fill_(y_train[None, :] != top3[i:i + 512, :1], -2.0)
        nearest.append(sims.argmax(1).cpu())
nearest = torch.cat(nearest).numpy()

ranked = names[top3.cpu().numpy()]
conf = conf[:, 0].cpu().numpy()
lat = train["latitude"].to_numpy()[nearest]
lon = train["longitude"].to_numpy()[nearest]

def show(title, mask):
    m = evaluate(test[mask], ranked[mask], lat[mask], lon[mask])
    hit = ranked[mask, 0] == test["country"].to_numpy()[mask]
    answered = conf[mask] >= cal["threshold"]
    m["answered"] = answered.mean()
    m["correct_if_answered"] = hit[answered].mean()
    print(f"\n{title} ({mask.sum()} photos)")
    for key, value in m.items():
        print(f"  {key}: {value:.3f}")

known = test["country"].isin(names).to_numpy()
seen = test["creator_username"].isin(train["creator_username"]).to_numpy()
show("All test photos", np.ones(len(test), dtype=bool))
show("Known countries", known)
show("Known, photographer also in training", known & seen)
show("Known, new photographer", known & ~seen)