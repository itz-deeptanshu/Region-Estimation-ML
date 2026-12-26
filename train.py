import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from config import OUT_DIR, SEED
from metrics import evaluate, haversine
from model import Head

df = pd.read_csv(f"{OUT_DIR}/splits.csv", keep_default_na=False,
                 na_values=[""], low_memory=False)
vectors = torch.from_numpy(np.load(f"{OUT_DIR}/embeddings.npy")).to("cuda")
train = df[df["split"] == "train"]
val = df[df["split"] == "val"]

codes, names = pd.factorize(train["country"])
names = np.asarray(names, dtype=object)
x_train = vectors[torch.as_tensor(train.index.to_numpy(copy=True))]
x_val = vectors[torch.as_tensor(val.index.to_numpy(copy=True))]
y_train = torch.as_tensor(codes, device="cuda")


def distance_targets(scale=300):
    lat = np.radians(train["latitude"].to_numpy())
    lon = np.radians(train["longitude"].to_numpy())
    xyz = np.stack([np.cos(lat) * np.cos(lon),
                    np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)
    x, y, z = np.stack([xyz[codes == c].mean(0) for c in range(len(names))]).T
    clat = np.degrees(np.arctan2(z, np.hypot(x, y)))
    clon = np.degrees(np.arctan2(y, x))
    km = haversine(clat[:, None], clon[:, None], clat[None, :], clon[None, :])
    t = torch.tensor(np.exp(-km / scale), dtype=torch.float32, device="cuda")
    return t / t.sum(1, keepdim=True)

def train_model(hidden, targets=None, epochs=40, patience=5):
    torch.manual_seed(SEED)
    model = Head(len(names), hidden).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    best, best_state, waited = 0, None, 0

    for epoch in range(epochs):
        model.train()
        for b in torch.randperm(len(x_train), device="cuda").split(1024):
            wanted = y_train[b] if targets is None else targets[y_train[b]]
            loss = F.cross_entropy(model(x_train[b]), wanted)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            pred = model(x_val).argmax(1).cpu().numpy()
        acc = (names[pred] == val["country"].to_numpy()).mean()
        print(f"epoch {epoch + 1:2d}  val top1 {acc:.3f}")

        if acc > best:
            best, waited = acc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited == patience:
                break

    model.load_state_dict(best_state)
    return model.eval()

@torch.inference_mode()
def score(model):
    top3 = model(x_val).topk(3).indices
    nearest = []
    for i in range(0, len(x_val), 512):
        sims = x_val[i:i + 512] @ x_train.T
        sims.masked_fill_(y_train[None, :] != top3[i:i + 512, :1], -2.0)
        nearest.append(sims.argmax(1).cpu())
    nearest = torch.cat(nearest).numpy()
    return evaluate(val, names[top3.cpu().numpy()],
                    train["latitude"].to_numpy()[nearest],
                    train["longitude"].to_numpy()[nearest])

results = {"retrieval": {"top1": 0.392, "top3": 0.611, "per_country": 0.283,
                         "median_km": 710, "within_750km": 0.516}}

for tag, hidden, targets in [("linear", 0, None), ("mlp", 512, None),
                             ("mlp_distance", 512, distance_targets())]:
    print(f"\n=== {tag} ===")
    model = train_model(hidden, targets)
    results[tag] = score(model)
    torch.save({"state": model.state_dict(), "names": names.tolist(),
                "hidden": hidden}, f"{OUT_DIR}/{tag}.pt")

print(pd.DataFrame(results).T.round(3))