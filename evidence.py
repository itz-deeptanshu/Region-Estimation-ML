import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from config import DATA_DIR, OUT_DIR
from predict import Predictor, country_name, trim_bars

class Evidence:
    def __init__(self, predictor):
        self.p = predictor
        df = pd.read_csv(f"{OUT_DIR}/splits.csv", keep_default_na=False,
                         na_values=[""], low_memory=False)
        train = df[df["split"] == "train"]
        self.vectors = torch.from_numpy(
            np.load(f"{OUT_DIR}/embeddings.npy")[train.index.to_numpy()])
        self.train = train.reset_index(drop=True)

    @torch.inference_mode()
    def probs(self, pixels):
        v = F.normalize(self.p.clip(pixel_values=pixels).image_embeds, dim=-1)
        logits = self.p.head(v) / self.p.cal["temperature"]
        return v, logits.softmax(1)

    def similar(self, v, k=5):
        sims, ids = (self.vectors @ v[0]).topk(k)
        matches = []
        for s, i in zip(sims.tolist(), ids.tolist()):
            row = self.train.iloc[i]
            matches.append({"path": Path(DATA_DIR, row["path"]),
                            "country": country_name(row["country"]),
                            "score": s, "credit": row["creator_username"]})
        return matches

    def heatmap(self, px, target, grid=7):
        size = px.shape[-1] // grid
        batch = px.repeat(grid * grid, 1, 1, 1)
        for n in range(grid * grid):
            r, c = divmod(n, grid)
            batch[n, :, r * size:(r + 1) * size, c * size:(c + 1) * size] = 0
        base = self.probs(px)[1][0, target]
        hidden = torch.cat([self.probs(b)[1][:, target] for b in batch.split(16)])
        return (base - hidden).reshape(grid, grid).numpy()

    def stable(self, image):
        side = min(image.size)
        tops = set()
        for f in (0, 0.5, 1):
            x = int((image.width - side) * f)
            y = int((image.height - side) * f)
            crop = image.crop((x, y, x + side, y + side))
            px = self.p.processor(images=crop, return_tensors="pt")["pixel_values"]
            tops.add(self.probs(px)[1].argmax().item())
        return len(tops) == 1

    def __call__(self, image):
        image = trim_bars(ImageOps.exif_transpose(image).convert("RGB"))
        px = self.p.processor(images=image, return_tensors="pt")["pixel_values"]
        v, probs = self.probs(px)
        conf, ids = probs[0].topk(3)

        mean = torch.tensor(self.p.processor.image_mean)[:, None, None]
        std = torch.tensor(self.p.processor.image_std)[:, None, None]
        view = (px[0] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        stable = self.stable(image)


        return {"ranked": [(country_name(self.p.names[i]), c)
                            for c, i in zip(conf.tolist(), ids.tolist())],
                "stable": stable,
                "inconclusive": (conf[0].item() < self.p.cal["threshold"] or not stable),
                "view": view,
                "heat": self.heatmap(px, ids[0].item()),
                "similar": self.similar(v)}

if __name__ == "__main__":
    result = Evidence(Predictor())(Image.open(sys.argv[1]))
    fig, ax = plt.subplot_mosaic(
        [["view", "view", "heat", "heat", "text"],
         ["0", "1", "2", "3", "4"]], figsize=(18, 8))
    for a in ax.values():
        a.axis("off")

    ax["view"].imshow(result["view"])
    ax["view"].set_title("What the model saw")

    heat = np.kron(result["heat"], np.ones((32, 32)))
    limit = np.abs(heat).max() or 1
    ax["heat"].imshow(result["view"])
    ax["heat"].imshow(heat, cmap="RdBu_r", alpha=0.5, vmin=-limit, vmax=limit)
    ax["heat"].set_title(f"Heatmap (largest change {limit:.1%})")

    lines = [f"{name}: {c:.1%}" for name, c in result["ranked"]]
    if result["inconclusive"]:
        lines.append("INCONCLUSIVE")

    if not result["stable"]:
        lines.append("Crops disagree")
    ax["text"].text(0, 0.5, "\n".join(lines), fontsize=14, va="center")

    for i, m in enumerate(result["similar"]):
        ax[str(i)].imshow(Image.open(m["path"]))
        ax[str(i)].set_title(f"{m['country']} ({m['score']:.2f})")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/evidence.png", dpi=150)
    plt.show()