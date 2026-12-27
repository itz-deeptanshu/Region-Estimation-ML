import io
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
from config import DATA_DIR, OUT_DIR, BATCH_SIZE, MODEL, NUM_WORKERS, SEED
from model import Head
from predict import trim_bars

def clean(img):
    return img

def jpeg(img, quality=20):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(buf).convert("RGB")

def blur(img):
    return img.filter(ImageFilter.GaussianBlur(4))

def low_res(img):
    return img.resize((img.width // 4, img.height // 4))

def crop(img):
    w, h = img.size
    return img.crop((w // 4, h // 4, w * 3 // 4, h * 3 // 4))

def screenshot(img):  # black bars plus recompression
    return jpeg(ImageOps.expand(img, border=(0, img.height // 8), fill="black"), 70)

def screenshot_trimmed(img):
    return trim_bars(screenshot(img))

DAMAGE = {f.__name__: f for f in [clean, jpeg, blur, low_res, crop, screenshot, screenshot_trimmed]}

class Damaged(Dataset):
    def __init__(self, paths, processor, kind):
        self.paths, self.processor, self.kind = paths, processor, kind

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(Path(DATA_DIR, self.paths[i])).convert("RGB")
        img = DAMAGE[self.kind](img)
        return self.processor(images=img, return_tensors="pt")["pixel_values"][0]

@torch.inference_mode()
def main():
    df = pd.read_csv(f"{OUT_DIR}/splits.csv", keep_default_na=False,
                     na_values=[""], low_memory=False)
    sample = df[df["split"] == "val"].sample(2000, random_state=SEED)
    paths, truth = sample["path"].tolist(), sample["country"].to_numpy()

    ckpt = torch.load(f"{OUT_DIR}/mlp.pt", map_location="cpu")
    cal = json.loads(Path(OUT_DIR, "calibration.json").read_text())
    names = np.asarray(ckpt["names"], dtype=object)
    head = Head(len(names), ckpt["hidden"])
    head.load_state_dict(ckpt["state"])
    head.to("cuda").eval()
    processor = CLIPImageProcessor.from_pretrained(MODEL)
    clip = CLIPVisionModelWithProjection.from_pretrained(MODEL).to("cuda").eval()

    rows = {}
    for kind in DAMAGE:
        loader = DataLoader(Damaged(paths, processor, kind),
                            batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
        probs = []
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                v = clip(pixel_values=batch.to("cuda")).image_embeds
            v = F.normalize(v.float(), dim=-1)
            probs.append((head(v) / cal["temperature"]).softmax(1).cpu())
        conf, pred = torch.cat(probs).max(1)
        conf, correct = conf.numpy(), names[pred.numpy()] == truth
        answered = conf >= cal["threshold"]
        rows[kind] = {"top1": correct.mean(), "confidence": conf.mean(),
                      "answered": answered.mean(),
                      "correct_if_answered": correct[answered].mean()}
        print(kind, "done")

    table = pd.DataFrame(rows).T
    print(table.round(3))
    Path("assets").mkdir(exist_ok=True)
    table.plot.bar(figsize=(10, 5), rot=0, title="Effect of image damage")
    plt.tight_layout()
    plt.savefig("assets/robustness.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()