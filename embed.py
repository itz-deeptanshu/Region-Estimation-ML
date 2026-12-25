import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
from config import DATA_DIR, OUT_DIR, BATCH_SIZE, MODEL, NUM_WORKERS

class Photos(Dataset):
    def __init__(self, paths, processor):
        self.paths, self.processor = paths, processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(Path(DATA_DIR, self.paths[i])).convert("RGB")
        return self.processor(images=img, return_tensors="pt")["pixel_values"][0]
@torch.inference_mode()
def embed(paths, model, processor):
    loader = DataLoader(Photos(paths, processor), batch_size=BATCH_SIZE,
                        num_workers=NUM_WORKERS, pin_memory=True)
    out = []
    for batch in loader:
        batch = batch.to("cuda", non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            v = model(pixel_values=batch).image_embeds
        v = torch.nn.functional.normalize(v.float(), dim=-1)
        out.append(v.cpu().numpy())
    return np.concatenate(out)

def main():
    df = pd.read_csv(f"{OUT_DIR}/splits.csv",
                     keep_default_na=False, na_values=[""])
    paths = df["path"].tolist()
    processor = CLIPImageProcessor.from_pretrained(MODEL)
    model = CLIPVisionModelWithProjection.from_pretrained(MODEL).to("cuda").eval()

    if "--test" in sys.argv:
        n = 5000
        start = time.time()
        embed(paths[:n], model, processor)
        secs = time.time() - start
        print(f"{n} images: {secs:.0f} s ({n / secs:.0f} per second)")
        print(f"Full run: about {secs * len(paths) / n / 60:.0f} min")
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB")
        return

    parts = Path(OUT_DIR, "parts")
    parts.mkdir(exist_ok=True)
    files = []
    for start in tqdm(range(0, len(paths), 10_000)):
        f = parts / f"{start:07d}.npy"
        if not f.exists():
            np.save(f, embed(paths[start:start + 10_000], model, processor))
        files.append(f)

    vectors = np.concatenate([np.load(f) for f in files])
    assert len(vectors) == len(df)
    np.save(f"{OUT_DIR}/embeddings.npy", vectors)
    print("Saved", vectors.shape)

if __name__ == "__main__":
    main()