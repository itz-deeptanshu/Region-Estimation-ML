import json
import sys
from pathlib import Path
import pycountry
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
from config import OUT_DIR, MODEL
from model import Head

def country_name(code):
    c = pycountry.countries.get(alpha_2=code)
    return getattr(c, "common_name", c.name) if c else code

def trim_bars(img):
    mask = img.convert("L").point(lambda p: 255 if p > 15 else 0)
    box = mask.getbbox()
    return img.crop(box) if box else img

class Predictor:
    def __init__(self):
        ckpt = torch.load(f"{OUT_DIR}/mlp.pt", map_location="cpu")
        self.names = ckpt["names"]
        self.head = Head(len(self.names), ckpt["hidden"])
        self.head.load_state_dict(ckpt["state"])
        self.head.eval()
        self.cal = json.loads(Path(OUT_DIR, "calibration.json").read_text())
        self.processor = CLIPImageProcessor.from_pretrained(MODEL)
        self.clip = CLIPVisionModelWithProjection.from_pretrained(MODEL).eval()

    @torch.inference_mode()
    def __call__(self, image):
        image = trim_bars(ImageOps.exif_transpose(image).convert("RGB"))
        px = self.processor(images=image, return_tensors="pt")["pixel_values"]
        v = F.normalize(self.clip(pixel_values=px).image_embeds, dim=-1)
        p = (self.head(v) / self.cal["temperature"]).softmax(1)[0]
        conf, ids = p.topk(3)
        return {"ranked": [(country_name(self.names[i]), c)
                           for c, i in zip(conf.tolist(), ids.tolist())],
                "inconclusive": conf[0].item() < self.cal["threshold"]}

if __name__ == "__main__":
    result = Predictor()(Image.open(sys.argv[1]))
    for name, c in result["ranked"]:
        print(f"{name}: {c:.1%}")
    if result["inconclusive"]:
        print("INCONCLUSIVE: confidence is below the threshold")