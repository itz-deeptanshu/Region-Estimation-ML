import sys
from PIL import Image, ImageOps
from predict import Predictor

predictor = Predictor()
img = ImageOps.exif_transpose(Image.open(sys.argv[1])).convert("RGB")
img = img.crop((0, 0, img.width, int(img.height * 0.9)))  # remove banner

side = min(img.size)
for label, f in [("left", 0), ("middle", 0.5), ("right", 1)]:
    x = int((img.width - side) * f)
    y = int((img.height - side) * f)
    result = predictor(img.crop((x, y, x + side, y + side)))
    print(label, [(n, f"{c:.1%}") for n, c in result["ranked"]])