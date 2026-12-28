import sys
import numpy as np
import pandas as pd
from PIL import Image
from config import OUT_DIR
from evidence import Evidence
from metrics import haversine
from predict import Predictor, country_name
from pathlib import Path

def read_gps(image):
    gps = image.getexif().get_ifd(0x8825)
    if not all(k in gps for k in (1, 2, 3, 4)):
        return None

    def degrees(value, ref):
        d, m, s = (float(x) for x in value)
        out = d + m / 60 + s / 3600
        return -out if ref in ("S", "W") else out

    point = degrees(gps[2], gps[1]), degrees(gps[4], gps[3])
    return point if np.isfinite(point).all() else None

class GpsCheck:
    def __init__(self):
        source = Path(OUT_DIR, "points.csv")
        if not source.exists():
            source = Path(OUT_DIR, "splits.csv")
        df = pd.read_csv(source, keep_default_na=False,
                         na_values=[""], low_memory=False)
        self.train = df[df["split"] == "train"]

    def __call__(self, image, result):
        point = read_gps(image)
        if point is None:
            return "No GPS data in this file"
        km = haversine(*point, self.train["latitude"].to_numpy(),
                       self.train["longitude"].to_numpy())
        if km.min() > 300:
            return "Cannot compare: GPS point is far from any training photo"

        place = country_name(self.train["country"].iloc[km.argmin()])
        ranked = [name for name, _ in result["ranked"]]
        if place == ranked[0] and not result["inconclusive"]:
            return f"Consistent: GPS says {place}"
        if place in ranked:
            return f"Not contradicted: GPS says {place}, which is in the top 3"
        if result["inconclusive"]:
            return f"Cannot compare: GPS says {place}, visual result is inconclusive"
        return f"MISMATCH, review: GPS says {place}, image suggests {ranked[0]}"

if __name__ == "__main__":
    image = Image.open(sys.argv[1])
    result = Evidence(Predictor())(image)
    print(GpsCheck()(image, result))