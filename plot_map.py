from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from config import OUT_DIR

df = pd.read_csv(f"{OUT_DIR}/splits.csv",
                 keep_default_na=False, na_values=[""])

plt.figure(figsize=(14, 7))
for name, color in [("train", "tab:blue"), ("val", "tab:orange")]:
    part = df[df["split"] == name]
    plt.scatter(part["longitude"], part["latitude"],
                s=0.2, c=color, label=name)
plt.xlim(-180, 180)
plt.ylim(-90, 90)
plt.legend(markerscale=10)
plt.title("Where the images were taken")

Path("assets").mkdir(exist_ok=True)
plt.savefig("assets/map.png", dpi=150, bbox_inches="tight")
plt.show()