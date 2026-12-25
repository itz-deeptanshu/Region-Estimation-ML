from config import MIN_PER_COUNTRY
from data_utils import load

counts = load("train")["country"].value_counts()
usable = counts[counts >= MIN_PER_COUNTRY]
print("Images:", counts.sum(), "Countries:", len(counts))
print("Countries with enough images:", len(usable))

for cap in [1000, 2000, 3000, 5000, 8000]:
    print("cap", cap, "->", usable.clip(upper=cap).sum(), "images")