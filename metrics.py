import numpy as np
import pandas as pd

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))

def evaluate(truth, top3, lat, lon):
    countries = truth["country"].to_numpy()
    hit1 = top3[:, 0] == countries
    hit3 = (top3 == countries[:, None]).any(axis=1)
    km = haversine(truth["latitude"].to_numpy(),
                   truth["longitude"].to_numpy(), lat, lon)
    return {
        "top1": hit1.mean(),
        "top3": hit3.mean(),
        "per_country": pd.Series(hit1).groupby(countries).mean().mean(),
        "median_km": np.median(km),
        "within_750km": (km <= 750).mean(),
    }