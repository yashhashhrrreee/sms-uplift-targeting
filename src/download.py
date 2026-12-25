"""Download the X5 RetailHero files into data/raw (about 650 MB compressed).

Source: the release files used by the scikit-uplift library.
"""
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://github.com/maks-sh/scikit-uplift-data/releases/download/x5-v1/"
FILES = ["uplift_train.csv.gz", "clients.csv.gz", "purchases.csv.gz"]
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = OUT / name
        if target.exists():
            print("already have", name)
            continue
        print("downloading", name)
        partial = OUT / (name + ".part")
        urlretrieve(BASE + name, partial)
        partial.rename(target)
