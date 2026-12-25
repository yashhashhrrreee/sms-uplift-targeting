"""Write a small MADE-UP dataset with the X5 column names, for testing code only.

Never report numbers produced from this sample.
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "sample"


def make(out=OUT, n=3000, seed=7):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    ids = [f"c{i:06d}" for i in range(n)]

    clients = pd.DataFrame({
        "client_id": ids,
        "first_issue_date": "2017-06-01 10:00:00",
        "first_redeem_date": "2018-01-01 10:00:00",
        "age": rng.integers(-5, 120, n),
        "gender": rng.choice(["F", "M", "U"], n),
    })

    rows, visits = [], rng.poisson(6, n) + 1
    start = pd.Timestamp("2018-11-21")
    for cid, k in zip(ids, visits):
        for t in range(k):
            when = start + pd.Timedelta(minutes=int(rng.integers(0, 118 * 24 * 60)))
            total = round(float(rng.gamma(2, 200)), 2)
            for p in range(int(rng.integers(1, 4))):  # several product lines per receipt
                rows.append((cid, f"{cid}-{t}", when, 1.0, 0.0, 0.0, 0.0, total,
                             "s1", f"p{rng.integers(50)}", 1, total / 2, None))
    purchases = pd.DataFrame(rows, columns=[
        "client_id", "transaction_id", "transaction_datetime",
        "regular_points_received", "express_points_received",
        "regular_points_spent", "express_points_spent", "purchase_sum",
        "store_id", "product_id", "product_quantity",
        "trn_sum_from_iss", "trn_sum_from_red"])

    treat = rng.integers(0, 2, n)
    prob = np.clip(0.45 + 0.02 * np.minimum(visits, 10) + 0.04 * treat, 0, 1)
    train = pd.DataFrame({"client_id": ids, "treatment_flg": treat,
                          "target": rng.binomial(1, prob)})

    for name, frame in [("clients", clients), ("purchases", purchases),
                        ("uplift_train", train)]:
        frame.to_csv(out / f"{name}.csv.gz", index=False)


if __name__ == "__main__":
    make()
    print("sample written to", OUT)
