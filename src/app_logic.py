"""The calculations behind app.py, kept free of Streamlit so they can be tested.

Everything runs from app_data/summary.json (aggregates only, no client-level data).
- The share of the list to text is chosen from TRAIN (out-of-fold) lift curves only.
- TEST lift curves are used only to show how that choice performed.
"""
import json
from pathlib import Path

import numpy as np

SUMMARY_PATH = Path(__file__).resolve().parents[1] / "app_data" / "summary.json"
SPENDERS = "recent_big_spenders"
LABELS = {"logistic": "Model (logistic regression)", "gradient_boosting": "Model (gradient boosting)",
          SPENDERS: "Recent big spenders"}
PROFIT_TOLERANCE = 0.005        # inputs this close to a Step 5 profit value are treated as that case
POPULATION_NOTE = ("Totals for a list of {n:,} clients assume your list resembles the tested population: recently "
                   "active customers (people who bought in roughly the last three weeks of the data). A list with "
                   "many lapsed customers would behave differently, and these totals do not cover that.")


def load_summary(path=SUMMARY_PATH):
    return json.loads(Path(path).read_text())


def idx(share):
    """Position of a share (0 to 1) on the 1% grid."""
    return int(round(share * 100))


def net_per_client(lift, share, profit, cost):
    """Net profit per client of the whole list when the top `share` is texted and their lift is `lift`."""
    return share * (lift * profit - cost)


def choose_share(train_lift, cost, profit):
    """Share to text, from train lift only. Same rule as Step 5: best net profit on a 5% grid,
    0 if nothing makes money, the smaller share on ties."""
    lift = np.asarray(train_lift)[::5]
    shares = np.arange(0, 101, 5) / 100
    net = net_per_client(lift, shares, profit, cost)
    best = int(np.argmax(net))
    return float(shares[best]) if net[best] > 0 else 0.0


def budget_cap_share(budget, cost, list_size):
    """Largest share of the list the budget can pay for, on the 1% grid."""
    if cost <= 0 or list_size <= 0:
        return 1.0
    return min(1.0, np.floor(budget / (cost * list_size) * 100 + 1e-9) / 100)


def match_cell(summary, cost, profit):
    """The Step 5 cell these inputs correspond to, or None."""
    for cell in summary["cells"]:
        if abs(cell["cost"] - cost) < 1e-9 and abs(cell["profit"] - profit) <= PROFIT_TOLERANCE:
            return cell
    return None


def _row(name, share, lift, lo, hi, profit, cost, list_size):
    nets = [net_per_client(v, share, profit, cost) for v in (lift, lo, hi)]
    n_clients = int(round(share * list_size))
    return {"policy": name, "share": share, "clients": n_clients, "sms_spend": n_clients * cost,
            "lift": lift, "lift_lo": lo, "lift_hi": hi,
            "net_per_client": nets[0], "net_lo": nets[1], "net_hi": nets[2],
            "total": nets[0] * list_size, "total_lo": nets[1] * list_size, "total_hi": nets[2] * list_size}


def evaluate(summary, cost, profit, list_size, budget):
    model = summary["selected_model"]
    cell = match_cell(summary, cost, profit)
    profit_used = cell["profit"] if cell else profit          # snap to the exact Step 5 value when it matches
    train = {p: np.asarray(v) for p, v in summary["train_lift"].items()}
    test = {p: {k: np.asarray(v) for k, v in d.items()} for p, d in summary["test"].items()}
    cap = budget_cap_share(budget, cost, list_size)

    train_share = {p: choose_share(train[p], cost, profit_used) for p in (model, SPENDERS)}
    used = {p: min(train_share[p], cap) for p in train_share}
    budget_binds = train_share[model] > cap

    def test_row(name, policy, share):
        i = idx(share)
        t = test[policy]
        return _row(name, share, 0.0 if share == 0 else t["lift"][i], 0.0 if share == 0 else t["lo"][i],
                    0.0 if share == 0 else t["hi"][i], profit_used, cost, list_size)

    overall = test[model]["lift"][100], test[model]["lo"][100], test[model]["hi"][100]
    share = used[model]
    rows = {
        "model": test_row(LABELS[model], model, share),
        "everyone": _row("Text everyone", 1.0, *overall, profit_used, cost, list_size),
        "no_one": _row("Text no one", 0.0, 0.0, 0.0, 0.0, profit_used, cost, list_size),
        "random": _row("Random group, same share as the model", share, *overall, profit_used, cost, list_size),
        "spenders_own": test_row("Recent big spenders, own best share", SPENDERS, used[SPENDERS]),
        "spenders_same": test_row("Recent big spenders, same share as the model", SPENDERS, share),
    }
    train_net = net_per_client(train[model][idx(share)] if share > 0 else 0.0, share, profit_used, cost)

    ref = None       # Step 5's paired results for this cell, only if the share used is that cell's train-chosen share
    if cell and abs(share - summary["reference"][cell["key"]][model]["depth"]) < 1e-9:
        ref = summary["reference"][cell["key"]][model]
    return {"cost": cost, "profit_used": profit_used, "cell": cell, "paired": ref, "model": model,
            "train_share": train_share, "share_used": share, "budget_cap": cap, "budget_binds": budget_binds,
            "rows": rows, "train_net_per_client": train_net, "list_size": list_size,
            "warnings": warnings_for(summary, cost, profit_used, list_size, budget, ref, share, train_share[model],
                                     budget_binds, rows["model"])}


def warnings_for(summary, cost, profit, list_size, budget, ref, share, train_share_model, budget_binds, model_row):
    out = []
    add = lambda level, code, text: out.append({"level": level, "code": code, "text": text})
    if train_share_model == 0:
        add("error", "nothing_profitable",
            "On the training data no share of the list made money at these inputs, so the advice is: do not text.")
    elif share == 0:
        add("warning", "budget_too_small", "Your budget cannot pay for any messages, so nothing would be texted.")
    elif model_row["net_lo"] <= 0:
        add("warning", "uncertain",
            "It is uncertain whether this pays: on the test set the 95% interval for net profit includes zero.")
    if share > 0:
        if share >= 1.0:
            add("info", "share_is_everyone", "At these inputs the best share is 100% of the list, which is the same as texting everyone.")
        elif ref is not None:
            diff = ref["minus_everyone"]
            if diff["lo"] > 0:
                add("success", "beats_everyone_paired",
                    f"Step 5's paired test shows this beats texting everyone: {diff['est']:+.2f} rubles per client "
                    f"(95% interval {diff['lo']:+.2f} to {diff['hi']:+.2f}).")
            else:
                add("warning", "not_shown_to_beat_everyone",
                    f"Step 5's paired test does not show this beating texting everyone: {diff['est']:+.2f} rubles per client "
                    f"(95% interval {diff['lo']:+.2f} to {diff['hi']:+.2f}).")
        else:
            add("info", "paired_unavailable",
                "The paired comparison with texting everyone is not available for these inputs (it was only run for the "
                "tested cost and profit combinations at their own best share). The separate intervals in the table are "
                "not a substitute, so no conclusion is drawn about whether this beats texting everyone.")
    if budget_binds:
        add("info", "budget_binds",
            f"Your budget pays for at most {int(round(budget_cap_share(budget, cost, list_size) * 100))}% of the list, "
            f"below the best share on training data ({int(round(train_share_model * 100))}%), so the budget limits the plan.")
    lo_c, hi_c = min(summary["grid"]["costs"]), max(summary["grid"]["costs"])
    lo_p, hi_p = min(summary["grid"]["profits"]), max(summary["grid"]["profits"])
    if not (lo_c <= cost <= hi_c) or not (lo_p <= profit <= hi_p):
        add("warning", "outside_range",
            f"These inputs are outside the range that was tested (cost {lo_c:g} to {hi_c:g}, profit per extra purchase "
            f"{lo_p:g} to {hi_p:g} rubles). Treat the result with extra caution.")
    add("info", "assumptions_note", "Cost per SMS, profit per extra purchase and the currency (rubles) are assumptions, not "
        "X5 figures. The intervals show test-sample noise only; they do not cover errors in your inputs or refitting the model.")
    add("info", "calibration_note", "The model ranks clients well but its predicted uplift sizes are too spread out (calibration "
        "slope about 0.68), so use it to decide who goes first, not to quote an uplift for one customer.")
    add("info", "population_note", POPULATION_NOTE.format(n=list_size))
    return out
