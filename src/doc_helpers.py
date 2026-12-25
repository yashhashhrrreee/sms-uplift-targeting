"""Small formatting and classification helpers shared by make_docs.py and make_site.py.

Everything here takes values from app_data/summary.json; nothing is typed in.
"""

p2 = lambda x: f"{100 * x:.2f}"                  # a proportion shown as percentage points
n2 = lambda x: f"{x:.2f}"
whole = lambda x: f"{x:,.0f}"
thousand = lambda x: f"{round(x, -3):,.0f}"
rng = lambda t: f"{n2(t['lo'])} to {n2(t['hi'])}"
signed = lambda x: f"{x:+.2f}"


def classify(entry, model):
    """What the saved Step 5 verdicts say for one cost/profit cell, as a short code and the share.

    none          the chosen share is 0: do not text
    top_beats     the top share pays and beats texting everyone (paired test)
    everyone      the chosen share is 100% and it pays
    top_pays_tie  the top share pays but is not shown better than texting everyone
    stop_loses_less  not shown to pay, though it loses less than texting everyone
    stop          not shown to pay
    """
    r, flags = entry[model], entry["criteria"][model]
    share = int(round(100 * r["depth"]))
    worth, beats = flags["worth_using"], flags["beats_everyone"]
    if r["depth"] == 0:
        return "none", share
    if worth and beats and r["depth"] < 1:
        return "top_beats", share
    if worth and r["depth"] == 1:
        return "everyone", share
    if worth:
        return "top_pays_tie", share
    if beats:
        return "stop_loses_less", share
    return "stop", share


def main_cell(S):
    """The reference entry for the main assumed case (cost 3, profit from 20% of the mean receipt)."""
    cost, profit = S["step3"]["main_cost"], S["step3"]["main_profit"]
    key = [c["key"] for c in S["cells"] if c["cost"] == cost and abs(c["profit"] - profit) < 1e-9][0]
    return S["reference"][key]
