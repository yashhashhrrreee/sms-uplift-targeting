"""Who should get the text? A small planning tool.   Run:  streamlit run app.py

Runs from app_data/summary.json only (aggregates; no client-level data, no raw data needed).
The share of the list to text is chosen from TRAIN results only; the TEST curve is shown to check that choice.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import app_logic as logic

BLUE, AQUA, INK, MUTED = "#2a78d6", "#1baf7a", "#0b0b0b", "#52514e"
st.set_page_config(page_title="Who should get the text?", layout="wide")


@st.cache_data
def summary():
    return logic.load_summary()


S = summary()
D = S["defaults"]
rubles = lambda x: f"{x:,.0f} rubles"
money = lambda x: f"{x:+,.2f}"

st.title("Who should get the text?")
st.info("Cost per SMS, profit per extra purchase, and the currency (rubles) are **assumptions**, not real X5 figures. "
        "Change them in the sidebar. Results come from a retailer's SMS experiment on about 200,000 recently active customers.")

with st.sidebar:
    st.header("Your assumptions")
    cost = st.number_input("Cost per SMS, rubles (assumption)", min_value=0.1, max_value=50.0, value=float(D["cost"]), step=0.5, format="%.2f")
    profit = st.number_input("Profit per extra purchase, rubles (assumption)", min_value=1.0, max_value=1000.0,
                             value=float(D["profit"]), step=5.0, format="%.2f",
                             help=f"Default: {int(D['margin'] * 100)}% margin on the mean receipt of {D['mean_receipt']:.2f} (assumed rubles).")
    list_size = st.number_input("Clients on your list (assumption)", min_value=1000, max_value=10_000_000, value=int(D["list_size"]), step=10_000)
    budget = st.number_input("Budget for SMS, rubles (assumption)", min_value=0, max_value=100_000_000, value=int(D["budget"]), step=10_000)
    st.caption("The share to text is chosen from training data only. The test results show how that choice performed.")

out = logic.evaluate(S, cost, profit, int(list_size), float(budget))
rows, share = out["rows"], out["share_used"]
model = rows["model"]
pct = int(round(share * 100))

if share == 0:
    st.subheader("Do not text any clients at these inputs")
elif model["net_lo"] > 0:
    st.subheader(f"Text the top {pct}% of your list: {model['clients']:,} clients")
    st.caption("Ranked by the model's predicted uplift, highest first. On the test set the 95% interval for net profit is above zero.")
else:
    st.subheader(f"Best share on training data: top {pct}% ({model['clients']:,} clients), but it is uncertain whether it pays")

c1, c2, c3 = st.columns(3)
c1.metric("Expected net profit, whole list", rubles(model["total"]),
          help="From the test set. The 95% interval is below. It reflects test-sample noise only.")
c1.caption(f"95% interval: {rubles(model['total_lo'])} to {rubles(model['total_hi'])}")
c2.metric("Net profit per client on the list", f"{model['net_per_client']:+.2f} rubles")
c2.caption(f"95% interval: {model['net_lo']:+.2f} to {model['net_hi']:+.2f}")
c3.metric("SMS spend", rubles(model["sms_spend"]), help=f"{model['clients']:,} messages at {cost:g} rubles each")
c3.caption(f"Budget: {rubles(float(budget))}")

level_fn = {"error": st.error, "warning": st.warning, "info": st.info, "success": st.success}
for w in out["warnings"]:
    level_fn[w["level"]](w["text"])

st.subheader("Compared with the simple options")
table = pd.DataFrame([{
    "Option": r["policy"], "Share of list": f"{r['share'] * 100:.0f}%", "Clients texted": f"{r['clients']:,}",
    "Observed lift in texted group (points)": f"{100 * r['lift']:.2f}" if r["share"] > 0 else "",
    "Net per client (95% interval)": f"{r['net_per_client']:+.2f} ({r['net_lo']:+.2f} to {r['net_hi']:+.2f})",
    "Total net profit (95% interval)": f"{r['total']:+,.0f} ({r['total_lo']:+,.0f} to {r['total_hi']:+,.0f})",
} for r in rows.values()])
st.dataframe(table, hide_index=True, width="stretch")
st.caption("Each row has its own interval (test-sample noise only). Differences between rows are not tested here; "
           "see the paired comparison above where it is available. Recent big spenders are ranked by spend in the last 30 days.")

# ---- chart: test curves, with the train-chosen share marked
shares = np.arange(0, 101) / 100
test = {p: {k: np.asarray(v) for k, v in d.items()} for p, d in S["test"].items()}
m_name = S["selected_model"]
fig, ax = plt.subplots(figsize=(8, 3.8))
fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
ax.axhline(0, color=MUTED, lw=1)
for name, policy, colour, label in ((m_name, m_name, BLUE, "model"), ("spenders", logic.SPENDERS, AQUA, "recent big spenders")):
    t = test[policy]
    net = lambda a: shares * (a * out["profit_used"] - cost)
    ax.fill_between(shares, net(t["lo"]), net(t["hi"]), color=colour, alpha=0.14, lw=0)
    ax.plot(shares, net(t["lift"]), color=colour, lw=2, label=label)
ov = test[m_name]
ax.plot(shares, shares * (ov["lift"][100] * out["profit_used"] - cost), color=MUTED, lw=1.2, ls=":", label="random group")
ax.axvline(share, color=BLUE, lw=1, ls="--")
ax.text(min(share + 0.01, 0.75), ax.get_ylim()[1] * 0.9, f"chosen on training data: {pct}%", color=MUTED)
for side in ("top", "right"): ax.spines[side].set_visible(False)
ax.grid(color="#e8e7e3", lw=0.6); ax.set_axisbelow(True)
ax.set_xlabel("share of the list texted (highest predicted uplift first)"); ax.set_ylabel("net rubles per client of the list")
ax.set_title("Test set: net profit by share texted (bands: 95% interval)", loc="left")
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
st.pyplot(fig)
st.caption(f"The share marked was chosen from training data. This curve is test data, shown to check that choice, not to pick one. "
           f"On training data the choice earned about {out['train_net_per_client']:+.2f} rubles per client; on the test set {model['net_per_client']:+.2f}.")

with st.expander("How this was tested: the 12 cost and profit cases checked in the analysis"):
    ref, cells = S["reference"], S["cells"]
    g = []
    for c in cells:
        r, e = ref[c["key"]][m_name], ref[c["key"]]["everyone"]
        flags = ref[c["key"]]["criteria"][m_name]
        g.append({"Cost": c["cost"], "Profit per extra purchase": round(c["profit"], 2), "Share (train)": f"{r['depth'] * 100:.0f}%",
                  "Net per client (95% interval)": f"{r['net']['est']:+.2f} ({r['net']['lo']:+.2f} to {r['net']['hi']:+.2f})",
                  "Text everyone": f"{e['est']:+.2f}", "Minus everyone, paired (95% interval)":
                  f"{r['minus_everyone']['est']:+.2f} ({r['minus_everyone']['lo']:+.2f} to {r['minus_everyone']['hi']:+.2f})",
                  "Pays (interval above 0)": "yes" if flags["S3_makes_money"] else "not shown"})
    st.dataframe(pd.DataFrame(g), hide_index=True, width="stretch")
    st.caption("Paired comparisons are only available for these cases at their own best share.")

with st.expander("Limits"):
    st.markdown(
        "- These are results from one experiment on recently active customers; the test set was scored once.\n"
        "- The average effect and a benchmark in the analysis had already been computed on all customers, including the test ones, "
        "before the models were designed; no model used the test outcomes.\n"
        "- Intervals cover test-sample noise only, not errors in your cost and profit inputs, and not refitting the model.\n"
        "- The app says how many clients to text. Choosing which ones needs the fitted model on your client data, which is not part of this repository.\n"
        "- The propensity-weighting exercise in the analysis recovered the answer only partly (see the README).")
