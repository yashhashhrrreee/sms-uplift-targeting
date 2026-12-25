"""Write README.md and reports/recommendation.md from app_data/summary.json, so their numbers come from saved results.

    python src/make_docs.py            # rewrites the two files in the repository
    python src/make_docs.py SOME_DIR   # writes them under SOME_DIR instead (used by the tests)

To change the wording, edit this file, not the generated documents: a test checks that the committed
documents equal what this script produces from the summary.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
S = json.loads((ROOT / 'app_data' / 'summary.json').read_text())
M = S['selected_model']
s3, s4, s5 = S['step3'], S['step4'], S['step5']
cal = s5['calibration']
D = S['defaults']

pct = lambda x: f"{100 * x:.0f}"
p2 = lambda x: f"{100 * x:.2f}"                  # a proportion shown as percentage points
n2 = lambda x: f"{x:.2f}"
thousand = lambda x: f"{round(x, -3):,.0f}"
rng = lambda t: f"{n2(t['lo'])} to {n2(t['hi'])}"

# ----------------------------------------------------------------------------- per-cell advice
def advice(entry):
    r, flags, everyone = entry[M], entry['criteria'][M], entry['everyone']
    share = int(round(100 * r['depth']))
    worth, beats = flags['worth_using'], flags['beats_everyone']
    if r['depth'] == 0:
        return "Do not text."
    if worth and beats and r['depth'] < 1:
        return f"**Text the top {share}%.** Pays and beats texting everyone."
    if worth and r['depth'] == 1:
        return "**Text everyone.** Pays."
    if worth:
        other = "which also pays" if everyone['lo'] > 0 else "which is not shown to pay"
        return f"**Text the top {share}%.** Pays. Not shown better than texting everyone, {other}."
    if beats:
        return f"**Do not roll out.** The top {share}% is not shown to pay (it loses less than texting everyone). Pilot first."
    return f"**Do not roll out.** The top {share}% is not shown to pay. Pilot first."

rows = []
for cell in S['cells']:
    e = S['reference'][cell['key']]
    r = e[M]
    rows.append(f"| {cell['cost']:g} | {cell['profit']:.2f} | {advice(e)} | "
                f"{n2(r['net']['est'])} ({rng(r['net'])}) | {n2(e['everyone']['est'])} ({rng(e['everyone'])}) |")
table = "\n".join(rows)

main = S['reference'][[c['key'] for c in S['cells'] if c['cost'] == D['cost'] and abs(c['profit'] - s3['main_profit']) < 1e-9][0]]
mm, ev = main[M]['net'], main['everyone']
L = s5['lift_in_top']
top25, top10, all_ = L[M]['25'], L[M]['10'], L[M]['100']
sp25 = L['recent_big_spenders']['25']

n_beat = sum(1 for c in S['cells'] if S['reference'][c['key']]['criteria'][M]['worth_using'] and S['reference'][c['key']]['criteria'][M]['beats_everyone']
             and S['reference'][c['key']][M]['depth'] < 1)
q_key = [c['key'] for c in S['cells'] if c['cost'] == 3 and c['profit'] == 80][0]
rec = f"""# Who should get the SMS? Recommendation

**Bottom line.** The message works: {p2(s3['rate_treated'])}% of customers who got it bought, against {p2(s3['rate_control'])}% who did not. But a message that costs money is not worth sending to everyone. In {n_beat} of the {len(S['cells'])} cost and profit cases below, picking customers with the model was shown to beat texting everyone; in the others the answer is "about the same" or "not shown to pay". Picking the biggest recent spenders is the wrong way to choose.

## What to do
Find the row for your cost per message and your profit from one extra purchase. **Both are assumptions, not X5 figures, and the money is in assumed rubles.** "Net profit per client" is profit after paying for messages, spread over every client on the list. Each row was checked on customers the model never saw. A gain of only a few tenths of a ruble per client is small next to the uncertainty in the assumed costs.

| Cost per message | Profit per extra purchase | What to do | Net profit per client, that share (plausible range) | Texting everyone |
|---|---|---|---|---|
{table}

"The top {int(round(100 * S['reference'][q_key][M]['depth']))}%" means the customers the model ranks most likely to be persuaded, highest first. Between the rows nothing has been tested: use the planning app (`streamlit run app.py`), which warns outside this range, and run a pilot.

## What it is worth
In the case we assumed (3 rubles per message, about {n2(s3['main_profit'])} rubles profit per extra purchase), texting the top {int(round(100 * main[M]['depth']))}% of 100,000 customers would earn about {thousand(100000 * mm['est'])} rubles after message costs (plausible range {thousand(100000 * mm['lo'])} to {thousand(100000 * mm['hi'])}). Texting everyone would lose about {thousand(-100000 * ev['est'])} rubles (from a loss of {thousand(-100000 * ev['lo'])} to a gain of {thousand(100000 * ev['hi'])}). These totals assume your list resembles the customers tested: people who bought in roughly the last three weeks. A list with many lapsed customers would behave differently.

## How sure are we
- **Very sure the message works:** purchases rose {p2(s3['lift'])} points (plausible range {p2(s3['ci_low'])} to {p2(s3['ci_high'])}) among {s3['n_total']:,} customers assigned at random.
- **Fairly sure the model finds people who respond more.** Because of the message, the model's top 10% bought {p2(top10['est'])} points more often, its top 25% {p2(top25['est'])}, everyone {p2(all_['est'])}. The top 25% of recent big spenders: only {p2(sp25['est'])}. They tend to buy anyway.
- **Not sure how much money it makes.** That depends on the real cost and profit. The ranges cover chance variation in one test (on {s5['n_test']:,} customers), not errors in the assumed costs.
- **The model's sizes are too confident.** It orders customers well, but its predicted gains are more spread out than reality, so use it to decide who goes first, not to promise a number.

## What we assumed
Cost and profit as above ({int(round(100 * D['margin']))}% of a typical receipt of {n2(D['mean_receipt'])}; an extra purchase is worth one typical receipt). Your list resembles the customers tested. Everything they bought in the data came before the message. One experiment, one split into training and test customers.

## What to test next
1. **A real pilot:** model-picked customers for part of a list, everyone on another part, no one on a third; measure profit over a longer period with the real costs.
2. **Replace the assumed cost and profit** with X5's real figures and read the answer from the table or the app.
3. **Check lapsed customers separately;** they were not in this data.
"""
(OUT / 'reports').mkdir(parents=True, exist_ok=True)
(OUT / 'reports' / 'recommendation.md').write_text(rec, encoding='utf-8', newline='\n')

# ----------------------------------------------------------------------------- README
step4_rules_failed = 4 - s4['rules_passed_of_recovery']
readme = f"""# Who should get the text?

Did a retailer's SMS campaign increase purchases, and which customers are worth messaging? Data: the X5 RetailHero uplift experiment, {s3['n_total']:,} customers randomly assigned to receive an SMS or not.

## Main result
- **The SMS worked.** {p2(s3['rate_treated'])}% of customers who got it bought, against {p2(s3['rate_control'])}% of those who did not: a lift of {p2(s3['lift'])} percentage points (95% interval {p2(s3['ci_low'])} to {p2(s3['ci_high'])}). This applies to recently active customers.
- **Texting everyone is not clearly worth it.** With an *assumed* cost of {s3['main_cost']:g} rubles per SMS and *assumed* profit of about {n2(s3['main_profit'])} rubles per extra purchase ({int(round(100 * s3['margin']))}% margin on the mean receipt of {n2(s3['mean_receipt'])}; rubles assumed, not X5 figures), break-even is a lift of {p2(s3['break_even_lift'])} points, just above the measured {p2(s3['lift'])}.
- **Texting the right customers is, in that assumed case.** On a held-out test set of {s5['n_test']:,} customers, texting the top {int(round(100 * main[M]['depth']))}% ranked by a logistic-regression uplift model earned about {n2(mm['est'])} rubles per client of the list (95% interval {n2(mm['lo'])} to {n2(mm['hi'])}), against {n2(ev['est'])} for texting everyone. Ranking by recent spend does worse than random.
- **The answer depends on the assumed costs.** At 1 ruble per SMS, targeting is not shown to beat texting everyone; at 5 rubles it was shown to pay only in the highest-profit case tested (120 rubles per extra purchase). The one-page [recommendation](reports/recommendation.md) gives the advice for each tested cost and profit combination.

![Net profit by share of customers texted, test set, main assumed case](reports/figures/step5_profit_main.png)

## Try the app
    pip install -r requirements.txt
    streamlit run app.py

It runs from `app_data/summary.json` (aggregate results only), so it needs no raw data. Enter your own cost and profit per extra purchase, list size and budget. It chooses how many customers to text from training results only and shows how that choice did on the test set, with warnings when the answer is uncertain or nothing pays. It says how many to text, not which client IDs (that needs the fitted model and client data, which are not in this repository).

## Limits
- **Assumptions.** Cost, margin and the currency are assumptions, and an extra purchase is valued at one average receipt. Intervals cover test-sample noise only, not errors in these inputs or refitting the model.
- **Propensity weighting only partly worked** (Step 4, `notebooks/04_propensity_weighting.ipynb`). On deliberately biased data the weighted estimate was off from the matching benchmark ({n2(100 * s4['benchmark_kept'])} points) by {n2(100 * s4['primary_mean_abs_error'])} points on average and {n2(100 * s4['primary_worst_seed_abs_error'])} at worst, against {n2(100 * s4['naive_mean_abs_error'])} for the naive estimate, but it met {s4['rules_passed_of_recovery']} of the {4} accuracy rules I set in advance and failed the balance check in one seed, mainly because of a few very large weights.
- **Predicted uplift sizes are over-spread.** The model ranks customers well (observed lift {p2(s5['calibration']['top_minus_bottom'])} points higher in the top fifth than the bottom fifth), but its calibration slope is {n2(cal['slope'])} (95% interval {n2(cal['slope_lo'])} to {n2(cal['slope_hi'])}, where 1 would be right), so use it to rank, not to quote an uplift.
- **The test set was not entirely fresh.** The average effect and the Step 4 benchmark were computed on all customers, including those later used as test customers, before the models were designed. No model used test outcomes, and the test set was scored once.
- **Scope.** Only recently active customers are in the data (every client bought in roughly the last three weeks of the history). Results, and the app's totals for a list, assume a similar list. The data give no campaign date; the analysis assumes all purchases came before the SMS, which cannot be checked here.
- **One split, one experiment.** Package versions are not pinned.

## What is in the repository
| Step | Where |
|---|---|
| 1 Features in SQL (DuckDB) | `sql/features.sql`, `src/build_features.py` |
| 2 Data quality and balance | `notebooks/02_quality_balance.ipynb`, `src/balance.py` |
| 3 A/B test | `notebooks/01_ab_test.ipynb`, `src/ab_test.py`, `src/ab_design.py` |
| 4 Propensity weighting on biased data | `notebooks/04_propensity_weighting.ipynb`, `src/ipw.py`, `src/biased_sample.py` |
| 5 Uplift models | `notebooks/05_uplift_models.ipynb`, `src/uplift.py`, `src/step5_train.py`, `src/step5_test.py` |
| 6 App and recommendation | `app.py`, `src/app_logic.py`, `app_data/summary.json`, `reports/recommendation.md` |

## Reproduce
    pip install -r requirements.txt
    python src/download.py                    # about 650 MB, into data/raw (not in Git)
    python src/build_features.py raw          # features in DuckDB
    python src/run_step4.py raw               # about 10 minutes
    python src/step5_train.py raw             # train only; freezes the choices
    python src/step5_test.py raw              # scores the test set once; refuses to run again
    python src/build_app_summary.py raw       # rebuilds app_data/summary.json from the saved results
    pytest -q

To check the code on made-up data first: `python src/make_sample.py` and `python src/build_features.py sample`. Numbers from the sample data are never results.
"""
(OUT / 'README.md').write_text(readme, encoding='utf-8', newline='\n')
print('written', len(rec.split()), 'words in the recommendation;', len(readme.split()), 'words in the README')
