"""Write README.md, reports/recommendation.md and docs/index.html from app_data/summary.json,
so every number in them comes from the saved results.

    python src/make_docs.py            # rewrites the three files in the repository
    python src/make_docs.py SOME_DIR   # writes them under SOME_DIR instead (used by the tests)

To change the wording, edit this file (or make_site.py for the page), not the generated documents: a test
checks that the committed documents equal what these scripts produce from the summary.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doc_helpers import classify, main_cell, n2, p2, rng, thousand
from make_site import PAGE, build_page

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
S = json.loads((ROOT / 'app_data' / 'summary.json').read_text())
M = S['selected_model']
s2, s3, s4, s5 = S['step2'], S['step3'], S['step4'], S['step5']
cal = s5['calibration']
D = S['defaults']


# ----------------------------------------------------------------------------- per-cell advice
def advice(entry):
    kind, share = classify(entry, M)
    everyone = entry['everyone']
    if kind == 'none':
        return "Do not text."
    if kind == 'top_beats':
        return f"**Text the top {share}%.** Pays and beats texting everyone."
    if kind == 'everyone':
        return "**Text everyone.** Pays."
    if kind == 'top_pays_tie':
        other = "which also pays" if everyone['lo'] > 0 else "which is not shown to pay"
        return f"**Text the top {share}%.** Pays. Not shown better than texting everyone, {other}."
    if kind == 'stop_loses_less':
        return f"**Do not roll out.** The top {share}% is not shown to pay (it loses less than texting everyone). Pilot first."
    return f"**Do not roll out.** The top {share}% is not shown to pay. Pilot first."


rows = []
for cell in S['cells']:
    e = S['reference'][cell['key']]
    r = e[M]
    rows.append(f"| {cell['cost']:g} | {cell['profit']:.2f} | {advice(e)} | "
                f"{n2(r['net']['est'])} ({rng(r['net'])}) | {n2(e['everyone']['est'])} ({rng(e['everyone'])}) |")
table = "\n".join(rows)

main = main_cell(S)
mm, ev = main[M]['net'], main['everyone']
paired = main[M]['minus_everyone']
share_main = int(round(100 * main[M]['depth']))
L = s5['lift_in_top']
top25, top10, all_ = L[M]['25'], L[M]['10'], L[M]['100']
sp25 = L['recent_big_spenders']['25']

n_beat = sum(1 for c in S['cells'] if classify(S['reference'][c['key']], M)[0] == 'top_beats')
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
In the case we assumed (3 rubles per message, about {n2(s3['main_profit'])} rubles profit per extra purchase), texting the top {share_main}% of 100,000 customers would earn about {thousand(100000 * mm['est'])} rubles after message costs (plausible range {thousand(100000 * mm['lo'])} to {thousand(100000 * mm['hi'])}). Texting everyone would lose about {thousand(-100000 * ev['est'])} rubles (from a loss of {thousand(-100000 * ev['lo'])} to a gain of {thousand(100000 * ev['hi'])}). These totals assume your list resembles the customers tested: people who bought in roughly the last three weeks. A list with many lapsed customers would behave differently.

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

# ----------------------------------------------------------------------------- README (short; the story is on the page)
readme = f"""# Who should get the text?

Did a retailer's SMS campaign increase purchases, and which customers are worth messaging?

**[Read the two-minute project page]({PAGE})** | [One-page recommendation](reports/recommendation.md) | [Planning app](#try-the-app)

The data is the X5 RetailHero uplift experiment: {s3['n_total']:,} customers, each with a treatment flag saying whether they were assigned the SMS. The groups look alike before the SMS ({s2['n_control']:,} and {s2['n_treated']:,} customers; across {s2['n_features_compared']} features the largest difference is {100 * s2['max_abs_smd']:.2f}% of a typical spread), which is consistent with random assignment (a check, not proof).

## Main result
- **The SMS worked.** {p2(s3['rate_treated'])}% of customers who got it bought, against {p2(s3['rate_control'])}% of those who did not: a gain of {p2(s3['lift'])} percentage points (95% interval {p2(s3['ci_low'])} to {p2(s3['ci_high'])}). This applies to recently active customers.
- **It is uncertain whether texting everyone pays.** With an *assumed* cost of {s3['main_cost']:g} rubles per SMS and *assumed* profit of about {n2(s3['main_profit'])} rubles per extra purchase ({int(round(100 * s3['margin']))}% margin on the mean receipt of {n2(s3['mean_receipt'])}; rubles assumed, not X5 figures), break-even is a gain of {p2(s3['break_even_lift'])} points. The 95% interval of the measured gain includes it.
- **Texting the right customers did better, in that assumed case.** On a held-out test set of {s5['n_test']:,} customers, texting the top {share_main}% ranked by a logistic-regression uplift model earned about {n2(mm['est'])} rubles per client of the list (95% interval {n2(mm['lo'])} to {n2(mm['hi'])}), against {n2(ev['est'])} for texting everyone; the paired difference was {n2(paired['est'])} ({n2(paired['lo'])} to {n2(paired['hi'])}). Ranking by recent spend did worse than random.
- **The answer depends on the assumed costs.** At 1 ruble per SMS, targeting is not shown to beat texting everyone; at 5 rubles it was shown to pay only in the highest-profit case tested (120 rubles per extra purchase).

![Net profit by share of customers texted, test set, main assumed case](reports/figures/step5_profit_main.png)

## Try the app
    pip install -r requirements.txt
    streamlit run app.py

It runs from `app_data/summary.json` (aggregate results only), so it needs no raw data. Enter your own cost, profit per extra purchase, list size and budget; it chooses how many customers to text from training results only, shows how that choice did on the test set, and warns when the answer is uncertain or nothing pays. It says how many to text, not which client IDs.

## Limits
- **Assumptions.** Cost, margin and currency are assumptions; an extra purchase is valued at one average receipt. Intervals cover test-sample noise only.
- **Propensity weighting only partly worked** (`notebooks/04_propensity_weighting.ipynb`): off by {n2(100 * s4['primary_mean_abs_error'])} points on average and {n2(100 * s4['primary_worst_seed_abs_error'])} at worst, against {n2(100 * s4['naive_mean_abs_error'])} without it; it met {s4['rules_passed_of_recovery']} of 4 accuracy rules set in advance and failed the balance check in one seed.
- **Predicted uplift sizes are over-spread** (calibration slope {n2(cal['slope'])}, 95% interval {n2(cal['slope_lo'])} to {n2(cal['slope_hi'])}, where 1 would be right): use the model to rank, not to quote an uplift.
- **The test set was not entirely fresh.** The average effect and the Step 4 benchmark were computed on all customers, including later test customers, before the models were designed. No model used test outcomes; the test set was scored once.
- **Scope.** Only recently active customers are in the data. The data give no campaign date; the analysis assumes all purchases came before the SMS. One split, one experiment; package versions are not pinned.

## Reproduce
    pip install -r requirements.txt
    python src/download.py                    # about 650 MB, into data/raw (not in Git)
    python src/build_features.py raw          # features in DuckDB
    python src/run_step4.py raw               # about 10 minutes
    python src/step5_train.py raw             # train only; freezes the choices
    python src/step5_test.py raw              # scores the test set once; refuses to run again
    python src/build_app_summary.py raw       # rebuilds app_data/summary.json from the saved results
    python src/make_docs.py                   # rewrites this README, the recommendation and docs/index.html
    pytest -q

Code is in `src/` and `sql/`, analysis notebooks in `notebooks/`, tests in `tests/`. Made-up sample data (`python src/make_sample.py`) is only for checking the code; its numbers are never results.
"""

(OUT / 'reports').mkdir(parents=True, exist_ok=True)
(OUT / 'docs').mkdir(parents=True, exist_ok=True)
(OUT / 'reports' / 'recommendation.md').write_text(rec, encoding='utf-8', newline='\n')
(OUT / 'README.md').write_text(readme, encoding='utf-8', newline='\n')
(OUT / 'docs' / 'index.html').write_text(build_page(S), encoding='utf-8', newline='\n')
print('written:', len(rec.split()), 'words (recommendation),', len(readme.split()), 'words (README), docs/index.html',
      len(build_page(S)) // 1024, 'KB')
