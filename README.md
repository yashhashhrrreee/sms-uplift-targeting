# Who should get the text?

Did a retailer's SMS campaign increase purchases, and which customers are worth messaging? Data: the X5 RetailHero uplift experiment, 200,039 customers randomly assigned to receive an SMS or not.

## Main result
- **The SMS worked.** 63.65% of customers who got it bought, against 60.33% of those who did not: a lift of 3.32 percentage points (95% interval 2.90 to 3.75). This applies to recently active customers.
- **Texting everyone is not clearly worth it.** With an *assumed* cost of 3 rubles per SMS and *assumed* profit of about 85.46 rubles per extra purchase (20% margin on the mean receipt of 427.29; rubles assumed, not X5 figures), break-even is a lift of 3.51 points, just above the measured 3.32.
- **Texting the right customers is, in that assumed case.** On a held-out test set of 60,012 customers, texting the top 25% ranked by a logistic-regression uplift model earned about 0.61 rubles per client of the list (95% interval 0.29 to 0.94), against -0.16 for texting everyone. Ranking by recent spend does worse than random.
- **The answer depends on the assumed costs.** At 1 ruble per SMS, targeting is not shown to beat texting everyone; at 5 rubles it was shown to pay only in the highest-profit case tested (120 rubles per extra purchase). The one-page [recommendation](reports/recommendation.md) gives the advice for each tested cost and profit combination.

![Net profit by share of customers texted, test set, main assumed case](reports/figures/step5_profit_main.png)

## Try the app
    pip install -r requirements.txt
    streamlit run app.py

It runs from `app_data/summary.json` (aggregate results only), so it needs no raw data. Enter your own cost and profit per extra purchase, list size and budget. It chooses how many customers to text from training results only and shows how that choice did on the test set, with warnings when the answer is uncertain or nothing pays. It says how many to text, not which client IDs (that needs the fitted model and client data, which are not in this repository).

## Limits
- **Assumptions.** Cost, margin and the currency are assumptions, and an extra purchase is valued at one average receipt. Intervals cover test-sample noise only, not errors in these inputs or refitting the model.
- **Propensity weighting only partly worked** (Step 4, `notebooks/04_propensity_weighting.ipynb`). On deliberately biased data the weighted estimate was off from the matching benchmark (3.12 points) by 0.46 points on average and 0.90 at worst, against 12.83 for the naive estimate, but it met 2 of the 4 accuracy rules I set in advance and failed the balance check in one seed, mainly because of a few very large weights.
- **Predicted uplift sizes are over-spread.** The model ranks customers well (observed lift 5.50 points higher in the top fifth than the bottom fifth), but its calibration slope is 0.68 (95% interval 0.43 to 0.93, where 1 would be right), so use it to rank, not to quote an uplift.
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
