# Who should get the text?

Did a retailer's SMS campaign increase purchases, and which customers are worth messaging?

**[Read the two-minute project page](https://yashhashhrrreee.github.io/sms-uplift-targeting/)** | [One-page recommendation](reports/recommendation.md) | [Planning app](#try-the-app)

The data is the X5 RetailHero uplift experiment: 200,039 customers, each with a treatment flag saying whether they were assigned the SMS. The groups look alike before the SMS (100,058 and 99,981 customers; across 10 features the largest difference is 0.73% of a typical spread), which is consistent with random assignment (a check, not proof).

## Main result
- **The SMS worked.** 63.65% of customers who got it bought, against 60.33% of those who did not: a gain of 3.32 percentage points (95% interval 2.90 to 3.75). This applies to recently active customers.
- **It is uncertain whether texting everyone pays.** With an *assumed* cost of 3 rubles per SMS and *assumed* profit of about 85.46 rubles per extra purchase (20% margin on the mean receipt of 427.29; rubles assumed, not X5 figures), break-even is a gain of 3.51 points. The 95% interval of the measured gain includes it.
- **Texting the right customers did better, in that assumed case.** On a held-out test set of 60,012 customers, texting the top 25% ranked by a logistic-regression uplift model earned about 0.61 rubles per client of the list (95% interval 0.29 to 0.94), against -0.16 for texting everyone; the paired difference was 0.77 (0.17 to 1.33). Ranking by recent spend did worse than random.
- **The answer depends on the assumed costs.** At 1 ruble per SMS, targeting is not shown to beat texting everyone; at 5 rubles it was shown to pay only in the highest-profit case tested (120 rubles per extra purchase).

![Net profit by share of customers texted, test set, main assumed case](reports/figures/step5_profit_main.png)

## Try the app
    pip install -r requirements.txt
    streamlit run app.py

It runs from `app_data/summary.json` (aggregate results only), so it needs no raw data. Enter your own cost, profit per extra purchase, list size and budget; it chooses how many customers to text from training results only, shows how that choice did on the test set, and warns when the answer is uncertain or nothing pays. It says how many to text, not which client IDs.

## Limits
- **Assumptions.** Cost, margin and currency are assumptions; an extra purchase is valued at one average receipt. Intervals cover test-sample noise only.
- **Propensity weighting only partly worked** (`notebooks/04_propensity_weighting.ipynb`): off by 0.46 points on average and 0.90 at worst, against 12.83 without it; it met 2 of 4 accuracy rules set in advance and failed the balance check in one seed.
- **Predicted uplift sizes are over-spread** (calibration slope 0.68, 95% interval 0.43 to 0.93, where 1 would be right): use the model to rank, not to quote an uplift.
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
