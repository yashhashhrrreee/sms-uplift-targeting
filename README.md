# Who should get the text?

Did a retailer's SMS campaign increase purchases, and which customers are worth messaging?

## Run it
    pip install -r requirements.txt
    python src/make_sample.py          # made-up data, to check the code works
    python src/build_features.py sample
    pytest -q
    jupyter notebook notebooks/01_ab_test.ipynb

## Real data
    python src/download.py             # about 650 MB
    python src/build_features.py raw   # then set KIND = 'raw' in the notebook

If DuckDB runs out of memory, run `SET memory_limit='4GB'` on the connection.

Setup used: `python -m venv .venv`, then `.venv\Scripts\pip install -r requirements.txt`.
Other scripts: `python src/profile_raw.py raw` (data facts), `python src/check_treatment_auc.py raw` (balance check). Step 2: `notebooks/02_quality_balance.ipynb`. Step 3: `notebooks/01_ab_test.ipynb`. Step 4: `python src/run_step4.py raw` (about 10 minutes), then `notebooks/04_propensity_weighting.ipynb`. Figures in `reports/figures/`.

## Plan
- [x] Step 1: features in SQL, leakage check, tests (original features only; extra features proposed later)
- [x] Step 2: data quality checks, exploration, group balance
- [x] Step 3: A/B test: lift, confidence interval, p-value, follow-up sample size
- [x] Step 4: bias a copy of the data on purpose, recover the effect with propensity weighting (run; the primary model did **not** meet all of the pre-set recovery rules, see notebook 04)
- [ ] Step 5: uplift models (logistic regression, then gradient boosting), CV + held-out test, Qini curves vs. baselines
- [ ] Step 6: Streamlit app and one-page recommendation

## Results
Real X5 data (200,039 labelled clients). Cost, margin and currency in the profit calculation are **assumptions**, not X5 figures.

- **Did the SMS increase purchases?** Yes. Purchase rate 63.65% (treated) vs 60.33% (control): lift 3.32 percentage points, 95% CI 2.90 to 3.75, p < 0.001. Applies to recently active customers only.
- **Is texting everyone profitable?** Uncertain. With the assumed cost (3) and margin (20%), break-even is about 3.5 points, inside the interval. It pays at 1 per SMS, loses at 5; see the grid in notebook 01.
- **Can propensity weighting recover the randomized answer from deliberately biased data?** Mostly, but not by the standard I set in advance. The naive estimate was off by about 13 points; the weighted one by about 0.5 on average (benchmark 3.12). It missed two of four recovery rules and one balance check, mainly because of extreme weights in the tails. Details in notebook 04.
