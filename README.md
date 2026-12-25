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
Other scripts: `python src/profile_raw.py raw` (data facts), `python src/check_treatment_auc.py raw` (balance check). Step 2: `notebooks/02_quality_balance.ipynb`. Step 3: `notebooks/01_ab_test.ipynb`. Figures in `reports/figures/`.

## Plan
- [x] Step 1: features in SQL, leakage check, tests (original features only; extra features proposed later)
- [x] Step 2: data quality checks, exploration, group balance
- [x] Step 3: A/B test: lift, confidence interval, p-value, follow-up sample size
- [ ] Step 4: bias a copy of the data on purpose, recover the effect with propensity weighting
- [ ] Step 5: uplift models (logistic regression, then gradient boosting), CV + held-out test, Qini curves vs. baselines
- [ ] Step 6: Streamlit app and one-page recommendation

## Results
Add only after running on the real data. None yet.
