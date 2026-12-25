# Decisions

Entries marked **inherited** were already in the starter repo; I reviewed them in Step 1 and recorded
why they exist. Nothing is deleted: a changed decision is marked "replaced by D<n>".

Dataset facts below come from the scikit-uplift documentation
(https://www.uplift-modeling.com/en/latest/api/datasets/fetch_x5.html) and from queries on the downloaded
files (`python src/profile_raw.py raw`).

---

## D1: DuckDB for all aggregation (inherited)
- Step: 1
- What I did: Kept DuckDB, reading the CSVs into tables and building features in SQL. `purchases` has 45,786,568 rows.
- Why: Too big to comfortably aggregate in pandas; DuckDB is on-disk, columnar, and runs the whole feature query in about 20 s here.
- Alternatives considered: pandas (the full table needs several GB and was ruled out by the project rules); Spark (heavy for a laptop and one table).
- When an alternative would be better: pandas for tables that fit in memory and need no SQL practice; Spark for data larger than one machine's disk.
- Trade-off or risk: The `.duckdb` file is about 0.95 GB and duplicates the CSVs; it is git-ignored.
- How to check it: `SELECT COUNT(*) FROM purchases` = 45,786,568, matching the documented count.
- Interview question: Why DuckDB instead of pandas or Spark for this data?

## D2: One row per receipt, total = MAX(purchase_sum) per (client_id, transaction_id) (inherited)
- Step: 1
- What I did: `receipts` groups product lines by `(client_id, transaction_id)` and takes `MAX(purchase_sum)`.
- Why: `purchase_sum` repeats the receipt total on every product line, so summing lines would multiply spend. Checked on real data: 0 groups of `(client_id, transaction_id)` have more than one distinct `purchase_sum`, so MAX equals the single value. 8,045,229 receipts by `(client_id, transaction_id)` (8,045,201 distinct `transaction_id` values; the 28 extra are IDs shared by two clients).
- Alternatives considered: `SUM(purchase_sum)` (wrong, repeats the total per line); `MIN`/`AVG` (same result here, but MAX is no better; I kept the starter's); grouping by `transaction_id` alone (28 transaction IDs are shared by more than one client, so this would merge different people's receipts).
- When an alternative would be better: Summing lines would be right if `purchase_sum` were a per-line amount, which this data does not do.
- Trade-off or risk: 567 receipts have total 0 (no negatives). I kept them (judgment call, see D15). Assumes a receipt is one `(client_id, transaction_id)`; the 28 shared IDs show IDs are not globally unique.
- How to check it: `tests/test_features.py::test_hand_checked_values` and `test_same_transaction_id_for_two_clients_is_not_merged`; I broke the SQL on purpose (SUM, and grouping by transaction only) and both tests failed.
- Interview question: The raw table has one row per product. How did you avoid counting spend several times?

## D3: Recency and windows measured from the latest receipt in the data (inherited)
- Step: 1
- What I did: By default "now" (`data_end`) is the latest receipt date, 2019-03-18 23:40:03. Recency and the 30/60-day spend windows count back from it. `date_diff('day', …)` counts calendar-day steps, not 24-hour blocks. A receipt exactly 30 days before `data_end` counts in the *previous* window.
- Why: Simple, and it needs no campaign date, which the dataset does not give (see D11).
- Alternatives considered: Fixed calendar date from outside the data (rejected: none is documented, and I won't invent one); recency in hours (more precision than the features need).
- When an alternative would be better: A real campaign timestamp, if one were known, as the cutoff (D11 supports this).
- Trade-off or risk: If any receipts are dated after the SMS, "now" moves into the post-SMS period and the features leak. This is unverifiable here (D11).
- How to check it: Window-edge test `test_window_edge_belongs_to_earlier_window`. Changing `<=` to `<` made it fail.
- Interview question: What is a "30 day spend" feature measured relative to, and why does that matter for leakage?

## D4: Ages outside 14–100 become NULL (inherited)
- Step: 1
- What I did: `age` is kept only if between 14 and 100; otherwise NULL.
- Why: Real `clients` ages range from -7491 to 1901, and 1,779 clients (of 400,162) fall outside 14–100.
- Alternatives considered: Dropping those clients (would remove clients from the experiment, which could unbalance the groups); capping to the range (invents an age).
- When an alternative would be better: A histogram of real ages might show a more natural bound.
- Trade-off or risk: **The bounds 14 and 100 are a guess from the starter, not checked against the age distribution.** To revisit in Step 2. NULLs must be handled by every model (HistGradientBoosting does; logistic regression needs imputation).
- How to check it: `test_age_cleaning`; `SELECT age, COUNT(*) FROM clients GROUP BY 1 ORDER BY 1`.
- Interview question: How did you treat impossible ages and why not delete those rows?

## D5: `first_redeem_date` and `first_issue_date` excluded from features (inherited)
- Step: 1
- What I did: Neither column is used.
- Why: 44,953 of 400,162 clients have a `first_redeem_date` later than the last purchase in the history (max 2019-11-20). Among the 200,039 training clients, 11,110 control and 11,490 treatment clients do. These dates are therefore not known to be before the SMS, and I have no campaign date to compare to.
- Alternatives considered: Using them with a cutoff (cannot, no documented date); using only dates before the end of history (this would still ask the model to learn from missingness that depends on the future).
- When an alternative would be better: If a campaign timestamp were documented, `first_issue_date` (all before the end of history) could safely give a tenure feature.
- Trade-off or risk: Loses a plausible loyalty feature.
- How to check it: `python src/profile_raw.py raw`, section "client date ranges".
- Interview question: Why did you drop a column that looks predictive?

## D6: Feature list and 30/60-day windows (inherited; judgment call)
- Step: 1
- What I did: Kept recency, frequency, monetary, avg receipt, avg lines per receipt, avg gap between receipts, spend in last 30 days, spend in the 30 days before that, their difference (`spend_trend`), age, gender.
- Why: Standard RFM-style behaviour features; cheap to compute and easy to explain.
- Alternatives considered: Adding store, product and points features (deferred by you; to be proposed later with a reason each).
- When an alternative would be better: If models underperform or you want to find segments, richer product and store features.
- Trade-off or risk: **The 30-day window length is a guess.** Note that every training client has bought within the last 22 days of the history, so recency has a narrow range.
- How to check it: `test_hand_checked_values`; `SELECT … FROM features` summary.
- Interview question: Why these features, and how do you know none use post-SMS data?

## D7: `spend_quintile` via NTILE over all clients (inherited) — replaced by D12
- Step: 1
- What I did: The starter added a spend quintile for each client.
- Why: Easy way to group by how much clients spend.
- Alternatives considered: See D12.
- When an alternative would be better: See D12.
- Trade-off or risk: See D12.
- How to check it: See D12.
- Interview question: See D12.

## D8: `read_csv_auto` on the gzip files, no parquet conversion (inherited, then measured)
- Step: 1
- What I did: Kept `read_csv_auto`. On the real files it chose sensible types (timestamps as TIMESTAMP, `purchase_sum` as DOUBLE, ids as VARCHAR) and loading all three tables took 19 s.
- Why: Simple, and fast enough.
- Alternatives considered: Writing explicit column types (safer against bad guessing, but the guessed schema matched what I expected, so I did not add the extra code); converting to Parquet (not needed at 19 s).
- When an alternative would be better: Explicit types if the schema were not stable; Parquet if loading were repeated often or the machine were slower.
- Trade-off or risk: Type sniffing could differ on another copy of the data. Row counts match the documentation (400,162 / 45,786,568 / 200,039), which is some evidence nothing was dropped.
- How to check it: `python src/profile_raw.py raw` ("row counts", "column types").
- Interview question: How do you know the CSV loaded completely and with the right types?

## D9: Made-up sample data only for testing code (inherited)
- Step: 1
- What I did: Kept `make_sample.py`. Its numbers are never reported as findings. The sample README/notebook default stays `'sample'` until Step 3.
- Why: Lets tests run without a 650 MB download.
- Alternatives considered: Testing on a slice of the real data (adds a data dependency to tests).
- When an alternative would be better: When you need realistic data quirks; the hand-built fixture in D14 covers the logic.
- Trade-off or risk: Sample is cleaner than the real data (for example no zero-total receipts, no shared IDs, every client has history).
- How to check it: `test_sample_data_pipeline_runs`.
- Interview question: Why keep fake data in a project with real data?

## D10: Notebook statistics choices (inherited; not yet run on real data)
- Step: 3 (reviewed in Step 1, to be re-decided in Steps 2–3)
- What I did: Nothing yet. Starter uses a chi-square SRM test assuming 50/50, standardised mean differences on 6 columns, a pooled two-proportion z-test, an unpooled CI, and `min_lift = 0.02` for sample size.
- Why: Common tools for an A/B test.
- Alternatives considered: Deferred to Step 3.
- When an alternative would be better: Deferred.
- Trade-off or risk: **`min_lift = 0.02` is an unexplained guess.** The expected 50/50 split comes from the documented "Treatment Ratio .5", not from my own check. The pooled z-test p-value and unpooled CI can disagree at the edge.
- How to check it: Step 3.
- Interview question: Why is the test's p-value pooled but its CI not, and does that matter?

## D11: Assumption: all purchases are from before the SMS; optional `cutoff`
- Step: 1
- What I did: Added `params(cutoff)` and a `cutoff` argument to `build()`. Default `None` uses every receipt. If given, receipts at or after it are ignored and recency is measured from it.
- Why: The documentation says `purchases.csv` is "clients' purchase history prior to communication" and `target` shows "if there was a purchase afterward", but gives **no campaign date**. I searched for one and found none. I do not invent or infer one.
- **ASSUMPTION: every receipt is from before the SMS.**
  - Could verify: last receipt in the data is 2019-03-18 23:40:03; first is 2018-11-21 21:02:33. The latest receipt in treatment and control are close (23:19:28 vs 22:59:56), and receipts per week by group in the last four weeks of history look alike with no jump near the end (checked with a query, not a test).
  - Could not verify: that this end date is before the SMS. Nothing in the data marks the send time.
- Alternatives considered: Picking a cutoff such as 2019-03-18 (invented); inferring one from where purchases stop (stopping at the last date is what we would expect either way).
- When an alternative would be better: As soon as a documented campaign date exists, pass it as `cutoff`.
- Trade-off or risk: If the assumption is wrong, features could carry post-SMS behaviour and every result would be suspect. The tests prove the code honours a cutoff; they cannot prove the data respects the assumption.
- How to check it: `test_cutoff_ignores_later_receipts` (features built with a cutoff equal features built on data with the later receipts deleted; with the cutoff filter disabled the test failed).
- Interview question: How do you know no feature contains information from after the SMS?

## D12: Dropped `spend_quintile` from SQL (replaces D7)
- Step: 1
- What I did: Removed it. If wanted, quintiles will be computed later from training rows only.
- Why (what changed our mind): The starter's `NTILE` ran over all clients before any train/test split, so cut points use the test rows too. It also gave a quintile to clients with NULL spend. Real data has no such clients, but the sample logic still allowed it.
- Alternatives considered: Keeping it and splitting later (leaves the shared cut points); computing it in the SQL on training clients only (requires the split to exist before the features, which makes SQL depend on modelling choices).
- When an alternative would be better: A fixed, business-defined spend band, which does not depend on the data.
- Trade-off or risk: Slightly less convenient. Raw `monetary` carries the same information.
- How to check it: `test_one_row_per_client_and_no_quintile`.
- Interview question: Why is computing a quantile feature on the whole dataset before splitting a form of leakage?

## D13: Clients with no purchase history
- Step: 1
- What I did: `has_history` flag; `frequency`, `monetary`, `spend_*`, `spend_trend` are 0 when there is no history; `recency_days`, `avg_receipt`, `avg_lines` stay NULL; `avg_gap_days` is NULL with fewer than two receipts.
- Why: Zero purchases is a count of zero, but "days since last purchase" or "average receipt" has no value. On the real data 0 of 200,039 training clients have no history, so this has no effect on results; it matters for correctness and the sample.
- Alternatives considered: NULL everywhere (a model could not tell "zero spend" from "unknown"); filling recency with a large number (invents a value).
- When an alternative would be better: Imputation chosen inside model training if a model cannot take NULLs.
- Trade-off or risk: 3,820 clients have NULL `avg_gap_days` (one receipt) and 883 have NULL `age`; models need a plan for these.
- How to check it: `test_client_without_purchases`, `test_single_receipt_client`.
- Interview question: Is a missing value the same thing as zero? Give an example from this project.

## D14: Tests use a hand-built fixture, checked by deliberately breaking the SQL
- Step: 1
- What I did: Replaced the old test (which restated the SQL's own logic on random data) with a six-client fixture whose expected numbers were worked out by hand. I then broke the SQL four ways (window `<=` to `<`, SUM instead of MAX, dropping the cutoff filter, merging shared transaction IDs) and confirmed a test failed each time. One first attempt was a syntax error and proved nothing; I redid it.
- Why: A passing test only means something if it can fail.
- Alternatives considered: Property tests on random data (do not give an independent expected answer); testing on a real-data slice (data dependency).
- When an alternative would be better: Random/property tests to find unexpected edge cases once the hand-built cases pass.
- Trade-off or risk: Only the cases I thought of are covered.
- How to check it: `pytest -q` (9 tests).
- Interview question: How do you know your tests would catch a bug?

## D15: Zero-total receipts kept
- Step: 1
- What I did: Kept the 567 receipts with `purchase_sum = 0`.
- Why: They are a tiny share of 8,045,201 receipts and I do not know what they represent (for example fully points-paid receipts). Judgment call, not tested.
- Alternatives considered: Drop them (changes frequency for those clients, and I have no reason they are errors).
- When an alternative would be better: If they turned out to be test or void transactions.
- Trade-off or risk: May slightly lower `avg_receipt` for a few clients.
- How to check it: `SELECT COUNT(*) FROM receipts WHERE total = 0`.
- Interview question: What did you do with receipts that had a total of zero and why?

## D16: Treatment-prediction AUC used as a balance check only
- Step: 1
- What I did: `src/check_treatment_auc.py` fits a gradient-boosting classifier to predict `treatment_flg` from the features, with 5-fold cross-validated AUC.
- Why: If assignment were random, features should not predict it. Result on real data: fold AUCs 0.4942, 0.4982, 0.5062, 0.4999, 0.5037, mean 0.5005.
- Alternatives considered: Per-feature standardised differences (done in Step 2; this complements them by looking at features jointly).
- When an alternative would be better: A per-feature table is easier to explain and shows which feature is off.
- Trade-off or risk: **This is not proof of no leakage.** A feature built from post-SMS data could still look balanced, particularly if the SMS had little effect on it. It only says the features, taken together, do not distinguish treatment from control, which fits random assignment. Randomization is still to be tested properly in Step 2.
- How to check it: Run `python src/check_treatment_auc.py raw`.
- Interview question: If the treatment-prediction AUC is 0.5, can you conclude your features have no leakage?
