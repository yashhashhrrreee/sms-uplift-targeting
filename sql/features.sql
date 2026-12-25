-- One row per labelled client. Concepts used: CTEs, joins, window functions.
-- Needs a one-row table `params(cutoff TIMESTAMP)`, created by build_features.py.
-- cutoff NULL  = use every receipt (ASSUMPTION: the dataset says all purchases are
--                from before the SMS, but gives no date, so we cannot check it).
-- cutoff given = ignore receipts at or after it, and measure recency from it.

-- The raw table has one row per PRODUCT, and purchase_sum is the receipt total.
-- Collapse to one row per receipt first, or spend gets counted several times.
CREATE OR REPLACE TABLE receipts AS
SELECT client_id,
       transaction_id,
       MIN(CAST(transaction_datetime AS TIMESTAMP)) AS bought_at,
       MAX(purchase_sum)                            AS total,
       COUNT(*)                                     AS product_lines
FROM purchases
GROUP BY client_id, transaction_id
HAVING (SELECT cutoff FROM params) IS NULL
    OR MIN(CAST(transaction_datetime AS TIMESTAMP)) < (SELECT cutoff FROM params);

CREATE OR REPLACE TABLE features AS
WITH bounds AS (
    SELECT COALESCE((SELECT cutoff FROM params), MAX(bought_at)) AS data_end
    FROM receipts
),
gaps AS (
    SELECT *,
           date_diff('day',
               LAG(bought_at) OVER (PARTITION BY client_id ORDER BY bought_at),
               bought_at) AS days_since_prev
    FROM receipts
),
behaviour AS (
    SELECT client_id,
           date_diff('day', MAX(bought_at), ANY_VALUE(data_end)) AS recency_days,
           COUNT(*)              AS frequency,
           SUM(total)            AS monetary,
           AVG(total)            AS avg_receipt,
           AVG(product_lines)    AS avg_lines,
           AVG(days_since_prev)  AS avg_gap_days,
           COALESCE(SUM(total) FILTER (WHERE bought_at >  data_end - INTERVAL 30 DAY), 0) AS spend_last_30d,
           COALESCE(SUM(total) FILTER (WHERE bought_at <= data_end - INTERVAL 30 DAY
                                   AND bought_at >  data_end - INTERVAL 60 DAY), 0) AS spend_prev_30d
    FROM gaps CROSS JOIN bounds
    GROUP BY client_id
)
SELECT t.client_id,
       t.treatment_flg,
       t.target,
       CASE WHEN c.age BETWEEN 14 AND 100 THEN c.age END AS age,   -- drop impossible ages
       c.gender,
       b.client_id IS NOT NULL                        AS has_history,
       b.recency_days,                                 -- NULL: never bought, no sensible number
       COALESCE(b.frequency, 0)                       AS frequency,
       COALESCE(b.monetary, 0)                        AS monetary,
       b.avg_receipt,                                  -- NULL: no receipts to average
       b.avg_lines,
       b.avg_gap_days,                                 -- NULL also when only one receipt
       COALESCE(b.spend_last_30d, 0)                  AS spend_last_30d,
       COALESCE(b.spend_prev_30d, 0)                  AS spend_prev_30d,
       COALESCE(b.spend_last_30d, 0) - COALESCE(b.spend_prev_30d, 0) AS spend_trend
FROM uplift_train t
LEFT JOIN clients   c USING (client_id)
LEFT JOIN behaviour b USING (client_id);
-- Left out on purpose:
--  * first_redeem_date / first_issue_date: not used until checked against the cutoff.
--  * spend_quintile: NTILE over all clients would share cut points between future
--    train and test rows. Compute it later from training rows only.
