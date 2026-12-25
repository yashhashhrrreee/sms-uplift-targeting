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
       COUNT(*)                                     AS product_lines,
       -- points columns are the same on every line of a receipt; spent points are stored as negatives
       (MIN(regular_points_spent) < 0 OR MIN(express_points_spent) < 0) AS points_spent
FROM purchases
GROUP BY client_id, transaction_id
HAVING (SELECT cutoff FROM params) IS NULL
    OR MIN(CAST(transaction_datetime AS TIMESTAMP)) < (SELECT cutoff FROM params);

-- Breadth of shopping: distinct stores and products, over the lines of the receipts kept above.
CREATE OR REPLACE TABLE breadth AS
SELECT client_id,
       COUNT(DISTINCT store_id)   AS n_stores,
       COUNT(DISTINCT product_id) AS n_products
FROM purchases SEMI JOIN receipts USING (client_id, transaction_id)
GROUP BY client_id;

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
                                   AND bought_at >  data_end - INTERVAL 60 DAY), 0) AS spend_prev_30d,
           COUNT(*) FILTER (WHERE bought_at >  data_end - INTERVAL 30 DAY)            AS frequency_last_30d,
           COUNT(*) FILTER (WHERE bought_at <= data_end - INTERVAL 30 DAY
                              AND bought_at >  data_end - INTERVAL 60 DAY)            AS frequency_prev_30d,
           AVG(points_spent::INT)                                                      AS share_receipts_with_points_spent,
           AVG((isodow(bought_at) >= 6)::INT)                                          AS weekend_share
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
       COALESCE(b.spend_last_30d, 0) - COALESCE(b.spend_prev_30d, 0) AS spend_trend,
       -- added for the uplift models (Step 5)
       date_diff('day', CAST(c.first_issue_date AS TIMESTAMP), bo.data_end) AS tenure_days,
       COALESCE(b.frequency_last_30d, 0)              AS frequency_last_30d,
       COALESCE(b.frequency_prev_30d, 0)              AS frequency_prev_30d,
       COALESCE(br.n_stores, 0)                       AS n_stores,
       COALESCE(br.n_products, 0)                     AS n_products,
       b.share_receipts_with_points_spent,             -- NULL: no receipts
       b.weekend_share                                 -- NULL: no receipts
FROM uplift_train t
CROSS JOIN bounds bo
LEFT JOIN clients   c USING (client_id)
LEFT JOIN behaviour b USING (client_id)
LEFT JOIN breadth  br USING (client_id);
-- Left out on purpose:
--  * first_redeem_date: 44,953 clients redeem after the history ends, so it may be post-SMS.
--    first_issue_date is used only for tenure_days: every issue date is before the end of the
--    history, so it is pre-SMS under the same assumption as the purchases (see top of file).
--  * spend_quintile: NTILE over all clients would share cut points between future
--    train and test rows. Compute it later from training rows only.
