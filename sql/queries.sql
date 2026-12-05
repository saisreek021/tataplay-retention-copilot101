SELECT
    p.plan_name,
    SUM(r.amount_inr) AS revenue,
    AVG(r.amount_inr) AS avg_amount,
    COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
FROM recharges r
JOIN subscribers s ON r.subscriber_id = s.subscriber_id
JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue DESC;

SELECT
    s.*
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
   AND r.status = 'success'
WHERE r.recharge_id IS NULL;

WITH totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers s
    JOIN recharges r ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total,
    RANK() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id ASC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id ASC) AS dense_rnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id ASC) AS row_num
FROM totals
ORDER BY city, rnk, subscriber_id;


SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;