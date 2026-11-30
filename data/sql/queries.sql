
----- Q1: Revenue by plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

-------------- Q2: Subscribers who never successfully recharged

SELECT
    s.subscriber_id,
    s.tenure_months,
    s.city
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;

------------- Q3: Ranking subscribers within each city (q3a)

WITH subscriber_revenue AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked_subscribers AS(
SELECT
	subscriber_id,
        city,
        total,
        RANK() OVER (
            PARTITION BY city ORDER BY total DESC
        ) AS rank_no,
        DENSE_RANK() OVER (
            PARTITION BY city ORDER BY total DESC
        ) AS dense_rank_no,
        ROW_NUMBER() OVER (
            PARTITION BY city ORDER BY total DESC, subscriber_id
        ) AS row_num
    FROM subscriber_revenue
    ORDER BY city, row_num
)

SELECT * FROM ranked_subscribers;

------------Q3b per city, how many subscribers have RANK() = 1

WITH subscriber_revenue AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked_subscribers AS(
SELECT
        city,
        total,
        RANK() OVER (
            PARTITION BY city ORDER BY total DESC
        ) AS rank_no,
        DENSE_RANK() OVER (
            PARTITION BY city ORDER BY total DESC
        ) AS dense_rank_no,
        ROW_NUMBER() OVER (
            PARTITION BY city ORDER BY total DESC, subscriber_id
        ) AS row_num
    FROM subscriber_revenue
    ORDER BY city, row_num
)
SELECT city, count(*) FROM ranked_subscribers
	WHERE rank_no=1
	GROUP BY city;

----------- Q3c For Kolkata the first four rows

WITH subscriber_revenue AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked_subscribers AS(
SELECT
	subscriber_id,
        city,
        total,
        RANK() OVER (
            PARTITION BY city ORDER BY total DESC
        ) AS rank_no,
        DENSE_RANK() OVER (
            PARTITION BY city ORDER BY total DESC
        ) AS dense_rank_no,
        ROW_NUMBER() OVER (
            PARTITION BY city ORDER BY total DESC, subscriber_id
        ) AS row_num
    FROM subscriber_revenue
    ORDER BY city, row_num
)
SELECT * FROM ranked_subscribers
	WHERE city='Kolkata'
	LIMIT 4;

----------------- Q4: Running total for subscriber TP00010

SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
AND status = 'success'
ORDER BY recharge_date, recharge_id;