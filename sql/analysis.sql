-- запросы для отчёта, без оконных функций

-- Q1. Сплиты
SELECT
    split,
    COUNT(*) AS listings,
    ROUND(AVG(deal_probability), 4) AS avg_deal_probability,
    ROUND(100.0 * AVG(high_demand), 2) AS high_demand_pct,
    ROUND(AVG(price), 2) AS avg_price
FROM listings
GROUP BY split
ORDER BY CASE split WHEN 'train' THEN 1 WHEN 'val' THEN 2 ELSE 3 END;

-- Q2. По датам
SELECT
    d.date,
    d.day_of_week,
    d.day_name,
    COUNT(*) AS listings,
    ROUND(AVG(l.deal_probability), 4) AS avg_deal_probability,
    ROUND(100.0 * AVG(l.high_demand), 2) AS high_demand_pct
FROM listings l
JOIN dim_date d ON l.activation_date = d.date
GROUP BY d.date, d.day_of_week, d.day_name
ORDER BY d.date;

-- Q3. По категориям
-- отбрасываю срезы < 1000
SELECT
    c.parent_category_name,
    c.category_name,
    COUNT(*) AS listings,
    ROUND(AVG(l.deal_probability), 4) AS avg_deal_probability,
    ROUND(100.0 * AVG(l.high_demand), 2) AS high_demand_pct,
    ROUND(AVG(l.price), 2) AS avg_price
FROM listings l
JOIN dim_category c ON l.category_id = c.category_id
GROUP BY c.parent_category_name, c.category_name
HAVING COUNT(*) >= 1000
ORDER BY avg_deal_probability DESC;

-- Q4. По регионам
SELECT
    region,
    COUNT(*) AS listings,
    ROUND(AVG(deal_probability), 4) AS avg_deal_probability,
    ROUND(100.0 * AVG(high_demand), 2) AS high_demand_pct
FROM listings
GROUP BY region
HAVING COUNT(*) >= 1000
ORDER BY avg_deal_probability DESC;

-- Q5. По типу продавца
SELECT
    user_type,
    COUNT(*) AS listings,
    ROUND(AVG(deal_probability), 4) AS avg_deal_probability,
    ROUND(100.0 * AVG(high_demand), 2) AS high_demand_pct
FROM listings
GROUP BY user_type
ORDER BY avg_deal_probability DESC;

-- Q6. По цене
-- NULL отдельно
SELECT
    CASE
        WHEN price IS NULL THEN 'unknown'
        WHEN price < 500 THEN '<500'
        WHEN price < 1000 THEN '500-999'
        WHEN price < 5000 THEN '1000-4999'
        WHEN price < 20000 THEN '5000-19999'
        WHEN price < 100000 THEN '20000-99999'
        ELSE '100000+'
    END AS price_bucket,
    COUNT(*) AS listings,
    ROUND(AVG(deal_probability), 4) AS avg_deal_probability,
    ROUND(100.0 * AVG(high_demand), 2) AS high_demand_pct
FROM listings
GROUP BY price_bucket
ORDER BY MIN(price);

-- Q7. По дням недели
SELECT
    d.day_of_week,
    d.day_name,
    COUNT(*) AS listings,
    ROUND(AVG(l.deal_probability), 4) AS avg_deal_probability,
    ROUND(100.0 * AVG(l.high_demand), 2) AS high_demand_pct
FROM listings l
JOIN dim_date d ON l.activation_date = d.date
GROUP BY d.day_of_week, d.day_name
ORDER BY d.day_of_week;

-- Q8. Категория × тип продавца
-- HAVING убирает мелкие срезы
SELECT
    c.parent_category_name,
    l.user_type,
    COUNT(*) AS listings,
    ROUND(AVG(l.deal_probability), 4) AS avg_deal_probability,
    ROUND(100.0 * AVG(l.high_demand), 2) AS high_demand_pct
FROM listings l
JOIN dim_category c ON l.category_id = c.category_id
GROUP BY c.parent_category_name, l.user_type
HAVING COUNT(*) >= 500
ORDER BY avg_deal_probability DESC;

-- Q9. Длина описания
-- 0, <100, <300, <700, 700+
SELECT
    CASE
        WHEN description_len = 0 THEN '0'
        WHEN description_len < 100 THEN '1-99'
        WHEN description_len < 300 THEN '100-299'
        WHEN description_len < 700 THEN '300-699'
        ELSE '700+'
    END AS description_bucket,
    COUNT(*) AS listings,
    ROUND(AVG(deal_probability), 4) AS avg_deal_probability,
    ROUND(100.0 * AVG(high_demand), 2) AS high_demand_pct
FROM listings
GROUP BY description_bucket
ORDER BY MIN(description_len);
