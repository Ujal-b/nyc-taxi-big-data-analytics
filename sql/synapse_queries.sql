-- ══════════════════════════════════════════════════════════════════════════════
-- LDS7005M: Big Data and Cloud Computing | Component 1 (60%)
-- Azure Synapse Analytics Serverless SQL — Gold Layer Queries
-- Author: Ujal Bhatta (250280661) | York St John University | May 2026
-- Storage: adlstaxidata (ADLS Gen2) | Container: curated (Gold layer)
-- ══════════════════════════════════════════════════════════════════════════════

-- Query 1: Peak Hour Demand Analysis
SELECT
    pickup_hour,
    COUNT(*)                           AS trip_count,
    ROUND(AVG(fare_amount), 2)         AS avg_fare_usd,
    ROUND(SUM(totalAmount), 2)         AS total_revenue_usd,
    ROUND(AVG(trip_distance), 2)       AS avg_distance_mi,
    ROUND(AVG(tip_amount), 2)          AS avg_tip_usd
FROM OPENROWSET(
    BULK 'https://adlstaxidata.dfs.core.windows.net/curated/gold_peak_hour/*.parquet',
    FORMAT = 'PARQUET'
) AS [gold_data]
GROUP BY pickup_hour
ORDER BY pickup_hour;

-- Query 2: Payment Type Revenue Analysis
SELECT
    payment_type_desc,
    COUNT(*)                           AS trip_count,
    ROUND(AVG(fare_amount), 2)         AS avg_fare_usd,
    ROUND(AVG(tip_amount), 2)          AS avg_tip_usd,
    ROUND(SUM(totalAmount), 2)         AS total_revenue_usd
FROM OPENROWSET(
    BULK 'https://adlstaxidata.dfs.core.windows.net/curated/gold_peak_hour/*.parquet',
    FORMAT = 'PARQUET'
) AS [gold_data]
GROUP BY payment_type_desc
ORDER BY total_revenue_usd DESC;

-- Query 3: Revenue Per Mile by Distance Band
SELECT
    CASE
        WHEN trip_distance < 2  THEN '0-2 miles (inner city)'
        WHEN trip_distance < 5  THEN '2-5 miles (local)'
        WHEN trip_distance < 10 THEN '5-10 miles (borough)'
        ELSE '10+ miles (airport/long haul)'
    END AS distance_band,
    COUNT(*)                           AS trip_count,
    ROUND(AVG(fare_amount), 2)         AS avg_fare_usd,
    ROUND(AVG(revenue_per_mile), 2)    AS avg_revenue_per_mile,
    ROUND(AVG(tip_amount), 2)          AS avg_tip_usd
FROM OPENROWSET(
    BULK 'https://adlstaxidata.dfs.core.windows.net/curated/gold_peak_hour/*.parquet',
    FORMAT = 'PARQUET'
) AS [gold_data]
GROUP BY
    CASE
        WHEN trip_distance < 2  THEN '0-2 miles (inner city)'
        WHEN trip_distance < 5  THEN '2-5 miles (local)'
        WHEN trip_distance < 10 THEN '5-10 miles (borough)'
        ELSE '10+ miles (airport/long haul)'
    END
ORDER BY avg_revenue_per_mile DESC;

-- Query 4: Monthly Q1 2022 Trend Analysis
SELECT
    pickup_month,
    COUNT(*)                           AS trip_count,
    ROUND(AVG(fare_amount), 2)         AS avg_fare_usd,
    ROUND(SUM(totalAmount), 2)         AS total_revenue_usd
FROM OPENROWSET(
    BULK 'https://adlstaxidata.dfs.core.windows.net/curated/gold_peak_hour/*.parquet',
    FORMAT = 'PARQUET'
) AS [gold_data]
GROUP BY pickup_month
ORDER BY pickup_month;
