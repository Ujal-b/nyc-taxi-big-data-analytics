# ══════════════════════════════════════════════════════════════════════════════
# LDS7005M: Big Data and Cloud Computing | Component 1 (60%)
# Databricks Notebook: 01_bronze_to_silver_pipeline
# Author: Ujal Bhatta (250280661) | York St John University | May 2026
# Dataset: NYC Yellow Taxi Trip Records Q1 2022 (~1.35 GB, ~19M records)
# Source: NYC Taxi & Limousine Commission (TLC) CloudFront CDN
# ══════════════════════════════════════════════════════════════════════════════

# ── CELL 1: Environment Setup ─────────────────────────────────────────────────
print("=" * 60)
print("LDS7005M Big Data Pipeline — NYC Yellow Taxi Q1 2022")
print(f"Spark version: {spark.version}")
print("=" * 60)

from pyspark.sql.functions import col, hour, month, avg, sum, count, round, when

# ── CELL 2: Bronze Layer — Download Real NYC Taxi Data (≥1.35 GB) ─────────────
import urllib.request
import os

files = [
    ("yellow_2022_01.parquet", "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2022-01.parquet"),
    ("yellow_2022_02.parquet", "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2022-02.parquet"),
    ("yellow_2022_03.parquet", "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2022-03.parquet"),
]

total_bytes = 0
print("Downloading NYC TLC Parquet files...")
for fname, url in files:
    print(f"  Downloading {fname}...")
    urllib.request.urlretrieve(url, f"/tmp/{fname}")
    sz = os.path.getsize(f"/tmp/{fname}")
    total_bytes += sz
    print(f"  ✅ {fname}: {sz/(1024*1024):.1f} MB")

print(f"\nTotal downloaded: {total_bytes/(1024**3):.2f} GB")
print(f"Source: NYC TLC CloudFront CDN | License: NYC Open Data")

# ── CELL 3: Load Bronze DataFrame ─────────────────────────────────────────────
bronze_df = spark.read.parquet(
    "file:///tmp/yellow_2022_01.parquet",
    "file:///tmp/yellow_2022_02.parquet",
    "file:///tmp/yellow_2022_03.parquet"
)

bronze_count = bronze_df.count()
print(f"Bronze record count: {bronze_count:,}")
print(f"Columns: {len(bronze_df.columns)}")
bronze_df.printSchema()

# ── CELL 4: Silver Layer — Clean & Feature Engineering ────────────────────────
silver_df = (bronze_df
    .filter(col("trip_distance") > 0)           # Remove GPS failures/phantom trips
    .filter(col("fare_amount") > 0)              # Remove voids/complimentary rides
    .filter(col("fare_amount") < 500)            # Remove encoding error outliers
    .filter(col("passenger_count") > 0)          # Remove ghost trip records
    .withColumn("pickup_hour", hour(col("tpepPickupDatetime")))
    .withColumn("pickup_month", month(col("tpepPickupDatetime")))
    .withColumn("revenue_per_mile", round(col("fare_amount") / col("trip_distance"), 2))
    .withColumn("payment_type_desc",
        when(col("payment_type") == 1, "Credit Card")
        .when(col("payment_type") == 2, "Cash")
        .otherwise("Other"))
)

silver_count = silver_df.count()
removed = bronze_count - silver_count
print(f"Silver record count: {silver_count:,}")
print(f"Records removed:     {removed:,} ({removed/bronze_count*100:.2f}%)")
print(f"Data quality:        {silver_count/bronze_count*100:.2f}% retained")

# ── CELL 5: Detailed Pre-processing Statistics ────────────────────────────────
step1 = bronze_df.filter(col("trip_distance") > 0).count()
step2 = bronze_df.filter(col("trip_distance") > 0).filter(col("fare_amount") > 0).count()
step3 = bronze_df.filter(col("trip_distance") > 0).filter(col("fare_amount") > 0).filter(col("fare_amount") < 500).count()

print(f"Original (bronze):           {bronze_count:>12,}")
print(f"After trip_distance > 0:     {step1:>12,}  (removed {bronze_count-step1:,}, {(bronze_count-step1)/bronze_count*100:.2f}%)")
print(f"After fare_amount > 0:       {step2:>12,}  (removed {step1-step2:,}, {(step1-step2)/bronze_count*100:.2f}%)")
print(f"After fare_amount < 500:     {step3:>12,}  (removed {step2-step3:,}, {(step2-step3)/bronze_count*100:.2f}%)")
print(f"After passenger_count > 0:   {silver_count:>12,}  (removed {step3-silver_count:,}, {(step3-silver_count)/bronze_count*100:.2f}%)")
print(f"Total removed:               {bronze_count-silver_count:>12,}  ({(bronze_count-silver_count)/bronze_count*100:.2f}%)")

# ── CELL 6: Gold Layer — Peak Hour Business Aggregation ───────────────────────
gold_df = (silver_df.groupBy("pickup_hour")
    .agg(
        count("*").alias("trip_count"),
        round(avg("fare_amount"), 2).alias("avg_fare"),
        round(sum("totalAmount"), 2).alias("total_revenue"),
        round(avg("trip_distance"), 2).alias("avg_distance"),
        round(avg("tip_amount"), 2).alias("avg_tip")
    )
    .orderBy("pickup_hour")
)

print("Gold Layer — Peak Hour Demand Analysis (all 24 hours):")
gold_df.show(24, truncate=False)
print("=== Bronze → Silver → Gold Pipeline Complete ✅ ===")
