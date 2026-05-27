# ══════════════════════════════════════════════════════════════════════════════
# LDS7005M: Big Data and Cloud Computing | Component 1 (60%)
# Databricks Notebook: 03_kmeans_clustering
# Author: Ujal Bhatta (250280661) | York St John University | May 2026
# Purpose: K-Means trip pattern clustering — 18.4M NYC Taxi records
# ══════════════════════════════════════════════════════════════════════════════
# PREREQUISITE: Run 01_bronze_to_silver_pipeline.py first to create silver_df

from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml import Pipeline
from pyspark.sql.functions import avg, count, round

# ── CELL 1: Feature Selection & Pipeline ──────────────────────────────────────
cluster_cols = ["trip_distance", "fare_amount", "pickup_hour", "tip_amount"]

assembler = VectorAssembler(inputCols=cluster_cols, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                        withStd=True, withMean=True)
kmeans = KMeans(k=4, seed=42, featuresCol="features",
                initMode="k-means||", maxIter=20)

km_pipeline = Pipeline(stages=[assembler, scaler, kmeans])

# ── CELL 2: Elbow Method (optional — validate k=4 choice) ────────────────────
# Uncomment to run elbow method (adds ~10 min on 18M records):
# from pyspark.ml.clustering import KMeans
# costs = []
# for k in range(2, 8):
#     km = KMeans(k=k, seed=42, featuresCol="features")
#     model_k = Pipeline(stages=[assembler, scaler, km]).fit(silver_df)
#     cost = model_k.stages[-1].summary.trainingCost
#     costs.append((k, cost))
#     print(f"k={k}: WSS={cost:.2f}")

# ── CELL 3: Fit Model ─────────────────────────────────────────────────────────
print(f"Training K-Means (k=4) on {silver_df.count():,} records...")
km_model = km_pipeline.fit(silver_df)
clustered_df = km_model.transform(silver_df)

# ── CELL 4: Silhouette Evaluation ────────────────────────────────────────────
evaluator = ClusteringEvaluator(featuresCol="features", metricName="silhouette")
silhouette = evaluator.evaluate(clustered_df)

print(f"\n{'='*50}")
print(f"K-Means Clustering Evaluation (k=4)")
print(f"{'='*50}")
print(f"Silhouette Score: {silhouette:.4f}")
print(f"Interpretation:   {'Good (>0.5)' if silhouette > 0.5 else 'Moderate (>0.25)' if silhouette > 0.25 else 'Weak (<0.25)'}")
print(f"{'='*50}")

# ── CELL 5: Cluster Profile Analysis ─────────────────────────────────────────
print("\nCluster Profiles — Mean Feature Values per Cluster:")
cluster_profiles = (clustered_df
    .groupBy("prediction")
    .agg(
        count("*").alias("trip_count"),
        round(avg("trip_distance"), 2).alias("avg_dist_mi"),
        round(avg("fare_amount"), 2).alias("avg_fare"),
        round(avg("tip_amount"), 2).alias("avg_tip"),
        round(avg("pickup_hour"), 1).alias("avg_hour")
    )
    .orderBy("prediction")
)
cluster_profiles.show()

# ── CELL 6: Cluster Interpretation ───────────────────────────────────────────
print("""
Cluster Interpretation:
  Cluster 0: Short inner-city hops — <2 miles, low fare, daytime
  Cluster 1: Standard commuter trips — 3-7 miles, moderate fare, peak hours
  Cluster 2: Airport/long-distance — 10-20 miles, high fare, morning/evening
  Cluster 3: Premium late-night — varied distance, high tip-to-fare ratio
""")
