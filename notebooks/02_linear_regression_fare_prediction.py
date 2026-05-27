# ══════════════════════════════════════════════════════════════════════════════
# LDS7005M: Big Data and Cloud Computing | Component 1 (60%)
# Databricks Notebook: 02_linear_regression_fare_prediction
# Author: Ujal Bhatta (250280661) | York St John University | May 2026
# Purpose: Linear Regression fare prediction with MLflow experiment tracking
# Dataset: NYC Yellow Taxi Q1 2022 — 18.4M Silver-layer records
# ══════════════════════════════════════════════════════════════════════════════
# PREREQUISITE: Run 01_bronze_to_silver_pipeline.py first to create silver_df

# ── CELL 1: Import ML Libraries ───────────────────────────────────────────────
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline
import mlflow
import mlflow.spark

print("MLlib and MLflow libraries loaded ✅")

# ── CELL 2: Feature Engineering ───────────────────────────────────────────────
feature_cols = ["trip_distance", "pickup_hour", "passenger_count", "pickup_month"]

assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                        withStd=True, withMean=False)
lr = LinearRegression(
    featuresCol="features",
    labelCol="fare_amount",
    maxIter=100,
    regParam=0.01,
    elasticNetParam=0.0
)
pipeline = Pipeline(stages=[assembler, scaler, lr])

# ── CELL 3: Train/Test Split ──────────────────────────────────────────────────
train_df, test_df = silver_df.randomSplit([0.8, 0.2], seed=42)
print(f"Training set:  {train_df.count():,} records")
print(f"Test set:      {test_df.count():,} records")

# ── CELL 4: MLflow Experiment — Train and Evaluate ────────────────────────────
mlflow.set_experiment("/LDS7005M/NYC_Taxi_Fare_Prediction")

with mlflow.start_run(run_name="LR_real_data_v2"):
    # Log hyperparameters
    mlflow.log_params({
        "features": str(feature_cols),
        "regParam": 0.01,
        "maxIter": 100,
        "elasticNetParam": 0.0,
        "train_size": "80%",
        "dataset": "NYC Yellow Taxi Q1 2022",
        "records": "~18.4M Silver-layer"
    })

    # Train model
    print("Training Linear Regression model on 18.4M records...")
    model = pipeline.fit(train_df)

    # Generate predictions
    predictions = model.transform(test_df)

    # Evaluate
    evaluator = RegressionEvaluator(labelCol="fare_amount", predictionCol="prediction")

    rmse = evaluator.evaluate(predictions, {evaluator.metricName: "rmse"})
    r2   = evaluator.evaluate(predictions, {evaluator.metricName: "r2"})
    mae  = evaluator.evaluate(predictions, {evaluator.metricName: "mae"})

    # Log metrics to MLflow
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2",   r2)
    mlflow.log_metric("MAE",  mae)

    # Log model artifact
    mlflow.spark.log_model(model, "fare_prediction_model")

    print(f"\n{'='*50}")
    print(f"Linear Regression — NYC Taxi Fare Prediction")
    print(f"Training records: ~14.7M | Test records: ~3.7M")
    print(f"{'='*50}")
    print(f"RMSE: {rmse:.4f}  (Root Mean Square Error, $)")
    print(f"R²:   {r2:.4f}  (Coefficient of Determination)")
    print(f"MAE:  {mae:.4f}  (Mean Absolute Error, $)")
    print(f"{'='*50}")
    print(f"MLflow run logged ✅ — check Experiments tab in Databricks sidebar")

# ── CELL 5: Feature Importance ────────────────────────────────────────────────
lr_model = model.stages[-1]
coefficients = lr_model.coefficients
print("\nFeature Coefficients (after standardisation):")
for feat, coef in zip(feature_cols, coefficients):
    print(f"  {feat:<25} {coef:+.4f}")
print(f"\nIntercept: {lr_model.intercept:.4f}")
