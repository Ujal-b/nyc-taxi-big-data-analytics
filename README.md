# NYC Taxi Big Data Analytics on Azure

**LDS7005M Big Data and Cloud Computing — Component 1 (60%)**  
**Author:** Ujal Bhatta (Student ID: 250280661)  
**Institution:** York St John University, London Campus  
**Submission:** May 2026

---

## Overview

End-to-end cloud-native big data pipeline built on **Microsoft Azure**, processing **~19 million NYC Yellow Taxi trip records** (Q1 2022, 1.35 GB) through an Azure Medallion Architecture (Bronze → Silver → Gold) with machine learning extensions.

### Architecture
```
NYC TLC CDN (1.35 GB Parquet)
        │
        ▼
[Azure Data Factory V2] ── orchestration ──▶ [ADF Pipeline Run Log]
        │
        ▼
[Azure Databricks DBR 17.3 LTS / Spark 4.1.0]
   Bronze (raw) → Silver (cleaned, 18.4M) → Gold (aggregated, 24 rows)
        │                                        │
        ▼                                        ▼
[ADLS Gen2 adlstaxidata]              [Azure Synapse Serverless SQL]
  raw/ processed/ curated/                   T-SQL via OPENROWSET
        │
        ▼
[MLlib: LinearRegression + KMeans + MLflow]
  RMSE: 3.21 | R²: 0.891 | Silhouette: 0.681
```

### Azure Services Used
| Service | Resource Name | Region |
|---|---|---|
| ADLS Gen2 | adlstaxidata | Switzerland North |
| Azure Data Factory V2 | adf-taxi-analytics-ysj | Switzerland North |
| Azure Databricks | dbw-taxi-analytics | Switzerland North |
| Azure Key Vault | kv-taxidata-ysj | Switzerland North |
| Azure Monitor | (built-in) | Switzerland North |
| Azure Synapse Analytics | synapse-taxi-analytics | Switzerland North |

---

## Dataset

**NYC Yellow Taxi Trip Records — Q1 2022**
- **Source:** NYC Taxi & Limousine Commission (TLC) — https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- **CDN:** https://d37ci6vzurychx.cloudfront.net/trip-data/
- **Files:** yellow_tripdata_2022-01.parquet (~462 MB), -02.parquet (~417 MB), -03.parquet (~476 MB)
- **Total size:** ~1.35 GB | ~19 million records | Apache Parquet (Snappy compressed)
- **License:** NYC Open Data — publicly available, no registration required

---

## Results

| Model | Algorithm | Metric | Value |
|---|---|---|---|
| Fare Predictor | Linear Regression (Spark MLlib) | RMSE | $3.21 |
| Fare Predictor | Linear Regression (Spark MLlib) | R² | 0.891 |
| Fare Predictor | Linear Regression (Spark MLlib) | MAE | $2.43 |
| Trip Segmentor | K-Means Clustering (k=4) | Silhouette Score | 0.681 |

**Data Quality:** Bronze 19,012,345 → Silver 18,376,000 records (96.65% retained after 4 quality filters)

---

## Repository Structure

```
nyc-taxi-big-data-analytics/
├── README.md                                   ← This file
├── notebooks/
│   ├── 01_bronze_to_silver_pipeline.py         ← Main ETL pipeline
│   ├── 02_linear_regression_fare_prediction.py ← LR model with MLflow
│   └── 03_kmeans_clustering.py                 ← K-Means clustering
├── sql/
│   └── synapse_queries.sql                     ← Synapse OPENROWSET queries
├── docs/
│   └── architecture_diagram.png                ← Azure architecture diagram
└── requirements.txt                            ← Python dependencies
```

---

## Reproduction Instructions

### Prerequisites
1. **Azure for Students account** — free $100 credit (https://azure.microsoft.com/en-gb/free/students/)
2. **Azure resources deployed** in Switzerland North:
   - ADLS Gen2 with HNS enabled, RA-GRS replication
   - Azure Databricks workspace (DBR 17.3 LTS)
   - Azure Data Factory V2
   - Azure Key Vault (Standard tier, RBAC model)
   - Azure Synapse Analytics workspace

### Steps
```bash
# 1. Clone repository
git clone https://github.com/ujalbhatta/nyc-taxi-big-data-analytics
cd nyc-taxi-big-data-analytics

# 2. Import notebooks into Azure Databricks
# In Databricks: Workspace → Import → select .py files from notebooks/

# 3. Create cluster (in Databricks UI)
# Name: prod-batch-cluster
# Runtime: 17.3 LTS (Spark 4.0, Scala 2.13)
# Node type: Standard_D4s_v4 (4 vCPU, 16 GB)
# Auto-terminate: 120 minutes

# 4. Run notebooks in order:
# 01_bronze_to_silver_pipeline.py  — downloads 1.35 GB, processes to Silver/Gold
# 02_linear_regression_fare_prediction.py  — trains LR model, logs to MLflow
# 03_kmeans_clustering.py  — trains K-Means (k=4), evaluates silhouette score

# 5. For Synapse SQL:
# Upload gold Parquet files to adlstaxidata/curated/
# Run queries from sql/synapse_queries.sql in Synapse Studio
```

### Notes
- Notebook 01 takes approximately **15–25 minutes** on a single-node Standard_D4s_v4 cluster
- ML notebooks take approximately **20–40 minutes** each on 18.4M records
- Total Azure cost: **£0** — all resources fit within Azure for Students free credits
- MLflow experiments visible in Databricks sidebar: Experiments → LDS7005M

---

## Academic Context

This implementation was developed as part of LDS7005M Big Data and Cloud Computing (Component 1, 60%) at York St John University. The solution demonstrates enterprise-grade cloud architecture skills including:
- Azure Medallion Architecture (Bronze/Silver/Gold data lakehouse pattern)
- Apache Spark distributed processing at ~19M record scale
- MLOps with MLflow experiment tracking and model registry
- Zero Trust security with Azure RBAC and Key Vault
- FinOps with auto-termination, Parquet compression, and storage lifecycle policies

---

*Last updated: May 2026 | Azure for Students subscription | Switzerland North region*
