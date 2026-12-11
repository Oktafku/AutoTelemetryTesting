# 🚗 Connected Vehicle Telemetry Validation & Test Automation Framework

A simulation of a production-grade automotive data pipeline in PySpark. This project demonstrates proficiency in big data testing, data quality validation, and anomaly detection for telemetry data.

## 🏛️ Architectural Pattern: Medallion (Lakehouse)
To ensure data reliability and observability, the framework follows the [Databricks Medallion Architecture](https://www.databricks.com/glossary/medallion-architecture):

*   **🥉 Bronze (Raw)**: Captures raw JSON telemetry (VIN, GPS, Speed, Temp) with minimal transformation. Includes ingestion metadata (`ingested_at`) for full audit lineage.
*   **🥈 Silver (Validated)**: The "Quality Gate." Performs schema enforcement, deduplication, and applies **Physical Boundary Rules** for anomaly detection (e.g., filtering impossible sensor readings).
*   **🥇 Gold (Curated)**: Business-ready aggregations. Computes rolling vehicle health metrics (Avg Speed, Max Temp) optimized for downstream analytical consumption.

## 🛠️ Key Engineering Features
*   **Data Quality Gates & Contracts**: Automated schema validation ensures that incoming data matches expected types, preventing downstream pipeline failures due to schema drift.
*   **Performance & Scalability Benchmarking**: Includes a dedicated performance suite that validates **Throughput (records/sec)** and **Processing Latency**. It uses a streaming data generator to simulate high-volume scenarios (50k+ records) without memory overhead.
*   **Anomaly Detection & Governance**: Implements automated flags for sensor failures. The framework includes data governance tests that monitor anomaly rates, providing early warning systems for systemic hardware issues.
*   **Data Drift Check**: Compares a current window of telemetry with a reference window using the Population Stability Index (PSI) per feature (`src/drift.py`). Default alarm threshold 0.2 (a common rule of thumb, tune per feature). It catches fleet-wide shifts that no single-record rule sees: in `tests/test_drift.py` engine temperatures run 3 °C warmer, every record stays under the 130 °C limit, and the drift check still flags it (PSI ≈ 0.75) while speed stays quiet. Windows under 1,000 rows get a warning, because at ~100 rows sampling noise alone can push PSI past 0.2.
*   **ML Model Validation**: A decision-tree anomaly classifier is trained on generated telemetry and checked against a hand-labelled golden dataset for accuracy and for recall on the anomaly class (missed anomalies are the costly error).
*   **Modern Python Tooling**: Utilizes `uv` for extremely fast, reproducible dependency management and `ruff` for enforcing high code quality standards.
*   **CI/CD Integration**: Every commit is validated via GitHub Actions, running a multi-stage pipeline of linting, unit testing (with in-memory DataFrames), and performance benchmarking.

## 🚀 Tech Stack
*   **Data Processing**: PySpark 4.1.1 (Simulated local cluster)
*   **Storage**: Delta Lake 4.1.0
*   **Testing**: Pytest (Architected with I/O separation for pure unit testability)
*   **Environment**: Python 3.11, Java 17+ (for Spark), `uv`, `ruff`

## 🏁 Execution Guide

### Installation
```bash
# Sync environment and dependencies
uv sync
```

### Running the Pipeline
```bash
# Execute the full Medallion workflow using the project script
uv run telemetry-validate

# Or via the module path
uv run python -m src.main
```

### Running the Test Suites
```bash
# Functional & Data Quality Tests
uv run pytest tests/ -m "not performance"

# Performance & Scalability Benchmarking (with logging)
uv run pytest tests/test_performance.py -m "performance" --log-cli-level=INFO

# ML Model Validation Tests
uv run pytest tests/test_model_validation.py

# Data Drift Tests
uv run pytest tests/test_drift.py
```

## 🗺️ Developer Roadmap

To further align this framework with enterprise Azure environments, the following enhancements are planned:

* **☁️ Azure Databricks Integration:** Transition the local execution environment to a remote Databricks cluster using **Databricks Connect v2**. This will allow the Pytest suite to run seamlessly against a live, ephemeral cloud cluster.
* **🔄 CI/CD Migration to Azure DevOps:** Port the existing GitHub Actions pipeline into an `azure-pipelines.yml` structure, securely injecting Azure Key Vault secrets for Databricks authentication.
* **🗄️ SQL-Based Quality Rules (Data Contracts):** Introduce pure Spark SQL transformation steps (`spark.sql()`) and corresponding tests to expand upon the PySpark DataFrame API logic, catering to hybrid SQL/Python data engineering teams.
* **📊 Advanced Data Lineage:** Implement tests targeting Delta Lake's transaction logs (`DESCRIBE HISTORY`) to programmatically validate audit trails and data lineage management.