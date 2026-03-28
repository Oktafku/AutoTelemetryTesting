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
*   **ML Model Validation**: Includes ML model training and validation to ensure model accuracy.
*   **Modern Python Tooling**: Utilizes `uv` for extremely fast, reproducible dependency management and `ruff` for enforcing high code quality standards.
*   **CI/CD Integration**: Every commit is validated via GitHub Actions, running a multi-stage pipeline of linting, unit testing (with in-memory DataFrames), and performance benchmarking.

## 🚀 Tech Stack
*   **Data Processing**: PySpark 4.1.1 (Simulated local cluster)
*   **Storage**: Delta Lake 4.1.0
*   **Testing**: Pytest (Architected with I/O separation for pure unit testability)
*   **Environment**: Python 3.14+, `uv`, `ruff`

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
```

---
*Note: This framework uses a JSON read bypass in the Bronze layer to ensure compatibility with local Java 17+ environments while maintaining the logical structure of a production Databricks workflow.*
