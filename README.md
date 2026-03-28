# 🚗 Connected Vehicle Telemetry Validation & Test Automation Framework

A simulation of a production-grade automotive data pipeline in PySpark. This project demonstrates proficiency in big data testing, data quality validation, and anomaly detection for telemetry data.

## 🏗️ Architecture
1. **Mock Data Generation**: Simulates 200+ vehicle records (JSONL) with embedded sensor anomalies (overheating, illegal speeds).
2. **ETL Pipeline (PySpark)**:
   - **Load**: Ingests JSONL data using a memory-safe Python bypass to avoid local Hadoop/Java 21 conflicts.
   - **Clean**: Drops records missing critical identifiers (VIN, timestamp).
   - **Detect Anomalies**: Flags records with invalid speeds (<0 or >300 km/h) or engine overheating (>130°C).
   - **Aggregate**: Computes per-vehicle average speed and maximum engine temperature for healthy records.
3. **Automated Testing**:
   - **Unit Tests**: Logic verification with in-memory DataFrames.
   - **Data Quality (DQ) Tests**: Schema contract validation and anomaly rate thresholds.

## 🛠️ Tech Stack
- **Language**: Python 3.14+ (managed via `uv`)
- **Engine**: PySpark 4.1.1 (Local Mode)
- **Testing**: `pytest`
- **Configuration**: Python-based `src/config.py`

## 🚀 Getting Started

### Prerequisites
- [uv](https://github.com/astral-sh/uv) installed.
- Java 11/17/21 (required for PySpark).

### Installation
```bash
# Clone the repository
git clone git@github.com:Oktafku/AutoTelemetryTesting.git
cd AutoTelemetryTesting

# Install dependencies
uv sync
```

### Usage

1. **Generate Mock Telemetry Data**
   ```bash
   uv run python src/data_generator.py
   ```
   This creates `data/telemetry_data.json`.

2. **Run the ETL Pipeline**
   ```bash
   uv run python src/etl.py
   ```
   This will process the data, detect anomalies, and log the aggregated results to the console.

3. **Run the Test Suite**
   ```bash
   uv run pytest
   ```
## ⚙️ CI/CD & Automation
This repository utilizes **GitHub Actions** (.github/workflows/ci.yml) to enforce quality on every push and pull request. The ephemeral pipeline:

1. Provisions an Ubuntu runner and installs the exact Python version via .python-version.
2. Syncs dependencies instantly using uv caching.
3. Dynamically generates mock data.
4. Enforces strict code quality and formatting using ruff.
5. Executes the pytest suite.

## 🧪 Testing Strategy
- **`tests/test_etl.py`**: Validates transformation logic (cleaning, anomaly detection, aggregation) using deterministic mock DataFrames.
- **`tests/test_data_quality.py`**: Validates the actual generated dataset against a schema contract and business thresholds (e.g., "Anomaly rate must be < 15%").
- **`tests/environment/`**: Basic sanity check for the Spark environment.

## 🛡️ Data Quality Rules
- **Schema Contract**: Incoming JSON must strictly match the `vin`, `timestamp`, `speed_kmh`, `engine_temp_celsius`, and `gps_location` fields.
- **Anomaly Detection**:
  - `speed_kmh` must be between `0` and `300`.
  - `engine_temp_celsius` must be `≤ 130.0`.
