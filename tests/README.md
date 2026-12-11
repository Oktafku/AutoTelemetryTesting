# 🧪 Testing Strategy & Architecture

This directory contains the automated test suite for the Connected Vehicle Telemetry Framework. The testing architecture is designed to be highly deterministic, CI/CD-friendly, and representative of enterprise Databricks environments.

## 📐 Test Data Management Philosophy

We employ a hybrid approach to test data management to balance readability with realism:

* **Inline Mocking (Unit Tests):** For isolated ETL unit tests (e.g., `test_etl.py`), mock DataFrames are constructed inline using small arrays of `Row` objects. This maximizes developer readability, ensuring that the inputs, edge cases (e.g., nulls, negative speeds), and expected outputs are visible on the same screen.
* **File-Based Fixtures (Integration & ML Tests):** For complex validations like Machine Learning accuracy thresholds, we use static, version-controlled JSON files located in `tests/fixtures/` (e.g., `golden_dataset.json`). The golden dataset is small (18 hand-labelled records, including edge values) and fixed across all CI/CD runs: a regression check on known cases, not a statistical benchmark.
* **Dynamic Data (Performance Tests):** For scalability benchmarking (e.g., `test_performance.py`), large volumes of mock data (50k+ records) are generated dynamically at runtime and excluded from version control to prevent repository bloat.

## 🤖 Machine Learning Validation Strategy

1.  **A real model, not a mock:** `test_model_validation.py` trains a small decision tree on generated telemetry (labelled by the silver-layer rules) in a module fixture, in seconds on local Spark. It stands in for a model served from a registry; it is trained in the test run because loading saved Spark models fails on some local Java setups.
2.  **Separate data:** training data is generated with its own seed and never includes the golden dataset.
3.  **Two acceptance criteria:** accuracy ≥ 0.80 and recall on the anomaly class ≥ 0.80. Accuracy alone can look fine while the model misses the rare class that matters.

## 📈 Data Drift Strategy

`test_drift.py` checks the PSI drift check in three situations: identical data (PSI = 0), a fresh sample of the same behaviour (no alarm), and a fleet-wide 3 °C engine-temperature shift that no single record reveals (alarm on temperature only). The pipeline (`src/main.py`) runs the same check on every batch, older half against newer half.
