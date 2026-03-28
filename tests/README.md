# 🧪 Testing Strategy & Architecture

This directory contains the automated test suite for the Connected Vehicle Telemetry Framework. The testing architecture is designed to be highly deterministic, CI/CD-friendly, and representative of enterprise Databricks environments.

## 📐 Test Data Management Philosophy

We employ a hybrid approach to test data management to balance readability with realism:

* **Inline Mocking (Unit Tests):** For isolated ETL unit tests (e.g., `test_etl.py`), mock DataFrames are constructed inline using small arrays of `Row` objects. This maximizes developer readability, ensuring that the inputs, edge cases (e.g., nulls, negative speeds), and expected outputs are visible on the same screen.
* **File-Based Fixtures (Integration & ML Tests):** For complex validations like Machine Learning accuracy thresholds, we use static, version-controlled JSON files located in `tests/fixtures/` (e.g., `golden_dataset.json`). This ensures our models are evaluated against a statistically significant, immutable baseline across all CI/CD runs.
* **Dynamic Data (Performance Tests):** For scalability benchmarking (e.g., `test_performance.py`), large volumes of mock data (50k+ records) are generated dynamically at runtime and excluded from version control to prevent repository bloat.

## 🤖 Machine Learning Validation Strategy

In a production AI pipeline, CI/CD runners should not spend hours retraining models. Therefore, our testing strategy strictly separates **Model Training** from **Inference Validation**.

1.  **Inference-Only Testing:** The test suite (`test_model_validation.py`) does not train the `LogisticRegression` model. It evaluates inference.
2.  **MLflow Mocking:** Instead of loading physical `.model` files from disk (which can trigger Hadoop/Java security exceptions in local environments), we utilize Python's `unittest.mock.MagicMock`. This simulates loading a registered production model from an MLflow Model Registry, isolating our test suite from external I/O dependencies while accurately validating schema contracts and accuracy metrics against our Golden Dataset.