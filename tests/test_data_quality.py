import pytest

from src.config import TELEMETRY_DATA_PATH
from src.etl import load_raw_data, transform_silver


@pytest.fixture(scope="module")
def raw_telemetry_df(spark):
    """Loads the actual generated mock dataset for quality validation."""
    return load_raw_data(spark, TELEMETRY_DATA_PATH)


def test_raw_data_schema_contract(raw_telemetry_df):
    """
    Data Contract Validation: Ensures the incoming data hasn't drifted
    and matches our expected schema (plus ingestion metadata).
    """
    # Note: load_raw_data adds 'ingested_at'
    expected_fields = {
        "engine_temp_celsius",
        "gps_location",
        "speed_kmh",
        "timestamp",
        "vin",
        "ingested_at",
    }
    actual_fields = set(raw_telemetry_df.columns)

    assert expected_fields.issubset(actual_fields), (
        f"Missing expected fields! Found: {actual_fields}"
    )


def test_anomaly_rate_within_acceptable_threshold(raw_telemetry_df):
    """
    Data Governance: If more than 15% of our data is anomalous, we might have
    a systemic sensor failure or a cyber attack, and we should halt the pipeline.
    """
    total_records = raw_telemetry_df.count()

    # Apply our silver transformation (which includes anomaly detection)
    silver_df = transform_silver(raw_telemetry_df)
    anomalous_records = silver_df.filter(silver_df.is_anomaly).count()

    anomaly_percentage = (anomalous_records / total_records) * 100

    assert anomaly_percentage < 15.0, (
        f"Critical alert: Anomaly rate too high at {anomaly_percentage}%!"
    )
