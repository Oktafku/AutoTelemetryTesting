import pytest
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from src.config import TELEMETRY_DATA_PATH
from src.etl import detect_anomalies, load_data


@pytest.fixture(scope="module")
def raw_telemetry_df(spark):
    """Loads the actual generated mock dataset for quality validation."""
    return load_data(spark, TELEMETRY_DATA_PATH)


def test_raw_data_schema_contract(raw_telemetry_df):
    """
    Data Contract Validation: Ensures the incoming data hasn't drifted
    and matches our expected schema exactly.
    """
    expected_schema = StructType(
        [
            StructField("engine_temp_celsius", DoubleType(), True),
            StructField("gps_location", StringType(), True),
            StructField("speed_kmh", DoubleType(), True),
            StructField("timestamp", StringType(), True),
            StructField("vin", StringType(), True),
        ]
    )

    assert raw_telemetry_df.schema == expected_schema, (
        "Schema drift detected in incoming telemetry data!"
    )


def test_anomaly_rate_within_acceptable_threshold(raw_telemetry_df):
    """
    Data Governance: If more than 15% of our data is anomalous, we might have
    a systemic sensor failure or a cyber attack, and we should halt the pipeline.
    """
    total_records = raw_telemetry_df.count()

    # Apply our anomaly detection rules to the raw data
    evaluated_df = detect_anomalies(raw_telemetry_df)
    anomalous_records = evaluated_df.filter(evaluated_df.is_anomaly).count()

    anomaly_percentage = (anomalous_records / total_records) * 100

    assert anomaly_percentage < 15.0, (
        f"Critical alert: Anomaly rate too high at {anomaly_percentage}%!"
    )
