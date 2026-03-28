import great_expectations as gx
import pytest

from src.config import TELEMETRY_DATA_PATH
from src.etl import load_raw_data, transform_silver


@pytest.fixture(scope="module")
def gx_validator(spark):
    """
    Initializes a Great Expectations Validator for the Silver layer data.
    """
    raw_df = load_raw_data(spark, TELEMETRY_DATA_PATH)
    silver_df = transform_silver(raw_df)

    context = gx.get_context()

    data_source = context.data_sources.add_spark("my_spark_datasource")

    data_asset = data_source.add_dataframe_asset(name="silver_telemetry_asset")
    batch_request = data_asset.build_batch_request(options={"dataframe": silver_df})
    validator = context.get_validator(
        batch_request=batch_request, create_expectation_suite_with_name="telemetry_SLA_suite"
    )
    return validator


def test_anomaly_rate_contract_with_gx(gx_validator):
    """
    Data Governance SLA: Ensures that the anomaly rate does not exceed 15%.
    Uses the GX 'mostly' parameter to enforce the 85% normal-data threshold.
    """
    # mostly=0.85 means at least 85% of records must have is_anomaly == False
    result = gx_validator.expect_column_values_to_be_in_set(
        column="is_anomaly", value_set=[False], mostly=0.85
    )

    assert result.success, (
        f"SLA Breach! Anomaly rate is too high. "
        f"Unexpected percentage: {result.result.get('unexpected_percent')}%"
    )


def test_schema_contract_with_gx(gx_validator):
    """
    Data Contract: Validates that all critical columns exist in the processed dataset.
    """
    critical_columns = ["vin", "speed_kmh", "engine_temp_celsius", "is_anomaly"]

    for col in critical_columns:
        result = gx_validator.expect_column_to_exist(col)
        assert result.success, f"Data Contract Violation: Missing critical column '{col}'"
