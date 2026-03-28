import pytest
from pyspark.sql import Row
from src.etl import clean_data, detect_anomalies, aggregate_telemetry

def test_clean_data_drops_null_vins_and_timestamps(spark):
    """Verifies that records missing critical identifiers are dropped."""
    # Create mock data with intentional nulls
    mock_data = [
        Row(vin="VIN001", timestamp="2026-03-24T10:00:00", speed_kmh=60.0),
        Row(vin=None, timestamp="2026-03-24T10:01:00", speed_kmh=65.0),      # Should drop
        Row(vin="VIN002", timestamp=None, speed_kmh=70.0),                   # Should drop
    ]
    df = spark.createDataFrame(mock_data)
    
    cleaned_df = clean_data(df)
    
    # Assert we only have 1 row left
    assert cleaned_df.count() == 1
    assert cleaned_df.collect()[0]["vin"] == "VIN001"

def test_detect_anomalies_flags_physical_impossibilities(spark):
    """Verifies that the anomaly detection logic correctly flags bad sensor readings."""
    mock_data = [
        Row(vin="VIN001", speed_kmh=120.0, engine_temp_celsius=90.0),  # Healthy
        Row(vin="VIN002", speed_kmh=-10.0, engine_temp_celsius=90.0),  # Anomaly: Negative speed
        Row(vin="VIN003", speed_kmh=350.0, engine_temp_celsius=90.0),  # Anomaly: Impossible speed
        Row(vin="VIN004", speed_kmh=60.0, engine_temp_celsius=140.0),  # Anomaly: Engine overheating
    ]
    df = spark.createDataFrame(mock_data)
    
    anomaly_df = detect_anomalies(df)
    results = {row["vin"]: row["is_anomaly"] for row in anomaly_df.collect()}
    
    # Assertions
    assert results["VIN001"] is False
    assert results["VIN002"] is True
    assert results["VIN003"] is True
    assert results["VIN004"] is True

def test_aggregate_telemetry_ignores_anomalies_and_calculates_correctly(spark):
    """Verifies that aggregations only apply to healthy data and math is correct."""
    mock_data = [
        Row(vin="VIN001", speed_kmh=100.0, engine_temp_celsius=90.0, is_anomaly=False),
        Row(vin="VIN001", speed_kmh=120.0, engine_temp_celsius=95.0, is_anomaly=False),
        Row(vin="VIN001", speed_kmh=300.0, engine_temp_celsius=150.0, is_anomaly=True), # Should be ignored
    ]
    df = spark.createDataFrame(mock_data)
    
    agg_df = aggregate_telemetry(df)
    result_row = agg_df.collect()[0]
    
    # Assert average speed is (100+120)/2 = 110.0 (The 300 should be ignored)
    assert result_row["avg_speed_kmh"] == 110.0
    # Assert max temp is 95.0 (The 150 should be ignored)
    assert result_row["max_engine_temp_celsius"] == 95.0