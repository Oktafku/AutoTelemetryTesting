from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import Row

from src.etl import transform_gold, transform_silver


def test_transform_silver_cleans_and_deduplicates(spark):
    """Verifies that silver transformation drops nulls, duplicates, and casts types."""
    # Create mock data with intentional nulls and duplicates
    mock_data = [
        Row(
            vin="VIN001",
            timestamp="2026-03-24T10:00:00",
            speed_kmh=60.0,
            engine_temp_celsius=90.0,
            gps_location="52.2297, 21.0122",
        ),
        Row(
            vin="VIN001",
            timestamp="2026-03-24T10:00:00",
            speed_kmh=60.0,
            engine_temp_celsius=90.0,
            gps_location="52.2297, 21.0122",
        ),  # Duplicate
        Row(
            vin=None,
            timestamp="2026-03-24T10:01:00",
            speed_kmh=65.0,
            engine_temp_celsius=90.0,
            gps_location="52.2297, 21.0122",
        ),  # Null VIN
        Row(
            vin="VIN002",
            timestamp=None,
            speed_kmh=70.0,
            engine_temp_celsius=90.0,
            gps_location="52.2297, 21.0122",
        ),  # Null Timestamp
    ]
    df = spark.createDataFrame(mock_data)

    silver_df = transform_silver(df)

    # Assert we only have 1 row left (deduplicated and nulls dropped)
    assert silver_df.count() == 1
    assert silver_df.collect()[0]["vin"] == "VIN001"
    # Check if processing timestamp was added
    assert "processed_at" in silver_df.columns


def test_transform_silver_flags_anomalies(spark):
    """Verifies that the silver transformation correctly flags sensor anomalies."""
    mock_data = [
        Row(
            vin="VIN001",
            timestamp="2026-03-24T10:00:00",
            speed_kmh=120.0,
            engine_temp_celsius=90.0,
            gps_location="52.2297, 21.0122",
        ),  # Healthy
        Row(
            vin="VIN002",
            timestamp="2026-03-24T10:00:01",
            speed_kmh=-10.0,
            engine_temp_celsius=90.0,
            gps_location="52.2297, 21.0122",
        ),  # Anomaly: Negative speed
        Row(
            vin="VIN003",
            timestamp="2026-03-24T10:00:02",
            speed_kmh=350.0,
            engine_temp_celsius=90.0,
            gps_location="52.2297, 21.0122",
        ),  # Anomaly: Impossible speed
        Row(
            vin="VIN004",
            timestamp="2026-03-24T10:00:03",
            speed_kmh=60.0,
            engine_temp_celsius=140.0,
            gps_location="52.2297, 21.0122",
        ),  # Anomaly: Engine overheating
    ]
    df = spark.createDataFrame(mock_data)

    silver_df = transform_silver(df)
    results = {row["vin"]: row["is_anomaly"] for row in silver_df.collect()}

    # Assertions
    assert results["VIN001"] is False
    assert results["VIN002"] is True
    assert results["VIN003"] is True
    assert results["VIN004"] is True


def test_transform_gold_calculates_correct_aggregations(spark):
    """Verifies that gold aggregations only apply to healthy data and math is correct."""
    mock_data = [
        Row(
            vin="VIN001",
            timestamp="2026-03-24T10:00:00",
            speed_kmh=100.0,
            engine_temp_celsius=90.0,
            is_anomaly=False,
            gps_location="52.2297, 21.0122",
        ),
        Row(
            vin="VIN001",
            timestamp="2026-03-24T10:00:01",
            speed_kmh=120.0,
            engine_temp_celsius=95.0,
            is_anomaly=False,
            gps_location="52.2297, 21.0122",
        ),
        Row(
            vin="VIN001",
            timestamp="2026-03-24T10:00:02",
            speed_kmh=300.0,
            engine_temp_celsius=150.0,
            is_anomaly=True,
            gps_location="52.2297, 21.0122",
        ),  # Should be ignored
    ]
    df = spark.createDataFrame(mock_data)

    gold_df = transform_gold(df)
    result_row = gold_df.collect()[0]

    # Assert average speed is (100+120)/2 = 110.0
    assert result_row["avg_speed_kmh"] == 110.0
    # Assert max temp is 95.0
    assert result_row["max_engine_temp_celsius"] == 95.0
    # Assert record count is 2 (excluding anomaly)
    assert result_row["record_count"] == 2


def test_ml_model_training_and_validation(spark):
    """Verifies that ML model training and validation are performed correctly."""
    mock_data = [
        Row(
            vin="VIN001",
            timestamp="2026-03-24T10:00:00",
            speed_kmh=100.0,
            engine_temp_celsius=90.0,
            is_anomaly=False,
            gps_location="52.2297, 21.0122",
        ),
        Row(
            vin="VIN001",
            timestamp="2026-03-24T10:00:01",
            speed_kmh=120.0,
            engine_temp_celsius=95.0,
            is_anomaly=False,
            gps_location="52.2297, 21.0122",
        ),
        Row(
            vin="VIN001",
            timestamp="2026-03-24T10:00:02",
            speed_kmh=300.0,
            engine_temp_celsius=150.0,
            is_anomaly=True,
            gps_location="52.2297, 21.0122",
        ),
    ]
    df = spark.createDataFrame(mock_data)

    silver_df = transform_silver(df)
    ml_df = silver_df.selectExpr(
        "speed_kmh as feature1",
        "engine_temp_celsius as feature2",
        "cast(cast(is_anomaly as int) as double) as label",  # Ensure label is of type double
    )

    assembler = VectorAssembler(inputCols=["feature1", "feature2"], outputCol="features")
    assembled_df = assembler.transform(ml_df)

    lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=10)

    lr_model = lr.fit(assembled_df)
    predictions = lr_model.transform(assembled_df)

    evaluator = MulticlassClassificationEvaluator(labelCol="label")
    accuracy = evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"})

    assert accuracy > 0.5, f"ML Model Accuracy too low: {accuracy:.2f}"
