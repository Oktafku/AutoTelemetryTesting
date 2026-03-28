import pytest
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler


@pytest.fixture(scope="module")
def ml_data(spark):
    mock_data = [
        {"speed_kmh": 100.0, "engine_temp_celsius": 90.0, "is_anomaly": False},
        {"speed_kmh": 120.0, "engine_temp_celsius": 95.0, "is_anomaly": False},
        {"speed_kmh": 300.0, "engine_temp_celsius": 150.0, "is_anomaly": True},
    ]
    df = spark.createDataFrame(mock_data)
    assembler = VectorAssembler(
        inputCols=["speed_kmh", "engine_temp_celsius"], outputCol="features"
    )
    transformed_df = assembler.transform(df)
    return transformed_df.withColumn(
        "label", transformed_df["is_anomaly"].cast("double")
    )  # Ensure label is of type double


def test_ml_model_accuracy(ml_data):
    """Verifies that the ML model has an accuracy above a certain threshold."""
    train_data, test_data = ml_data.randomSplit([0.8, 0.2], seed=42)
    lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=10)
    lr_model = lr.fit(train_data)

    predictions = lr_model.transform(test_data)
    evaluator = MulticlassClassificationEvaluator(labelCol="label")
    accuracy = evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"})

    assert accuracy > 0.5, f"ML Model Accuracy too low: {accuracy:.2f}"
