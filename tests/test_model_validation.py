import pytest
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql.types import DoubleType, StructField, StructType

from src.etl import load_raw_data, transform_silver
from tools.data_generator import generate_telemetry_data

FEATURES = ["speed_kmh", "engine_temp_celsius"]
MIN_ACCURACY = 0.80
MIN_ANOMALY_RECALL = 0.80

def _assemble(df):
    return VectorAssembler(inputCols=FEATURES, outputCol="features").transform(df)


@pytest.fixture(scope="module")
def ml_data(spark):
    """
    The hand-labelled golden dataset (18 records: 10 normal, 8 anomalies incl. edge values).
    Small on purpose: it is a regression check on known cases, not a statistical benchmark.
    """
    schema = StructType(
        [
            StructField("speed_kmh", DoubleType(), True),
            StructField("engine_temp_celsius", DoubleType(), True),
            StructField("is_anomaly", DoubleType(), True),
        ]
    )
    df = spark.read.schema(schema).json("tests/fixtures/golden_dataset.json")
    return _assemble(df).withColumnRenamed("is_anomaly", "label")


@pytest.fixture(scope="module")
def production_model(spark, tmp_path_factory):
    """
    Stands in for the model a registry would serve: a decision tree trained on generated
    telemetry, labelled by the silver-layer rules. It is trained here (seconds on local Spark)
    rather than loaded from disk, because loading saved Spark models fails on some local Java
    setups. Training data never includes the golden dataset.
    """
    path = str(tmp_path_factory.mktemp("train") / "train.json")
    generate_telemetry_data(5_000, path, seed=7)
    silver = transform_silver(load_raw_data(spark, path))
    train = _assemble(silver.withColumn("label", silver["is_anomaly"].cast("double")))
    return DecisionTreeClassifier(maxDepth=4, seed=7).fit(train)


def _metric(predictions, name, **kwargs):
    evaluator = MulticlassClassificationEvaluator(labelCol="label", metricName=name, **kwargs)
    return evaluator.evaluate(predictions)


def test_production_model_inference_accuracy(ml_data, production_model):
    """The model must keep at least 80 % accuracy on the golden dataset."""
    predictions = production_model.transform(ml_data)

    assert "prediction" in predictions.columns, "Model failed to output a 'prediction' column"

    accuracy = _metric(predictions, "accuracy")
    assert accuracy >= MIN_ACCURACY, f"Model accuracy degraded! Current accuracy: {accuracy:.2f}"


def test_production_model_catches_anomalies(ml_data, production_model):
    """Accuracy alone hides missed anomalies; recall on the anomaly class is checked separately."""
    predictions = production_model.transform(ml_data)

    recall = _metric(predictions, "recallByLabel", metricLabel=1.0)
    assert recall >= MIN_ANOMALY_RECALL, f"Model misses anomalies! Recall: {recall:.2f}"
