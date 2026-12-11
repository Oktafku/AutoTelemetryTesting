"""
The ML component under test: estimates mass air flow (MAF, g/s) from engine RPM and
absolute load. A stand-in for any learned estimator that a vehicle function or a fleet
analytics service depends on, with a declared accuracy (REQ-ML-01, REQ-ML-02).
"""

import pyspark.sql.functions as F
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.sql import DataFrame

FEATURES = ["rpm", "load_pct"]
LABEL = "maf_gs"


def model_rows(df: DataFrame) -> DataFrame:
    """Rows the estimator applies to: combustion engine running, all inputs and label present."""
    return df.filter(
        F.col("powertrain").isin("ICE", "HEV")
        & (F.col("rpm") > 0)
        & F.col("load_pct").isNotNull()
        & F.col(LABEL).isNotNull()
    )


def train(df: DataFrame, seed: int = 7) -> PipelineModel:
    pipeline = Pipeline(
        stages=[
            VectorAssembler(inputCols=FEATURES, outputCol="features"),
            RandomForestRegressor(labelCol=LABEL, numTrees=20, maxDepth=8, seed=seed),
        ]
    )
    return pipeline.fit(model_rows(df))


def mae(model: PipelineModel, df: DataFrame) -> float:
    predictions = model.transform(model_rows(df))
    return RegressionEvaluator(labelCol=LABEL, metricName="mae").evaluate(predictions)
