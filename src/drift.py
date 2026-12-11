"""
Data drift check: compares a current window of telemetry with a reference window.

Metric: Population Stability Index (PSI) per numeric feature.
- Bin edges come from reference-window quantiles, so each reference bin holds about the same share.
- PSI = sum((cur% - ref%) * ln(cur% / ref%)) over the bins.
- Empty bins get a small floor so the log stays finite.

Threshold: 0.2 by default. It is a common rule of thumb from credit-scorecard monitoring
(< 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift), not a law of nature: set it per
feature from the risk of a missed shift versus the cost of a false alarm.

Sample size matters: with 10 bins and about 100 rows per window, PSI from pure sampling noise
alone can pass 0.2. Windows below MIN_WINDOW_ROWS get a warning that the result is unreliable.
"""

import logging
import math
from dataclasses import dataclass

import pyspark.sql.functions as F
from pyspark.ml.feature import Bucketizer
from pyspark.sql import DataFrame

logger = logging.getLogger(__name__)

DEFAULT_PSI_THRESHOLD = 0.2
DEFAULT_BINS = 10
MIN_WINDOW_ROWS = 1_000
_EMPTY_BIN_FLOOR = 1e-4


@dataclass(frozen=True)
class DriftResult:
    column: str
    psi: float
    threshold: float

    @property
    def drifted(self) -> bool:
        return self.psi > self.threshold


def _bin_shares(df: DataFrame, column: str, splits: list[float]) -> list[float]:
    bucketizer = Bucketizer(
        splits=splits, inputCol=column, outputCol="_bin", handleInvalid="skip"
    )
    counts = dict(
        bucketizer.transform(df.select(column).dropna()).groupBy("_bin").count().collect()
    )
    total = sum(counts.values())
    if total == 0:
        raise ValueError(f"No non-null values in column '{column}'")
    return [max(counts.get(float(i), 0) / total, _EMPTY_BIN_FLOOR) for i in range(len(splits) - 1)]


def population_stability_index(
    reference: DataFrame, current: DataFrame, column: str, bins: int = DEFAULT_BINS
) -> float:
    """PSI of `column` in `current` against `reference`, with quantile bins from `reference`."""
    probabilities = [i / bins for i in range(1, bins)]
    inner_edges = sorted(set(reference.approxQuantile(column, probabilities, 0.001)))
    splits = [-math.inf, *inner_edges, math.inf]

    ref_shares = _bin_shares(reference, column, splits)
    cur_shares = _bin_shares(current, column, splits)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_shares, cur_shares))


def detect_drift(
    reference: DataFrame,
    current: DataFrame,
    columns: list[str],
    threshold: float = DEFAULT_PSI_THRESHOLD,
) -> list[DriftResult]:
    """Runs the PSI check on each column and logs a warning for each drifted one."""
    for name, df in (("reference", reference), ("current", current)):
        rows = df.count()
        if rows < MIN_WINDOW_ROWS:
            logger.warning(
                f"Drift check: {name} window has {rows} rows (< {MIN_WINDOW_ROWS}); "
                "PSI is dominated by sampling noise at this size"
            )

    results = []
    for column in columns:
        psi = population_stability_index(reference, current, column)
        result = DriftResult(column, psi, threshold)
        level = logging.WARNING if result.drifted else logging.INFO
        logger.log(level, f"Drift check {column}: PSI={result.psi:.3f} (threshold {threshold})")
        results.append(result)
    return results


def split_by_time(df: DataFrame, timestamp_col: str = "timestamp") -> tuple[DataFrame, DataFrame]:
    """Splits a batch at its median timestamp into (older reference, newer current) windows."""
    ts = F.to_timestamp(F.col(timestamp_col))
    median = df.select(F.percentile_approx(ts, 0.5).alias("m")).first()["m"]
    return df.filter(ts < F.lit(median)), df.filter(ts >= F.lit(median))
