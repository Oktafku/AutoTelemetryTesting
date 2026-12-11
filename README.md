# Vehicle telemetry validation with requirement-traced evidence

A PySpark pipeline and test suite that checks real vehicle telemetry against written requirements and produces a
dated evidence report: requirement, check, threshold, measured value, pass or fail, ranked by risk.

The data is a public subset of the [Vehicle Energy Dataset](https://github.com/gsoh/VED) (OBD-II logs from cars
in Ann Arbor, Michigan, 2017-2018, Apache-2.0). See [`datasets/ved_sample/NOTICE.md`](datasets/ved_sample/NOTICE.md).

## What it shows

The question behind it: after a model or a data pipeline is released, how do you show that it still meets what
you declared, and that the data feeding it is still sound? Detecting drift is the easy part; open-source tools do
it. The harder part is tying each check to a requirement with a reason for its threshold, and producing evidence
someone else can audit.

- **Requirements with reasons.** [`requirements/telemetry_requirements.csv`](requirements/telemetry_requirements.csv)
  holds 11 requirements. Each has a metric, a threshold, the reason for that threshold (most come from what the
  real reference weeks show) and a risk score: impact × likelihood × change, each 1-3.
- **Checks for real telemetry faults** ([`src/checks.py`](src/checks.py)): physical range, impossible speed
  jumps, a frozen RPM signal, sampling gaps, missing signals. Flagged records go to quarantine instead of being
  dropped silently.
- **Drift and model monitoring**: per-feature PSI against the reference week ([`src/drift.py`](src/drift.py)), a
  per-vehicle speed-scale fingerprint, and the declared accuracy of a small ML component (a mass-air-flow
  estimator, [`src/maf_model.py`](src/maf_model.py)) checked before release and on field data.
- **Evidence report** ([`src/evidence.py`](src/evidence.py)): JSON and Markdown, with generation time, git commit,
  a hash of the requirements file, both data windows and the quarantine count. Exit code 1 if any requirement
  fails, so CI can gate on it.

## Findings from the real data

These shaped the requirements; they are the part a generic template would get wrong.

| Observation | Consequence |
|---|---|
| RPM is 0 for minutes while some cars move | Almost all of it is hybrids and plug-in hybrids driving with the engine off. A naive stuck-sensor check flags every hybrid; RPM 0 is excluded |
| RPM is missing for 2-8 % of records | All of it comes from the PHEV/EV in the sample. Completeness is required for ICE and HEV only |
| Outside air temperature has PSI 5-8 between weeks | It follows the season. A drift alarm on it would fire every week, so it is not a monitored model input |
| 0.15-0.37 % of samples show a speed step over 10 km/h at more than 40 km/h per s | Most likely logger timing. The requirement allows up to 0.5 % and ignores smaller steps (1 km/h resolution over 100 ms already gives 10 km/h per s) |
| Speed, RPM and load PSI stay under 0.06 even from November to July | The inputs of the estimator are stable across seasons in this fleet |

And from the injected faults:

| Fault (`--fault`) | Caught by | Not caught by |
|---|---|---|
| `stuck-rpm`: RPM freezes on three long trips | REQ-DQ-06 stuck sensor | Drift (RPM PSI stays at 0.01) |
| `speed-mph`: part of the fleet reports mph after an update | REQ-MON-02 per-vehicle speed per RPM | Fleet-level PSI on speed (0.07, under 0.2) |
| `load-scaled`: absolute load reported × 0.7 | REQ-MON-01 drift on load (PSI 0.73) | The accuracy check: estimator MAE does not move |

The last two rows are the point of the exercise: one check type is not enough, and which check catches what has to
be shown, not assumed.

## Run it

Requires Python 3.11, Java 17 or 21 (for Spark) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync

# Evidence report: reference week 2017-11-01, current week 2017-11-08
uv run telemetry-evidence                    # writes reports/evidence-ved_171108_week.{md,json}
uv run telemetry-evidence --fault speed-mph  # same week with a simulated unit change
uv run telemetry-evidence --current datasets/ved_sample/ved_180718_week.csv.gz   # July

# Tests (unit tests for each check, end-to-end report with each fault)
uv run pytest tests/ -m "not performance"

# Original synthetic medallion pipeline (bronze/silver/gold Delta tables) and its benchmark
uv run telemetry-validate
uv run pytest tests/test_performance.py -m performance
```

Tests that verify a requirement carry its ID: `@pytest.mark.req("REQ-DQ-06")`.

## Limits

- The MAF estimator uses RPM and load only, without engine displacement, so its error is large (MAE about
  4.5 g/s). It is a stand-in for a learned component with a declared accuracy, not a good MAF model.
- Thresholds come from three weeks of 30 vehicles. On a real programme they would come from the system
  requirements and a longer baseline.
- The plausibility limits (speed 0-250 km/h, RPM 0-8000, absolute load 0-300 %) are proposals for passenger cars.

## Layout

```
requirements/   telemetry_requirements.csv (the requirements and thresholds)
src/            ved.py (loader), checks.py, drift.py, maf_model.py, evidence.py; etl.py + main.py (synthetic pipeline)
tools/          faults.py (fault injection), build_ved_sample.py, data_generator.py (synthetic data)
datasets/       ved_sample/ (VED subset, NOTICE.md)
tests/          one file per module; test_evidence.py runs the report end to end
```
