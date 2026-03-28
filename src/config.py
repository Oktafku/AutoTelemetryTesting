from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

TELEMETRY_DATA_PATH = str(PROJECT_ROOT / "data" / "telemetry_data.json")

LOG_DISPLAY_ROWS = 5
LOG_TRUNCATE_LENGTH = 20
