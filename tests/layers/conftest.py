import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
for folder in ("spark_jobs", "scripts/layers"):
    sys.path.insert(0, str(REPO / folder))
