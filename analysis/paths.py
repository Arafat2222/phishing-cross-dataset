"""Where the analysis scripts read and write.

RUNS_DIR  outputs of the three notebooks (default: <repo>/runs)
DATA_DIR  raw datasets, only needed by extra_analyses.py (default: <repo>/data)
OUT_DIR   generated tables (default: <repo>/outputs)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("RUNS_DIR", REPO / "runs"))
DATA_DIR = Path(os.environ.get("DATA_DIR", REPO / "data"))
OUT_DIR = Path(os.environ.get("OUT_DIR", REPO / "outputs"))
MAIN, EXT, REV, EXTRA = RUNS / "main", RUNS / "external", RUNS / "reverse", RUNS / "extra"
