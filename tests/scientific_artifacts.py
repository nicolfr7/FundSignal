"""Explicit requirements for tests that use unpublished scientific inputs."""

import os
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PREPROCESSING = "artifacts/preprocessing/run_config.json"
FROZEN_MANIFEST = "artifacts/calibration/frozen_decisions.json"


def requires_scientific_artifacts(*paths):
    """Skip public runs with absent prerequisites, or require them in strict runs."""
    missing = [path for path in paths if not (ROOT / path).exists()]
    if not missing or os.environ.get("FUNDSIGNAL_REQUIRE_SCIENTIFIC_ARTIFACTS") == "1":
        return lambda test: test
    return unittest.skip("Private scientific artifacts unavailable: " + ", ".join(missing))
