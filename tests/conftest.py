"""Tests that swap the analysis for a fake one need it to run inside the test process."""
import os

os.environ.setdefault("LEGACY_ISOLATED", "0")
