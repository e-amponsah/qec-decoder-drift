"""
Shared test setup.

load_config() sets a project-wide noise model (cfg["noise"]["model"]); reset it to
the uniform model before every test so tests do not depend on run order.
Tests that need SI1000 set it explicitly.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _uniform_noise_model():
    from src.circuits.noise_model import set_default_noise_model
    set_default_noise_model("uniform")
    yield
    set_default_noise_model("uniform")
