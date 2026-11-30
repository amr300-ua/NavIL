"""Permite ejecutar `pytest src/il_policy/test` sin haber hecho colcon build
(il_policy e il_data se importan desde src/)."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'il_data')))
