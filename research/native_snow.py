"""Instrument upstream's unmodified catchment test; not an operational simulation."""
import os
import json
import numpy as np
import pytest
from lisflood.hydrological_modules.snow import snow

original = snow.dynamic
stats = dict(steps=0, cell_steps=0, trigger_cell_steps=0, residual_cell_steps=0,
             max_abs_residual_mm=0.0, max_terminal_snow_mm=0.0, residual_sum_mm=0.0)

def observed(self):
    before = np.stack([np.asarray(s).copy() for s in self.var.SnowCoverS])
    # Account for the two upstream-zone internal transfers before the terminal zone.
    terminal = before[2] + np.maximum(before[1] + np.maximum(before[0]-2000.,0.)*.01-2000.,0.)*.01
    original(self)
    after = np.stack([np.asarray(s) for s in self.var.SnowCoverS])
    residual = before.mean(axis=0) + np.asarray(self.var.Snow) - after.mean(axis=0) - np.asarray(self.var.SnowMelt)
    stats["steps"] += 1
    stats["cell_steps"] += int(residual.size)
    stats["trigger_cell_steps"] += int(np.count_nonzero(terminal>2000.))
    stats["residual_cell_steps"] += int(np.count_nonzero(np.abs(residual)>1e-7))
    stats["max_abs_residual_mm"] = max(stats["max_abs_residual_mm"],float(np.max(np.abs(residual))))
    stats["max_terminal_snow_mm"] = max(stats["max_terminal_snow_mm"],float(np.max(terminal)))
    stats["residual_sum_mm"] += float(residual.sum())

snow.dynamic = observed
try:
    result = pytest.main(["-q","-s","tests/test_results.py::TestCatch::test_output_6h"])
finally:
    print("NATIVE_SNOW_STATS",json.dumps(stats,sort_keys=True),flush=True)
    with open(os.environ["SNOW_STATS"],"w") as f:
        json.dump(stats,f,indent=2)
raise SystemExit(result)
