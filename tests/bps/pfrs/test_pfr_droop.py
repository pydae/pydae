# -*- coding: utf-8 -*-
"""Tests for ``pfrs/pfr_droop`` — P–f droop nested in a converter (``pv_pq_ss``).

The fixture ``pfrs/pfr_droop.hjson`` is one PV converter on a 20 kV line to a
vsource; a frequency deviation is applied by turning the source angle
``theta_ref_GRID`` at 2·pi·f_n·Δω rad/s. The droop measures it with the PLL of
the converter's bus.

- ``test_structure`` — PLL states at the converter bus, ``p_pfr_A`` algebraic,
  parameters and outputs; nothing PFR-related without a ``pfr`` entry.
- ``test_droop_and_dead_band`` — inside the dead band nothing changes; outside,
  the converter settles at p_s_ppc − (Δω − db)/R.
- ``test_limits`` — a large under-frequency is capped at Dp_max.
- ``test_lag`` — with T_pfr the response is a first-order lag of the droop.
- ``test_coi_without_bus`` — with no bus (plant level, no 'bus' key) the droop
  uses omega_coi and builds no PLL.
- ``test_pmu_frequency`` — ``freq: {type: "pmu"}``: no PLL; the droop stays in
  the DAE and reads the bus PMU input ``omega_pmu_PV``, written each step by
  the orchestrator; it ends where the PLL version does.

Run:
    uv run pytest tests/bps/pfrs/test_pfr_droop.py
"""
import json
import math
from pathlib import Path

import hjson
import numpy as np
import pytest

from tests.bps.ppcs.test_sppc import _construct, _model

pytestmark = pytest.mark.bps

FIXTURE = Path(__file__).parents[3] / "packages/pydae-bps/src/pydae/bps/pfrs/pfr_droop.hjson"
W_N = 2 * math.pi * 50.0


def _net(**pfr_overrides):
    with open(FIXTURE, encoding="utf-8") as f:
        net = json.loads(json.dumps(hjson.load(f)))
    net["pvs"][0]["pfr"].update(pfr_overrides)
    return net


def _frequency_run(model, d_omega, t_end=3.0, t_step=1.0, record=("p_s_A", "p_pfr_A", "omega_pll_PV")):
    """Grid frequency 1 + d_omega pu from t_step on (source angle ramp)."""
    model.Dt = 0.002
    log = {n: [] for n in ("t",) + tuple(record)}
    for t in np.arange(model.Dt, t_end + model.Dt / 2, model.Dt):
        theta = W_N * d_omega * (t - t_step) if t > t_step else 0.0
        model.run(t, {"theta_ref_GRID": theta})
        log["t"].append(t)
        for n in record:
            log[n].append(model.get_value(n))
    return {k: np.array(v) for k, v in log.items()}


def test_structure(tmp_path, monkeypatch):
    grid = _construct(_net(), "pfr_struct", tmp_path, monkeypatch)
    x = [str(v) for v in grid.dae["x"]]
    y = [str(v) for v in grid.dae["y_run"]]
    assert {"theta_pll_PV", "xi_pll_PV", "omega_pll_PV"} <= set(x)
    assert "p_pfr_A" in y and "x_pfr_A" not in x                    # T_pfr = 0: no state
    assert {"R_pfr_A", "db_pfr_A", "Dp_max_pfr_A", "Dp_min_pfr_A", "omega_ref_pfr_A"} <= set(grid.dae["params_dict"])
    assert {"p_pfr_A", "omega_pfr_A", "omega_pll_PV"} <= set(grid.dae["h_dict"])

    net = _net()
    del net["pvs"][0]["pfr"]
    grid = _construct(net, "pfr_none", tmp_path, monkeypatch)
    assert not [v for v in grid.dae["x"] if "pll" in str(v)]
    assert "p_pfr_A" not in [str(v) for v in grid.dae["y_run"]]


@pytest.mark.model
@pytest.mark.parametrize("d_omega, expected", [
    (0.0001, 0.5),                                  # 5 mHz: inside the 10 mHz dead band
    (0.004, 0.5 - (0.004 - 0.0002) / 0.05),         # +0.2 Hz: -0.076 pu
    (-0.004, 0.5 + (0.004 - 0.0002) / 0.05),        # -0.2 Hz: +0.076 pu
])
def test_droop_and_dead_band(tmp_path, monkeypatch, d_omega, expected):
    model = _model(_construct(_net(), f"pfr_droop_{int(d_omega * 1e4)}", tmp_path, monkeypatch))
    assert model.get_value("p_s_A") == pytest.approx(0.5, abs=1e-6)
    log = _frequency_run(model, d_omega, t_end=4.0)
    assert log["omega_pll_PV"][-1] == pytest.approx(1.0 + d_omega, abs=2e-5)
    assert log["p_s_A"][-1] == pytest.approx(expected, abs=1e-3)


@pytest.mark.model
def test_limits(tmp_path, monkeypatch):
    model = _model(_construct(_net(), "pfr_limits", tmp_path, monkeypatch))
    log = _frequency_run(model, -0.02)                               # -1 Hz: droop asks +0.38
    assert log["p_pfr_A"][-1] == pytest.approx(0.2, abs=1e-9)       # capped at Dp_max
    assert log["p_s_A"][-1] == pytest.approx(0.7, abs=1e-3)


@pytest.mark.model
def test_lag(tmp_path, monkeypatch):
    model = _model(_construct(_net(T_pfr=0.5), "pfr_lag", tmp_path, monkeypatch))
    log = _frequency_run(model, 0.004, t_end=4.0)
    final = -(0.004 - 0.0002) / 0.05
    t, p = log["t"], log["p_pfr_A"]
    p_at = p[np.argmin(abs(t - 1.5))]                                # one time constant after the step
    assert p_at == pytest.approx((1 - math.exp(-1)) * final, rel=0.06)   # PLL delay: a few %
    assert p[-1] == pytest.approx(final, rel=0.01)


def test_coi_without_bus():
    from pydae.bps.pfrs import add_pfr
    from pydae.core.builder import MathBackend

    backend = MathBackend(use_casadi=True)
    dae = {k: [] for k in ("f", "x", "g", "y_ini", "y_run")}
    dae.update({k: {} for k in ("params_dict", "xy_0_dict", "h_dict", "u_ini_dict", "u_run_dict")})
    p_pfr = add_pfr(dae, {"type": "pfr_droop", "R": 0.04}, "POI", backend)
    assert str(p_pfr) == "p_pfr_POI"
    assert str(dae["h_dict"]["omega_pfr_POI"]) == "omega_coi"
    assert dae["x"] == [] and dae["params_dict"]["R_pfr_POI"] == 0.04
    with pytest.raises(ValueError, match="Unknown pfr type"):
        add_pfr(dae, {"type": "nope"}, "POI", backend)


@pytest.mark.model
def test_pmu_frequency(tmp_path, monkeypatch):
    from pydae.bps.discrete import DiscreteOrchestrator

    pmu = {"type": "pmu", "dt": 0.002, "Tw": 0.05}
    grid = _construct(_net(freq=pmu), "pfr_pmu", tmp_path, monkeypatch)
    assert not [v for v in grid.dae["x"] if "pll" in str(v)]
    assert "p_pfr_A" in [str(v) for v in grid.dae["y_run"]]               # the law is still in the DAE
    assert grid.dae["u_run_dict"]["omega_pmu_PV"] == 1.0
    assert str(grid.dae["h_dict"]["omega_pfr_A"]) == "omega_pmu_PV"

    model = _model(grid)
    disc = DiscreteOrchestrator.from_model(model, modules=[])
    model.Dt = 0.002
    for t in np.arange(model.Dt, 4.0 + model.Dt / 2, model.Dt):
        disc.step(model, t)
        model.run(t, {"theta_ref_GRID": W_N * 0.004 * (t - 1.0) if t > 1.0 else 0.0},
                  method="trapezoidal")
    assert model.get_value("omega_pmu_PV") == pytest.approx(1.004, abs=1e-6)
    assert model.get_value("p_s_A") == pytest.approx(0.5 - (0.004 - 0.0002) / 0.05, abs=1e-3)
