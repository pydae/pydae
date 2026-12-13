# -*- coding: utf-8 -*-
"""Tests for ``sis/si_rocof`` — synthetic inertia Δp_h = −2·H·RoCoF_pu nested in ``pv_pq_ss``.

The fixture is ``pfrs/pfr_droop.hjson`` with the ``pfr`` replaced by an ``si``
(one PV converter on a 20 kV line to a vsource); frequency changes are applied
by turning the source angle ``theta_ref_GRID``.

- ``test_structure`` — RoCoF from the bus PMU input, ``p_si_A`` algebraic,
  parameters (dead band stored in pu/s) and outputs; no state without a lag.
- ``test_law`` — sign, gain 2H/f_n, dead band on the excess only, limits.
- ``test_shares_the_pmu_with_pfr`` — a pfr and an si on one bus use one PMU;
  conflicting PMU settings raise; a missing bus or a non-PMU source raises.
- ``test_ramp`` — a −0.5 Hz/s ramp gives +0.1 pu with H = 5 s once the RoCoF
  window has filled, and nothing once the ramp ends.

Run:
    uv run pytest tests/bps/sis/test_si_rocof.py
"""
import math

import casadi as ca
import numpy as np
import pytest

from tests.bps.pfrs.test_pfr_droop import _net as _pfr_net
from tests.bps.ppcs.test_sppc import _construct, _model

pytestmark = pytest.mark.bps

PMU = {"type": "pmu", "dt": 0.002, "Tw": 0.05, "Tw_rocof": 0.04}
SI = {"type": "si_rocof", "H": 5.0, "db": 0.05, "Dp_max": 0.2, "Dp_min": -0.2, "freq": PMU}


def _net(**si_overrides):
    net = _pfr_net()
    del net["pvs"][0]["pfr"]
    net["pvs"][0]["si"] = {**SI, **si_overrides}
    return net


def _dae():
    from pydae.core.builder import MathBackend
    backend = MathBackend(use_casadi=True)
    dae = {k: [] for k in ("f", "x", "g", "y_ini", "y_run")}
    dae.update({k: {} for k in ("params_dict", "xy_0_dict", "h_dict", "u_ini_dict", "u_run_dict")})
    dae["y_ini"] += [backend.symbols("V_POI")]
    return dae, backend


def test_structure(tmp_path, monkeypatch):
    grid = _construct(_net(), "si_struct", tmp_path, monkeypatch)
    assert "p_si_A" in [str(v) for v in grid.dae["y_run"]]
    assert not [v for v in grid.dae["x"] if "si" in str(v) or "pll" in str(v)]     # no lag, no PLL
    assert grid.dae["u_run_dict"]["rocof_pmu_PV"] == 0.0
    params = grid.dae["params_dict"]
    assert params["H_si_A"] == 5.0 and params["db_si_A"] == pytest.approx(0.05 / 50.0)
    assert {"p_si_A", "rocof_si_A"} <= set(grid.dae["h_dict"])
    assert str(grid.dae["h_dict"]["rocof_si_A"]) == "rocof_pmu_PV"

    grid = _construct(_net(T_si=0.02), "si_lag", tmp_path, monkeypatch)
    assert "x_si_A" in [str(v) for v in grid.dae["x"]] and grid.dae["params_dict"]["T_si_A"] == 0.02


@pytest.mark.parametrize("rocof, expected", [
    (-0.03, 0.0),                                   # inside the 0.05 Hz/s dead band
    (-0.5, -2 * 5.0 * (-(0.5 - 0.05) / 50.0)),      # falling frequency: inject, on the excess only
    (0.5, -2 * 5.0 * ((0.5 - 0.05) / 50.0)),        # rising: absorb
    (-5.0, 0.2),                                    # capped at Dp_max
    (5.0, -0.2),                                    # capped at Dp_min
])
def test_law(rocof, expected):
    from pydae.bps.sis import add_si

    dae, backend = _dae()
    p = add_si(dae, {**SI, "bus": "POI"}, "A", backend)
    names = ["rocof_pmu_POI", "p_si_A", *dae["params_dict"]]
    f = ca.Function("p", [backend.symbols(n) for n in names], [dae["g"][-1] + p])   # g = sat(...) - p
    assert float(f(rocof, 0.0, *dae["params_dict"].values())) == pytest.approx(expected, abs=1e-12)


def test_shares_the_pmu_with_pfr():
    from pydae.bps.pfrs import add_pfr
    from pydae.bps.sis import add_si

    dae, backend = _dae()
    add_pfr(dae, {"type": "pfr_droop", "bus": "POI", "freq": PMU}, "A", backend)
    add_si(dae, {**SI, "bus": "POI", "freq": {}}, "A", backend)          # no settings: reuse it
    assert len(dae["discrete"]["measurements"]) == 1
    with pytest.raises(ValueError, match="one PMU per bus"):
        add_si(dae, {**SI, "bus": "POI", "freq": {"type": "pmu", "Tw_rocof": 0.02}}, "B", backend)
    with pytest.raises(ValueError, match="give the 'bus'"):
        add_si(dae, {"type": "si_rocof"}, "C", backend)
    with pytest.raises(ValueError, match="from a PMU"):
        add_si(dae, {"type": "si_rocof", "bus": "POI", "freq": {"type": "pll"}}, "C", backend)
    with pytest.raises(ValueError, match="Unknown si type"):
        add_si(dae, {"type": "nope", "bus": "POI"}, "C", backend)


@pytest.mark.model
def test_ramp(tmp_path, monkeypatch):
    from pydae.bps.discrete import DiscreteOrchestrator

    model = _model(_construct(_net(db=0.0), "si_ramp", tmp_path, monkeypatch))
    disc = DiscreteOrchestrator.from_model(model, modules=[])
    model.Dt = 0.002
    W_N, theta, log = 2 * math.pi * 50.0, 0.0, []
    for t in np.arange(model.Dt, 3.0 + model.Dt / 2, model.Dt):
        disc.step(model, t)
        f_dev = -0.5 * (min(max(t - model.Dt / 2, 1.0), 2.0) - 1.0)         # 50 -> 49.5 Hz, then held
        theta += W_N / 50.0 * f_dev * model.Dt
        model.run(t, {"theta_ref_GRID": theta}, method="trapezoidal")
        log.append((t, model.get_value("p_si_A"), model.get_value("p_s_A")))
    t, p_si, p_s = np.array(log).T
    during = (t > 1.2) & (t < 2.0)
    assert p_si[during] == pytest.approx(0.1, abs=2e-3)                  # -2·5·(-0.5/50)
    assert p_s[during] == pytest.approx(0.6, abs=3e-3)
    assert p_si[t > 2.3] == pytest.approx(0.0, abs=2e-3)                  # ramp over: no inertia power


def _bess_net(**si_overrides):
    """The same network with a bess_pq_ss (name A) at the PV bus instead of the PV."""
    from tests.bps.vscs.test_vscs import _bess_params

    net = _pfr_net()
    pv = net.pop("pvs")[0]
    bess = _bess_params(with_filter=False)
    bess.update(name="A", bus=pv["bus"], si={**SI, **si_overrides})
    net["vscs"] = [bess]
    return net


def test_nested_in_bess(tmp_path, monkeypatch):
    grid = _construct(_bess_net(), "si_bess", tmp_path, monkeypatch)
    assert "p_si_A" in [str(v) for v in grid.dae["y_run"]]
    assert str(grid.dae["h_dict"]["rocof_si_A"]) == f"rocof_pmu_{_pfr_net()['pvs'][0]['bus']}"


@pytest.mark.model
def test_ramp_bess(tmp_path, monkeypatch):
    """A −0.5 Hz/s ramp: the BESS injects +0.1 pu (H = 5 s) through its P filter."""
    from pydae.bps.discrete import DiscreteOrchestrator

    grid = _construct(_bess_net(db=0.0), "si_bess_ramp", tmp_path, monkeypatch)
    from pydae.core.builder import CasadiBuilder, CasadiModel
    model = CasadiModel(CasadiBuilder(grid.sys_dict).build())
    model.ini({"soc_frz_A": 1.0}, xy_0=grid.dae["xy_0_dict"])     # SOC frozen: a steady state exists
    disc = DiscreteOrchestrator.from_model(model, modules=[])
    model.Dt = 0.002
    W_N, theta, log = 2 * math.pi * 50.0, 0.0, []
    for t in np.arange(model.Dt, 3.0 + model.Dt / 2, model.Dt):
        disc.step(model, t)
        f_dev = -0.5 * (min(max(t - model.Dt / 2, 1.0), 2.0) - 1.0)
        theta += W_N / 50.0 * f_dev * model.Dt
        model.run(t, {"theta_ref_GRID": theta}, method="trapezoidal")
        log.append((t, model.get_value("p_si_A"), model.get_value("p_s_A")))
    t, p_si, p_s = np.array(log).T
    during = (t > 1.5) & (t < 2.0)
    p_0 = p_s[t < 1.0][-1]
    assert p_si[during] == pytest.approx(0.1, abs=2e-3)
    assert p_s[during] - p_0 == pytest.approx(0.1, abs=5e-3)          # after the 0.1 s P filter
    assert p_s[t > 2.6] - p_0 == pytest.approx(0.0, abs=5e-3)
