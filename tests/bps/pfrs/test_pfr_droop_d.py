# -*- coding: utf-8 -*-
"""Tests for ``pfrs/pfr_droop_d`` — the sampled ``pfr_droop`` run by DiscreteOrchestrator.

- ``test_structure`` — PLL kept in the DAE; ``p_pfr_A`` is an input, not an
  algebraic; declared under ``sys_dict['discrete']['pfrs']`` and found by the
  orchestrator; Ts and R checked at build.
- ``test_sample_arithmetic`` — (no compiler) bumpless start, dead band, droop,
  limits, and samples every Ts.
- ``test_lag_is_exact_zoh`` — (no compiler) the lag is the exact sampled
  first-order response.
- ``test_families_step_before_parents`` — pfrs/qvs are stepped before a PPC
  whatever order they were declared in.
- ``test_matches_continuous`` — same converter, same frequency step: the sampled
  droop ends where ``pfr_droop`` does.

Run:
    uv run pytest tests/bps/pfrs/test_pfr_droop_d.py
"""
import math

import numpy as np
import pytest

from tests.bps.pfrs.test_pfr_droop import _frequency_run, _net
from tests.bps.ppcs.test_sppc import _construct, _model

pytestmark = pytest.mark.bps


def _entry(**overrides):
    from pydae.bps.pfrs.pfr_droop_d import _PARAMS
    entry = {"type": "pfr_droop_d", "name": "A", **_PARAMS,
             "Ts": 0.1, "R": 0.05, "db": 0.0002, "Dp_max": 0.2, "Dp_min": -0.2}
    entry.update(overrides)
    return entry


class FakeModel:
    """Frequency set by the test; records what the controller writes."""

    def __init__(self, omega=1.0):
        self.v = {"omega_pfr_A": omega, "p_pfr_A": 0.0}

    def get_value(self, name):
        return self.v[name]

    def set_value(self, name, value):
        self.v[name] = value


def test_structure(tmp_path, monkeypatch):
    from pydae.bps.discrete import DiscreteOrchestrator
    from pydae.bps.pfrs.pfr_droop_d import PfrDroopD

    grid = _construct(_net(type="pfr_droop_d", Ts=0.05), "pfr_d_struct", tmp_path, monkeypatch)
    x = [str(v) for v in grid.dae["x"]]
    y = [str(v) for v in grid.dae["y_run"]]
    assert {"theta_pll_PV", "xi_pll_PV", "omega_pll_PV"} <= set(x)       # measurement stays
    assert "p_pfr_A" not in y and grid.dae["u_run_dict"]["p_pfr_A"] == 0.0
    assert not [p for p in grid.dae["params_dict"] if "pfr" in p]       # settings, not parameters
    assert {"p_pfr_A", "omega_pfr_A"} <= set(grid.dae["h_dict"])
    (entry,) = grid.sys_dict["discrete"]["pfrs"]
    assert entry["type"] == "pfr_droop_d" and entry["Ts"] == 0.05

    class _M:
        sys_dict = grid.sys_dict
    disc = DiscreteOrchestrator.from_model(_M(), modules=[])
    assert isinstance(disc.families["pfrs"].devices[0], PfrDroopD)

    for bad in ({"Ts": 0.0}, {"R": 0.0}):
        with pytest.raises(ValueError, match="must be positive"):
            _construct(_net(type="pfr_droop_d", **bad), "pfr_d_bad", tmp_path, monkeypatch)


def test_sample_arithmetic():
    from pydae.bps.pfrs.pfr_droop_d import PfrDroopD

    model = FakeModel(omega=1.0001)                       # inside the 10 mHz dead band
    pfr = PfrDroopD(_entry())
    pfr.step(model, 0.0)
    assert model.v["p_pfr_A"] == 0.0

    model.v["omega_pfr_A"] = 1.004                        # +0.2 Hz
    assert pfr.step(model, 0.05)["sampled"] == 0.0        # not due: held
    assert model.v["p_pfr_A"] == 0.0
    assert pfr.step(model, 0.1)["sampled"] == 1.0
    assert model.v["p_pfr_A"] == pytest.approx(-(0.004 - 0.0002) / 0.05)

    model.v["omega_pfr_A"] = 0.98                         # -1 Hz: droop asks +0.396
    pfr.step(model, 0.2)
    assert model.v["p_pfr_A"] == 0.2                      # capped at Dp_max
    assert pfr.report["x"] == pytest.approx((0.02 - 0.0002) / 0.05)

    pfr.step(model, 5.0)                                  # long gap: one sample, then Ts on
    assert pfr.t_next_sample == pytest.approx(5.1)


def test_lag_is_exact_zoh():
    from pydae.bps.pfrs.pfr_droop_d import PfrDroopD

    model = FakeModel()
    pfr = PfrDroopD(_entry(T_pfr=0.5, db=0.0, Dp_max=1.0, Dp_min=-1.0))
    pfr.step(model, 0.0)                                  # bumpless start at 0
    model.v["omega_pfr_A"] = 1.002                        # final: -0.04
    for k in range(1, 6):
        pfr.step(model, 0.1 * k)
    assert model.v["p_pfr_A"] == pytest.approx(-0.04 * (1 - math.exp(-0.5 / 0.5)))


def test_families_step_before_parents():
    from pydae.bps.discrete import DiscreteOrchestrator

    from tests.bps.ppcs.test_ppc_pi_d import _entry as ppc_entry

    class _M:
        # a PPC declared first, then the pfr/qv of a second parent
        sys_dict = {"discrete": {
            "ppcs": [ppc_entry()],
            "qvs": [{"type": "qv_droop_d", "name": "2", "Ts": 0.1, "K": 10.0, "db": 0.0,
                     "T_qv": 0.0, "Dq_max": 1.0, "Dq_min": -1.0}],
            "pfrs": [_entry(name="2")],
        }}
    disc = DiscreteOrchestrator.from_model(_M(), modules=[])
    assert list(disc.families) == ["pfrs", "qvs", "ppcs"]


@pytest.mark.model
@pytest.mark.parametrize("d_omega", [0.004, -0.004])
def test_matches_continuous(tmp_path, monkeypatch, d_omega):
    from pydae.bps.discrete import DiscreteOrchestrator

    cont = _model(_construct(_net(), "pfr_c", tmp_path, monkeypatch))
    log_c = _frequency_run(cont, d_omega, t_end=4.0)

    model = _model(_construct(_net(type="pfr_droop_d", Ts=0.05), "pfr_d", tmp_path, monkeypatch))
    disc = DiscreteOrchestrator.from_model(model, modules=[])
    model.Dt = 0.002
    W_N = 2 * math.pi * 50.0
    p_s, p_pfr = [], []
    for t in np.arange(model.Dt, 4.0 + model.Dt / 2, model.Dt):
        disc.step(model, t)
        theta = W_N * d_omega * (t - 1.0) if t > 1.0 else 0.0
        model.run(t, {"theta_ref_GRID": theta})
        p_s.append(model.get_value("p_s_A"))
        p_pfr.append(model.get_value("p_pfr_A"))

    expected = 0.5 - math.copysign(abs(d_omega) - 0.0002, d_omega) / 0.05
    assert p_s[-1] == pytest.approx(log_c["p_s_A"][-1], abs=1e-3)
    assert p_s[-1] == pytest.approx(expected, abs=1e-3)
    assert len(set(np.round(p_pfr[-100:], 12))) <= 2      # held between samples (0.2 s = 4 samples)


# -----------------------------------------------------------------------------
# freq: {type: "pmu"} — the shared PMU input of the bus instead of the PLL
# -----------------------------------------------------------------------------
PMU = {"type": "pmu", "dt": 0.002, "Tw": 0.1}


def test_pmu_structure(tmp_path, monkeypatch):
    from pydae.bps.pfrs import add_pfr
    from pydae.core.builder import MathBackend

    grid = _construct(_net(type="pfr_droop_d", Ts=0.05, freq=PMU), "pfr_d_pmu", tmp_path, monkeypatch)
    assert not [v for v in grid.dae["x"] if "pll" in str(v)]                 # no PLL in the DAE
    for name, value in (("omega_pmu_PV", 1.0), ("rocof_pmu_PV", 0.0), ("p_pfr_A", 0.0)):
        assert grid.dae["u_run_dict"][name] == value
    assert str(grid.dae["h_dict"]["omega_pfr_A"]) == "omega_pmu_PV"         # samples the bus PMU
    (meas,) = grid.sys_dict["discrete"]["measurements"]
    assert meas == {"type": "pmu", "name": "PV", "bus": "PV", "dt": 0.002, "Tw": 0.1,
                    "f_n": 50.0, "order": 1, "Tw_rocof": 0.1}               # parent's bus, order 1

    backend = MathBackend(use_casadi=True)
    dae = {k: [] for k in ("f", "x", "g", "y_ini", "y_run")}
    dae.update({k: {} for k in ("params_dict", "xy_0_dict", "h_dict", "u_ini_dict", "u_run_dict")})
    with pytest.raises(ValueError, match="needs a 'bus'"):
        add_pfr(dae, {"type": "pfr_droop_d", "freq": PMU}, "POI", backend)
    with pytest.raises(ValueError, match="unknown freq type"):
        add_pfr(dae, {"type": "pfr_droop_d", "bus": "X", "freq": {"type": "nope"}}, "POI", backend)


@pytest.mark.model
def test_pmu_matches_pll(tmp_path, monkeypatch):
    from pydae.bps.discrete import DiscreteOrchestrator

    d_omega, W_N = 0.004, 2 * math.pi * 50.0
    final = {}
    for label, over in (("pll", {}), ("pmu", {"freq": PMU})):
        net = _net(type="pfr_droop_d", Ts=0.05, **over)
        model = _model(_construct(net, f"pfr_d_{label}", tmp_path, monkeypatch))
        disc = DiscreteOrchestrator.from_model(model, modules=[])
        model.Dt = 0.002
        for t in np.arange(model.Dt, 4.0 + model.Dt / 2, model.Dt):
            disc.step(model, t)
            model.run(t, {"theta_ref_GRID": W_N * d_omega * (t - 1.0) if t > 1.0 else 0.0})
        final[label] = {n: model.get_value(n) for n in ("p_s_A", "p_pfr_A", "omega_pfr_A")}
    assert list(disc.families)[:2] == ["measurements", "pfrs"]              # measured first
    assert disc.report["measurements"]["PV"]["ready"] == 1.0
    assert final["pmu"]["omega_pfr_A"] == pytest.approx(1 + d_omega, abs=1e-6)
    assert final["pmu"]["p_pfr_A"] == pytest.approx(-(d_omega - 0.0002) / 0.05, abs=1e-4)
    assert final["pmu"]["p_s_A"] == pytest.approx(final["pll"]["p_s_A"], abs=1e-3)
