# -*- coding: utf-8 -*-
"""Tests for ``ppc_pi_d`` — the sampled version of ``ppc_pi`` run by DiscreteOrchestrator.

- ``test_adds_no_dae`` — no states/equations; converter references stay inputs;
  declared under ``sys_dict['discrete']['ppcs']`` and found by the orchestrator.
- ``test_unstable_sample_time_rejected`` — K_i·Ts >= 2 raises at build time.
- ``test_sample_arithmetic`` — (no compiler) one sample is exactly the documented
  PI + anti-windup update, and samples come every Ts.
- ``test_anti_windup`` / ``test_freeze`` — (no compiler) the limit holds the
  integrator; a low POI voltage holds everything.
- ``test_settle_and_track`` — settle() puts ini() on the setpoints; P and Q
  steps are tracked.
- ``test_matches_continuous_ppc_pi`` — same plant, same gains: the sampled
  controller follows the continuous one and ends on the same point.

Run:
    uv run pytest tests/bps/ppcs/test_ppc_pi_d.py
"""
import json
from pathlib import Path

import hjson
import numpy as np
import pytest

from tests.bps.ppcs.test_sppc import _construct, _model

pytestmark = pytest.mark.bps

PPCS = Path(__file__).parents[3] / "packages/pydae-bps/src/pydae/bps/ppcs"


def _net(fixture="ppc_pi_d.hjson", **ppc_overrides):
    with open(PPCS / fixture, encoding="utf-8") as f:
        net = json.loads(json.dumps(hjson.load(f)))
    net["ppcs"][0].update(ppc_overrides)
    return net


def _entry(**overrides):
    from pydae.bps.ppcs.ppc_pi_d import _PARAMS
    entry = {"type": "ppc_pi_d", "name": "1", "converters": ["A", "B"], "poi_line": "HV_POI_GRID",
             "reg_bus": "HV_POI", **_PARAMS, "poi_sign": 1.0, "Ts": 0.1, "K_pi": 3.0, "K_qi": 3.0}
    entry.update(overrides)
    return entry


class FakePlant:
    """POI flow set by the test; records what the controller writes."""

    def __init__(self, p_poi=0.49, q_poi=0.0):
        self.v = {"p_poi_ref_1": 0.5, "q_poi_ref_1": 0.0,
                  "p_poi_1": p_poi, "q_poi_1": q_poi, "V_HV_POI": 1.0,
                  "p_s_ppc_A": 0.5, "q_s_ppc_A": 0.0, "p_s_ppc_B": 0.5, "q_s_ppc_B": 0.0}

    def get_value(self, name):
        return self.v[name]

    def set_value(self, name, value):
        self.v[name] = value


def _loop(model, disc, t_end, steps=None, record=("p_poi_1", "q_poi_1")):
    """Discrete control + continuous DAE, one orchestrator step per solver step."""
    log = {n: [] for n in ("t",) + tuple(record)}
    for t in np.arange(model.Dt, t_end + model.Dt / 2, model.Dt):
        for t_step, values in (steps or {}).items():
            if abs(model.t - t_step) < model.Dt / 2:
                for n, v in values.items():
                    model.set_value(n, v)
        disc.step(model)
        model.run(t, {})
        log["t"].append(t)
        for n in record:
            log[n].append(model.get_value(n))
    return {k: np.array(v) for k, v in log.items()}


# -----------------------------------------------------------------------------
# build
# -----------------------------------------------------------------------------
def test_adds_no_dae(tmp_path, monkeypatch):
    grid = _construct(_net(), "ppc_pi_d_nodae", tmp_path, monkeypatch)
    plain = _net()
    del plain["ppcs"]
    grid_plain = _construct(plain, "ppc_pi_d_plain", tmp_path, monkeypatch)
    for key in ("x", "f", "g", "y_run"):
        assert len(grid.dae[key]) == len(grid_plain.dae[key]), key
    for conv in "AB":
        assert f"p_s_ppc_{conv}" in grid.dae["u_run_dict"]
    (entry,) = grid.sys_dict["discrete"]["ppcs"]
    assert entry["type"] == "ppc_pi_d" and entry["Ts"] == 0.1 and entry["reg_bus"] == "HV_POI"
    assert entry["K_pi"] == 3.0 and entry["K_aw"] == 1.0
    for h in ("p_poi_1", "q_poi_1", "p_pi_1", "q_pi_1", "p_cmd_1", "q_cmd_1"):
        assert h in grid.dae["h_dict"]

    from pydae.bps.discrete import DiscreteOrchestrator
    from pydae.bps.ppcs.ppcs_discrete import PpcsDiscrete
    disc = DiscreteOrchestrator.from_model(_model(grid), modules=[])
    assert isinstance(disc.families["ppcs"], PpcsDiscrete)


def test_unstable_sample_time_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="K_pi·Ts = 3"):
        _construct(_net(Ts=1.0), "ppc_pi_d_bad_ts", tmp_path, monkeypatch)       # K_i = 3


# -----------------------------------------------------------------------------
# sampled arithmetic (no compiler)
# -----------------------------------------------------------------------------
def test_sample_arithmetic():
    from pydae.bps.ppcs.ppc_pi_d import PpcPiD

    plant, ppc = FakePlant(p_poi=0.49), PpcPiD(_entry())
    first = ppc.step(plant, 0.0)                      # bumpless start: keeps 0.5
    assert first["sampled"] == 0.0 and plant.v["p_s_ppc_A"] == pytest.approx(0.5)
    xi_0 = (0.5 - 0.1 * (0.5 - 0.49)) / 3.0
    assert ppc.xi["p"] == pytest.approx(xi_0)

    plant.v["p_poi_ref_1"] = 0.6                      # step; next sample at Ts = 0.1
    samples = []
    for k in range(1, 41):
        t = round(k * 0.005, 9)
        r = ppc.step(plant, t)
        if r["sampled"]:
            samples.append(t)
            if len(samples) == 1:
                eps = 0.6 - 0.49
                u = 0.1 * eps + 3.0 * xi_0
                assert r["p_cmd"] == pytest.approx(u) and plant.v["p_s_ppc_B"] == pytest.approx(u)
                assert r["xi_p"] == pytest.approx(xi_0 + 0.1 * eps)         # unlimited: no AW term
                assert plant.v["p_cmd_1"] == pytest.approx(u)
    assert samples == pytest.approx([0.1, 0.2])


def test_anti_windup():
    from pydae.bps.ppcs.ppc_pi_d import PpcPiD

    plant, ppc = FakePlant(p_poi=0.69), PpcPiD(_entry(p_max=0.7))
    plant.v["p_s_ppc_A"] = 0.7
    ppc.step(plant, 0.0)
    plant.v["p_poi_ref_1"] = 0.95                     # unreachable
    for k in range(1, 2001):                          # 10 s
        r = ppc.step(plant, round(k * 0.005, 9))
    assert r["p_cmd"] == pytest.approx(0.7)
    # back-calculation equilibrium: eps + K_aw (cmd - u) = 0  ->  u = cmd + eps/K_aw
    assert r["p_pi"] == pytest.approx(0.7 + (0.95 - 0.69), abs=1e-6)


def test_freeze():
    from pydae.bps.ppcs.ppc_pi_d import PpcPiD

    plant, ppc = FakePlant(), PpcPiD(_entry())
    ppc.step(plant, 0.0)
    plant.v["p_poi_ref_1"] = 0.6
    plant.v["V_HV_POI"] = 0.5                         # fault
    for k in range(1, 61):
        r = ppc.step(plant, round(k * 0.005, 9))
    assert r["frozen"] == 1.0 and plant.v["p_s_ppc_A"] == pytest.approx(0.5)
    plant.v["V_HV_POI"] = 1.0                         # recovered
    for k in range(61, 121):
        r = ppc.step(plant, round(k * 0.005, 9))
    assert r["frozen"] == 0.0 and plant.v["p_s_ppc_A"] > 0.5


# -----------------------------------------------------------------------------
# with the plant
# -----------------------------------------------------------------------------
def _discrete_model(name, tmp_path, monkeypatch, **overrides):
    from pydae.bps.discrete import DiscreteOrchestrator

    model = _model(_construct(_net(**overrides), name, tmp_path, monkeypatch))
    model.Dt = 0.005
    disc = DiscreteOrchestrator.from_model(model, modules=[])
    disc.families["ppcs"].settle(model)
    return model, disc


@pytest.mark.model
def test_settle_and_track(tmp_path, monkeypatch):
    model, disc = _discrete_model("ppc_pi_d_track", tmp_path, monkeypatch)
    assert model.get_value("p_poi_1") == pytest.approx(0.5, abs=1e-8)     # losses included
    assert model.get_value("q_poi_1") == pytest.approx(0.0, abs=1e-8)
    log = _loop(model, disc, 4.0, {1.0: {"p_poi_ref_1": 0.6, "q_poi_ref_1": 0.1}})
    assert log["p_poi_1"][-1] == pytest.approx(0.6, abs=1e-3)
    assert log["q_poi_1"][-1] == pytest.approx(0.1, abs=1e-3)
    after = log["t"] > 1.0
    assert log["p_poi_1"][after].max() < 0.6 + 0.02 * 0.1                 # < 2 % overshoot (measured 0.9 %)


@pytest.mark.model
@pytest.mark.slow
def test_matches_continuous_ppc_pi(tmp_path, monkeypatch):
    model_d, disc = _discrete_model("ppc_pi_d_cmp", tmp_path, monkeypatch)
    log_d = _loop(model_d, disc, 4.0, {1.0: {"p_poi_ref_1": 0.6}})

    # continuous ppc_pi with the discrete fixture's integral gain
    model_c = _model(_construct(_net("ppc_pi.hjson", K_pi=3.0, K_qi=3.0), "ppc_pi_cmp", tmp_path, monkeypatch))
    model_c.Dt = 0.005
    p_c = []
    for t in log_d["t"]:
        model_c.run(t, {"p_poi_ref_1": 0.6} if t > 1.0 + 1e-9 else {})
        p_c.append(model_c.get_value("p_poi_1"))
    p_c = np.array(p_c)

    # the whole response comes from the integrator, which only acts every 100 ms:
    # the trajectories differ by up to 15 % of the 0.1 step (measured 12.5 %)
    assert np.abs(log_d["p_poi_1"] - p_c).max() < 0.15 * 0.1
    assert log_d["p_poi_1"][-1] == pytest.approx(p_c[-1], abs=1e-4)
