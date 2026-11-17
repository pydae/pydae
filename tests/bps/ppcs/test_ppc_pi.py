# -*- coding: utf-8 -*-
"""Tests for ``ppc_pi`` — one PI on P and one on Q at the POI, with anti-windup.

- ``test_structure`` — 2 states, converter setpoints promoted, only the setpoint
  inputs, outputs named; nothing beyond the two PIs.
- ``test_tracks_setpoints`` — ini() lands on the setpoints (losses included);
  P and Q steps are tracked without overshoot.
- ``test_anti_windup`` — an unreachable setpoint holds the command at p_max with
  the PI output pinned at the back-calculation equilibrium, and the command
  leaves the limit promptly once the setpoint is reachable again.
- ``test_anti_windup_off_winds_up`` — control case: with K_aw = 0 it winds up.
- ``test_sympy_backend_constructs`` — the SymPy path builds the same structure.

Run:
    uv run pytest tests/bps/ppcs/test_ppc_pi.py
"""
import json
from pathlib import Path

import hjson
import numpy as np
import pytest

from tests.bps.ppcs.test_sppc import _construct, _model

pytestmark = pytest.mark.bps

#: Network fixture shipped next to the model: a 6 MVA PV plant (2 pv_pq_ss at
#: 0.8 kV, 0.8/20 kV transformers, radial 20 kV feeder, 20/66 kV transformer,
#: 66 kV line to a vsource; POI = sending end of that line).
FIXTURE = Path(__file__).parents[3] / "packages/pydae-bps/src/pydae/bps/ppcs/ppc_pi.hjson"


def _net(**ppc_overrides):
    """The ppc_pi.hjson network as a plain dict, with the PPC entry overridden."""
    with open(FIXTURE, encoding="utf-8") as f:
        net = json.loads(json.dumps(hjson.load(f)))
    net["ppcs"][0].update(ppc_overrides)
    return net


def _run(model, t_end, inputs=None):
    model.run(t_end, inputs or {})
    return {n: model.get_value(n) for n in
            ("p_poi_1", "q_poi_1", "p_cmd_1", "q_cmd_1", "p_pi_1", "q_pi_1")}


def test_structure(tmp_path, monkeypatch):
    grid = _construct(_net(), "ppc_pi_struct", tmp_path, monkeypatch)
    x = [str(v) for v in grid.dae["x"]]
    y = [str(v) for v in grid.dae["y_run"]]
    assert "xi_pi_p_1" in x and "xi_pi_q_1" in x
    for conv in "AB":
        assert f"p_s_ppc_{conv}" in y and f"p_s_ppc_{conv}" not in grid.dae["u_run_dict"]
    ppc_inputs = {u for u in grid.dae["u_run_dict"] if u.endswith("_1")}
    assert ppc_inputs == {"p_poi_ref_1", "q_poi_ref_1"}
    for h in ("p_poi_1", "q_poi_1", "p_pi_1", "q_pi_1", "p_cmd_1", "q_cmd_1"):
        assert h in grid.dae["h_dict"]
    params = {k for k in grid.dae["params_dict"] if k.endswith("_1")}
    assert params == {"K_pp_1", "K_pi_1", "K_qp_1", "K_qi_1", "K_aw_1",
                      "p_max_1", "p_min_1", "q_max_1", "q_min_1"}


def test_needs_converters(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="at least one converter"):
        _construct(_net(pvs=[]), "ppc_pi_none", tmp_path, monkeypatch)


@pytest.mark.model
def test_tracks_setpoints(tmp_path, monkeypatch):
    model = _model(_construct(_net(), "ppc_pi_track", tmp_path, monkeypatch))
    assert model.get_value("p_poi_1") == pytest.approx(0.5, abs=1e-6)     # losses included
    assert model.get_value("q_poi_1") == pytest.approx(0.0, abs=1e-6)
    model.Dt = 0.005
    _run(model, 1.0)
    t = np.arange(1.005, 4.0, 0.005)
    log = [_run(model, tt, {"p_poi_ref_1": 0.6, "q_poi_ref_1": 0.1}) for tt in t]
    p = np.array([r["p_poi_1"] for r in log])
    q = np.array([r["q_poi_1"] for r in log])
    assert p[-1] == pytest.approx(0.6, abs=1e-3) and q[-1] == pytest.approx(0.1, abs=1e-3)
    assert p.max() < 0.6 + 0.02 * 0.1 and q.max() < 0.1 + 0.02 * 0.1    # no overshoot (K_i = 5)
    settle = t[np.where(np.abs(p - 0.6) > 0.005)[0][-1] + 1] - 1.0
    assert settle < 0.7                                                 # measured 0.49 s


@pytest.mark.model
def test_anti_windup(tmp_path, monkeypatch):
    model = _model(_construct(_net(), "ppc_pi_aw", tmp_path, monkeypatch))
    model.Dt = 0.01
    _run(model, 1.0)
    r = _run(model, 11.0, {"p_poi_ref_1": 0.95})          # above p_max = 0.7
    assert r["p_cmd_1"] == pytest.approx(0.7, abs=1e-9)   # limited
    # back-calculation equilibrium: e + K_aw (p_cmd - u) = 0  ->  u = p_cmd + e/K_aw
    e = 0.95 - r["p_poi_1"]
    assert r["p_pi_1"] == pytest.approx(0.7 + e / 1.0, abs=1e-3)

    model.run(11.5, {"p_poi_ref_1": 0.5})                 # reachable again
    assert model.get_value("p_cmd_1") < 0.7               # left the limit within 0.5 s
    r = _run(model, 16.0)
    assert r["p_poi_1"] == pytest.approx(0.5, abs=1e-3)


@pytest.mark.model
def test_anti_windup_off_winds_up(tmp_path, monkeypatch):
    """Control case: with K_aw = 0 the same saturation keeps integrating."""
    model = _model(_construct(_net(K_aw=0.0), "ppc_pi_noaw", tmp_path, monkeypatch))
    model.Dt = 0.01
    _run(model, 1.0)
    r = _run(model, 11.0, {"p_poi_ref_1": 0.95})
    assert r["p_pi_1"] > 1.5                               # wound up
    model.run(11.5, {"p_poi_ref_1": 0.5})
    assert model.get_value("p_cmd_1") == pytest.approx(0.7)  # still stuck at the limit


def test_sympy_backend_constructs(tmp_path, monkeypatch):
    from pydae.bps import BpsBuilder

    monkeypatch.chdir(tmp_path)
    net = _net()
    net["system"]["name"] = "ppc_pi_sym"
    grid = BpsBuilder(net)
    grid.checker()
    grid.uz_jacs = False
    grid.construct("ppc_pi_sym")
    assert "xi_pi_p_1" in [str(v) for v in grid.dae["x"]]
    assert "Piecewise" in str(grid.dae["g"][[str(v) for v in grid.dae["y_run"]].index("p_cmd_1")])
