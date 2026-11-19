# -*- coding: utf-8 -*-
"""Tests for the simple plant power controller, continuous and discrete.

- ``sppc`` (continuous): the converters' ``p_s_ppc`` / ``q_s_ppc`` become
  algebraic variables equal to the (broadcast or shared) plant setpoint.
- ``sppc_d`` (discrete): declared under ``sys_dict['discrete']['ppcs']``, found
  by the orchestrator through the ``ppcs`` family, dispatches every ``Ts`` and
  freezes while the regulated bus voltage is low.

Run:
    uv run pytest tests/bps/ppcs/test_sppc.py
"""
import numpy as np
import pytest

pytestmark = pytest.mark.bps


def _net(ppc):
    """Two buses, a monitored line, two pv_pq_ss converters on bus 1."""
    pv = {"type": "pv_pq_ss", "bus": "1", "S_n": 3e6, "I_max": 1.2,
          "T_lvrt": 0.02, "Epsilon": 1e-8}
    return {
        "system": {"name": "sppc", "S_base": 100e6,
                   "K_p_agc": 0.0, "K_i_agc": 0.0, "K_xif": 1e-6},
        "buses": [{"name": "1", "P_W": 0.0, "Q_var": 0.0, "U_kV": 20.0},
                  {"name": "2", "P_W": 0.0, "Q_var": 0.0, "U_kV": 20.0}],
        "lines": [{"bus_j": "1", "bus_k": "2", "R_pu": 0.0016, "X_pu": 0.0435,
                   "S_mva": 5.0, "monitor": True}],
        "pvs": [dict(pv, name="A"), dict(pv, name="B")],
        "sources": [{"type": "vsource", "bus": "2", "K_delta": 0.001}],
        "ppcs": [ppc],
    }


def _construct(net, name, tmp_path, monkeypatch):
    from pydae.bps import BpsBuilder

    monkeypatch.chdir(tmp_path)          # construct() writes xy_0 files
    net["system"]["name"] = name
    grid = BpsBuilder(net, use_casadi=True)
    grid.checker()
    grid.uz_jacs = False
    grid.construct(name)
    return grid


def _model(grid):
    from pydae.core.builder import CasadiBuilder, CasadiModel

    model = CasadiModel(CasadiBuilder(grid.sys_dict).build())
    model.ini({}, xy_0=grid.dae["xy_0_dict"])
    return model


# -----------------------------------------------------------------------------
# continuous
# -----------------------------------------------------------------------------
def test_sppc_promotes_converter_setpoints(tmp_path, monkeypatch):
    ppc = {"type": "sppc", "name": "1", "pvs": ["A", "B"], "share": True,
           "p_poi_ref": 0.6, "q_poi_ref": 0.1}
    grid = _construct(_net(ppc), "sppc_cont", tmp_path, monkeypatch)
    y_run = [str(y) for y in grid.dae["y_run"]]
    for conv in "AB":
        assert f"p_s_ppc_{conv}" in y_run and f"q_s_ppc_{conv}" in y_run
        assert f"p_s_ppc_{conv}" not in grid.dae["u_run_dict"]
    assert grid.dae["u_run_dict"]["p_poi_ref"] == 0.6
    assert "discrete" not in grid.sys_dict or "ppcs" not in grid.sys_dict["discrete"]

    model = _model(grid)
    assert model.get_value("p_s_ppc_A") == pytest.approx(0.3)
    assert model.get_value("q_s_ppc_B") == pytest.approx(0.05)
    model.Dt = 0.01
    model.run(0.5, {"p_poi_ref": 0.8})
    assert model.get_value("p_s_ppc_A") == pytest.approx(0.4)
    assert model.get_value("p_s_ppc_B") == pytest.approx(0.4)


def test_sppc_unknown_converter_raises(tmp_path, monkeypatch):
    ppc = {"type": "sppc", "name": "1", "pvs": ["nope"]}
    with pytest.raises(ValueError, match="converter 'nope'"):
        _construct(_net(ppc), "sppc_bad", tmp_path, monkeypatch)


# -----------------------------------------------------------------------------
# discrete
# -----------------------------------------------------------------------------
def test_sppc_d_declaration(tmp_path, monkeypatch):
    from pydae.bps.discrete import DEFAULT_DISCRETE_MODULES, DiscreteOrchestrator
    from pydae.bps.ppcs.ppcs_discrete import PpcsDiscrete

    ppc = {"type": "sppc_d", "name": "1", "pvs": ["A", "B"], "p_poi_ref": 0.7}
    grid = _construct(_net(ppc), "sppc_d_decl", tmp_path, monkeypatch)
    (entry,) = grid.sys_dict["discrete"]["ppcs"]
    assert entry["type"] == "sppc_d" and entry["converters"] == ["A", "B"]
    assert entry["reg_bus"] == "1" and entry["Ts"] == 0.2
    # no equations; converters start on the dispatched point
    assert grid.dae["u_run_dict"]["p_s_ppc_A"] == 0.7
    assert "pydae.bps.ppcs.sppc" not in DEFAULT_DISCRETE_MODULES

    model = _model(grid)
    disc = DiscreteOrchestrator.from_model(model, modules=[])
    assert isinstance(disc.families["ppcs"], PpcsDiscrete)


def test_reg_bus_resolution(tmp_path, monkeypatch):
    ppc = {"type": "sppc_d", "name": "POI", "pvs": ["A"]}
    with pytest.warns(UserWarning, match="freeze is disabled"):
        grid = _construct(_net(ppc), "sppc_d_noreg", tmp_path, monkeypatch)
    assert grid.sys_dict["discrete"]["ppcs"][0]["reg_bus"] is None

    ppc = {"type": "sppc_d", "name": "POI", "pvs": ["A"], "reg_bus": "9"}
    with pytest.raises(ValueError, match="reg_bus '9'"):
        _construct(_net(ppc), "sppc_d_badreg", tmp_path, monkeypatch)


class FakePlant:
    def __init__(self):
        self.v = {"V_1": 1.0, "p_poi_ref": 0.5, "q_poi_ref": 0.0,
                  "p_s_ppc_A": 0.5, "q_s_ppc_A": 0.0,
                  "p_s_ppc_B": 0.5, "q_s_ppc_B": 0.0}

    def get_value(self, name):
        return self.v[name]

    def set_value(self, name, value):
        self.v[name] = value


def test_sppc_d_samples_every_Ts_and_freezes():
    from pydae.bps.ppcs.sppc_d import SppcD

    ctrl = SppcD({"name": "1", "p_ref": "p_poi_ref", "q_ref": "q_poi_ref",
                  "converters": ["A", "B"], "share": True, "Ts": 0.2,
                  "reg_bus": "1", "freeze_v": 0.8})
    plant = FakePlant()
    log = []
    for k in range(100):                         # 1 s at 10 ms
        t = round(k * 0.01, 9)
        if np.isclose(t, 0.05):
            plant.v["p_poi_ref"] = 0.8           # applied at the 0.2 s sample
        if np.isclose(t, 0.3):
            plant.v["V_1"] = 0.5                 # fault: 0.4 and 0.6 frozen
            plant.v["p_poi_ref"] = 0.2
        if np.isclose(t, 0.65):
            plant.v["V_1"] = 1.0                 # recovered: applied at 0.8
        r = ctrl.step(plant, t)
        log.append((t, r["sampled"], r["frozen"], plant.v["p_s_ppc_A"]))
    log = np.array(log)

    assert log[log[:, 1] == 1, 0] == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8])
    assert log[log[:, 2] == 1, 0] == pytest.approx([0.4, 0.6])
    p = dict(zip(np.round(log[:, 0], 2), log[:, 3]))
    assert p[0.19] == pytest.approx(0.25) and p[0.2] == pytest.approx(0.4)
    assert p[0.79] == pytest.approx(0.4)              # held through the fault
    assert p[0.8] == pytest.approx(0.1)               # resumed, shared by 2


@pytest.mark.model
def test_sppc_d_runs_with_orchestrator(tmp_path, monkeypatch):
    from pydae.bps.discrete import DiscreteOrchestrator

    ppc = {"type": "sppc_d", "name": "1", "pvs": ["A", "B"], "p_poi_ref": 0.5}
    model = _model(_construct(_net(ppc), "sppc_d_run", tmp_path, monkeypatch))
    model.Dt = 0.01
    disc = DiscreteOrchestrator.from_model(model, modules=[])
    for t in np.arange(model.Dt, 1.0 + model.Dt / 2, model.Dt):
        if np.isclose(t, 0.3):
            model.set_value("p_poi_ref", 0.8)
        disc.step(model, model.t)
        model.run(t, {})
    assert model.get_value("p_s_ppc_A") == pytest.approx(0.8)
    assert disc.report["ppcs"]["1"]["frozen"] == 0.0
