"""Tests for ``qvs/qv_droop_d`` — the sampled ``qv_droop`` run by DiscreteOrchestrator.

As for ``qv_droop``, public pydae-bps has no parent for it (pydae-pro's
``ppc_piff_d`` covers the closed loop), so these check the build and run the
controller against a fake model.

- ``test_structure`` — voltage filter kept in the DAE; ``q_qv`` and ``v_ref_qv``
  are inputs; declared under ``discrete['qvs']``; missing bus / bad Ts raise.
- ``test_characteristic`` — same values as ``qv_droop``'s characteristic.
- ``test_sampling_and_lag`` — held between samples; the lag is the exact
  sampled first-order response; ``v_ref`` is sampled with the voltage.

Run:
    uv run pytest tests/bps/qvs/test_qv_droop_d.py
"""
import math

import pytest
from pydae.bps.qvs import add_qv

from tests.bps.qvs.test_qv_droop import QV, _dae

pytestmark = pytest.mark.bps

QV_D = {**QV, "type": "qv_droop_d", "Ts": 0.1}


class FakeModel:
    def __init__(self, v=1.0, v_ref=1.0):
        self.v = {"v_qv_PPC": v, "v_ref_qv_PPC": v_ref, "q_qv_PPC": 0.0}

    def get_value(self, name):
        return self.v[name]

    def set_value(self, name, value):
        self.v[name] = value


def _controller(**overrides):
    from pydae.bps.qvs.qv_droop_d import QvDroopD
    dae, backend = _dae()
    add_qv(dae, {**QV_D, **overrides}, "PPC", backend)
    (entry,) = dae["discrete"]["qvs"]
    return QvDroopD(entry)


def test_structure():
    dae, backend = _dae()
    q = add_qv(dae, QV_D, "PPC", backend)
    assert str(q) == "q_qv_PPC"
    assert [str(x) for x in dae["x"]] == ["V_meas_POI"]                 # filter only
    assert dae["g"] == [] and "q_qv_PPC" not in [str(y) for y in dae["y_run"]]
    assert dae["u_run_dict"]["q_qv_PPC"] == 0.0 and dae["u_run_dict"]["v_ref_qv_PPC"] == 1.0
    assert list(dae["params_dict"]) == ["T_v_meas_POI"]                 # settings, not parameters
    assert {"q_qv_PPC", "v_qv_PPC", "v_ref_qv_PPC"} <= set(dae["h_dict"])
    (entry,) = dae["discrete"]["qvs"]
    assert entry["type"] == "qv_droop_d" and entry["K"] == 10.0 and entry["Ts"] == 0.1

    dae, backend = _dae()
    with pytest.raises(ValueError, match="give the 'bus'"):
        add_qv(dae, {"type": "qv_droop_d"}, "PPC", backend)
    with pytest.raises(ValueError, match="Ts must be positive"):
        add_qv(dae, {**QV_D, "Ts": 0.0}, "PPC", backend)


@pytest.mark.parametrize("v, expected", [
    (1.005, 0.0),                       # inside the 1 % dead band
    (1.03, -10.0 * 0.02),               # overvoltage: absorb, on the excess only
    (0.98, 10.0 * 0.01),                # undervoltage: inject
    (1.10, -0.3),                       # capped at Dq_min
    (0.90, 0.3),                        # capped at Dq_max
])
def test_characteristic(v, expected):
    model = FakeModel(v=v)
    _controller().step(model, 0.0)
    assert model.v["q_qv_PPC"] == pytest.approx(expected, abs=1e-12)


def test_sampling_and_lag():
    qv = _controller(T_qv=0.5, db=0.0, Dq_max=1.0, Dq_min=-1.0)
    model = FakeModel()
    qv.step(model, 0.0)                                   # bumpless start at 0
    model.v["v_qv_PPC"] = 1.02                            # final: -0.2
    assert qv.step(model, 0.05)["sampled"] == 0.0
    assert model.v["q_qv_PPC"] == 0.0
    for k in range(1, 6):
        qv.step(model, 0.1 * k)
    assert model.v["q_qv_PPC"] == pytest.approx(-0.2 * (1 - math.exp(-0.5 / 0.5)))

    model.v["v_ref_qv_PPC"] = 1.02                        # operator moves V_ref onto V
    for k in range(6, 200):
        qv.step(model, 0.1 * k)
    assert model.v["q_qv_PPC"] == pytest.approx(0.0, abs=1e-9)
