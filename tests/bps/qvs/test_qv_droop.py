"""Tests for ``qvs/qv_droop`` — Q(V) characteristic nested in a plant controller.

The family has no parent in public pydae-bps (pydae-pro's ``ppc_piff`` is the
first; its tests cover the closed loop), so these check the build and evaluate
the characteristic directly.

- ``test_structure`` — filtered voltage measurement at the bus, ``q_qv``
  algebraic, ``v_ref_qv`` input, parameters and outputs; no state without a lag.
- ``test_measurement_is_shared`` — two functions on one bus share one filter.
- ``test_characteristic`` — dead band, slope (overvoltage absorbs) and limits.
- ``test_lag_and_errors`` — T_qv adds a state; a missing bus or an unknown type raises.

Run:
    uv run pytest tests/bps/qvs/test_qv_droop.py
"""
import casadi as ca
import pytest
from pydae.bps.qvs import add_qv
from pydae.core.builder import MathBackend

pytestmark = pytest.mark.bps

QV = {"type": "qv_droop", "bus": "POI", "K": 10.0, "db": 0.01, "Dq_max": 0.3, "Dq_min": -0.3}


def _dae():
    backend = MathBackend(use_casadi=True)
    dae = {k: [] for k in ("f", "x", "g", "y_ini", "y_run")}
    dae.update({k: {} for k in ("params_dict", "xy_0_dict", "h_dict", "u_ini_dict", "u_run_dict")})
    V = backend.symbols("V_POI")
    dae["y_ini"] += [V]
    dae["y_run"] += [V]
    return dae, backend


def test_structure():
    dae, backend = _dae()
    q = add_qv(dae, QV, "PPC", backend)
    assert str(q) == "q_qv_PPC"
    assert [str(x) for x in dae["x"]] == ["V_meas_POI"]                 # filter only, no lag state
    assert "q_qv_PPC" in [str(y) for y in dae["y_run"]]
    assert dae["u_run_dict"]["v_ref_qv_PPC"] == 1.0
    assert dae["params_dict"]["T_v_meas_POI"] == 0.02
    assert {"K_v_qv_PPC", "db_qv_PPC", "Dq_max_qv_PPC", "Dq_min_qv_PPC"} <= set(dae["params_dict"])
    assert {"q_qv_PPC", "v_qv_PPC", "v_ref_qv_PPC", "V_meas_POI"} <= set(dae["h_dict"])


def test_measurement_is_shared():
    dae, backend = _dae()
    add_qv(dae, QV, "PPC1", backend)
    add_qv(dae, QV, "PPC2", backend)
    assert [str(x) for x in dae["x"]].count("V_meas_POI") == 1


@pytest.mark.parametrize("v, expected", [
    (1.005, 0.0),                       # inside the 1 % dead band
    (1.03, -10.0 * 0.02),               # overvoltage: absorb, on the excess only
    (0.98, 10.0 * 0.01),                # undervoltage: inject
    (1.10, -0.3),                       # capped at Dq_min
    (0.90, 0.3),                        # capped at Dq_max
])
def test_characteristic(v, expected):
    dae, backend = _dae()
    q = add_qv(dae, QV, "PPC", backend)
    g = dae["g"][-1]
    names = ["V_meas_POI", "v_ref_qv_PPC", "q_qv_PPC", *dae["params_dict"]]
    f = ca.Function("q", [backend.symbols(n) for n in names], [g + q])    # g = sat(...) - q
    value = f(v, 1.0, 0.0, *dae["params_dict"].values())
    assert float(value) == pytest.approx(expected, abs=1e-12)


def test_lag_and_errors():
    dae, backend = _dae()
    add_qv(dae, {**QV, "T_qv": 0.5}, "PPC", backend)
    assert "x_qv_PPC" in [str(x) for x in dae["x"]] and dae["params_dict"]["T_qv_PPC"] == 0.5

    dae, backend = _dae()
    with pytest.raises(ValueError, match="give the 'bus'"):
        add_qv(dae, {"type": "qv_droop"}, "PPC", backend)
    with pytest.raises(ValueError, match="Unknown qv type"):
        add_qv(dae, {"type": "nope", "bus": "POI"}, "PPC", backend)
    with pytest.raises(ValueError, match="is not a bus"):
        add_qv(dae, {"type": "qv_droop", "bus": "NOWHERE"}, "PPC", backend)
