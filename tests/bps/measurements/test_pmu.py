# -*- coding: utf-8 -*-
"""Tests for ``measurements/pmu`` — sliding-window quadratic estimator of angle, FREQ and DFREQ.

- ``test_weights`` — W reproduces a, b, 2c of any quadratic exactly.
- ``test_exact_on_constant_rocof`` — wrapped input, long run past the in-place
  rebase: angle, FREQ and DFREQ exact for a quadratic angle.
- ``test_frequency_step_settles_in_one_window`` — a step overshoots by 50 %
  (endpoint quadratic fit) and settles exactly one window after it.
- ``test_order_1`` — a linear fit rises monotonically on a step (no overshoot)
  and lags a ramp by Tw/2; DFREQ from its own quadratic window stays exact.
- ``test_update_allocates_no_arrays`` — the hot path keeps memory flat, with one
  shared fit or with separate FREQ/DFREQ windows.
- ``test_bus_pmu_frame_and_interpolation`` — (no compiler) the COI frame is
  removed, a solver step longer than dt is interpolated, repeated calls at the
  same t are no-ops, and bus_pmu shares one instance per bus.
- ``test_bus_pmu_input`` — (no compiler) one PMU per bus as model inputs,
  declared for the orchestrator; same settings reuse it, different ones raise;
  ``PmuInput`` writes omega/rocof every step.
- ``test_class_presets`` — P/M windows from the step response-time limits;
  explicit settings override; ``class`` works through ``bus_pmu_input``.
- ``test_class_compliance`` — on a 10° phase step the FREQ/ROCOF errors are
  back within limits before the class response times, and a ±1 Hz/s ramp is
  tracked within the ramp limits.
- ``test_on_model`` — a +0.2 Hz grid step on the pfr_droop fixture: the PMU
  reads 50.2 Hz and agrees with the PLL in steady state.

Run:
    uv run pytest tests/bps/measurements/test_pmu.py
"""
import math
import tracemalloc

import numpy as np
import pytest
from pydae.bps.measurements.pmu import BusPmu, QuadraticPmu, bus_pmu, estimate_series, fit_weights, quadratic_weights

pytestmark = pytest.mark.bps

TWO_PI = 2 * math.pi


def _wrap(x):
    return (x + math.pi) % TWO_PI - math.pi


def test_weights():
    dt, n = 0.01, 21
    W = quadratic_weights(n, dt)
    tau = (np.arange(n) - (n - 1)) * dt
    a, b, c = 0.3, -1.7, 4.2
    np.testing.assert_allclose(W @ (a + b * tau + c * tau**2), [a, b, 2 * c], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(W.sum(axis=1), [1.0, 0.0, 0.0], atol=1e-9)
    with pytest.raises(ValueError, match="at least 3"):
        quadratic_weights(2, dt)


@pytest.mark.parametrize("dt, Tw", [(0.001, 0.1), (0.01, 0.2)])
def test_exact_on_constant_rocof(dt, Tw):
    f_0, df, rocof = 50.0, 0.3, -0.5                  # Hz, Hz, Hz/s
    t = np.arange(0, 40.0, dt)                         # 40 s: unwrapped angle reaches ~1e2..1e3 rad
    phi = TWO_PI * (df * t + 0.5 * rocof * t**2) + 0.4
    theta, freq, dfreq = estimate_series(_wrap(phi), dt, Tw, f_0=f_0)
    full = int(round(Tw / dt)) + 1
    f_true = f_0 + df + rocof * t
    assert np.max(np.abs(freq[full:] - f_true[full:])) < 1e-6
    assert np.max(np.abs(dfreq[full:] - rocof)) < 1e-4
    assert np.max(np.abs(_wrap(theta[full:] - phi[full:]))) < 1e-8


def test_frequency_step_settles_in_one_window():
    dt, Tw = 0.001, 0.05
    pmu = QuadraticPmu(dt, Tw)
    phi, freq = 0.0, []
    for k in range(400):
        f = 50.0 if k * dt < 0.2 else 50.5
        if k:
            phi += TWO_PI * (f - 50.0) * dt
        freq.append(pmu.update(_wrap(phi))[1])
    freq = np.array(freq)
    assert pmu.ready
    assert freq[199] == pytest.approx(50.0, abs=1e-9)                     # before the step
    assert freq[int((0.2 + Tw) / dt) + 1:] == pytest.approx(50.5, abs=1e-9)  # one window after
    assert freq.max() == pytest.approx(50.75, abs=0.01)                      # +50 % of the step
    assert (np.argmax(freq) * dt - 0.2) / Tw == pytest.approx(0.59, abs=0.03)


def test_order_1():
    dt, Tw = 0.01, 0.05
    t = np.arange(0, 2.0, dt)
    f = np.where(t >= 0.5, 0.2, 0.0)                                   # +0.2 Hz step
    phi = np.concatenate([[0.0], np.cumsum(TWO_PI * f[1:] * dt)])
    _, freq, _ = estimate_series(phi, dt, Tw, f_0=50.0, wrapped=False, order=1)
    assert np.all(np.diff(freq) >= -1e-12) and freq.max() == pytest.approx(50.2, abs=1e-9)
    assert freq[t >= 0.5 + Tw] == pytest.approx(50.2, abs=1e-9)

    rocof = -0.5                                                       # constant ROCOF
    phi = TWO_PI * 0.5 * rocof * t**2
    _, freq, dfreq = estimate_series(phi, dt, Tw, f_0=50.0, wrapped=False, order=1, Tw_rocof=0.2)
    assert freq[-1] == pytest.approx(50.0 + rocof * (t[-1] - Tw / 2), abs=1e-9)   # lags Tw/2
    assert dfreq[-1] == pytest.approx(rocof, abs=1e-9)

    pmu = QuadraticPmu(dt, Tw, order=1, Tw_rocof=0.2)
    assert (pmu.N_f, pmu.N_r, pmu.N) == (6, 21, 21) and pmu.W.shape == (2, 6)
    np.testing.assert_allclose(fit_weights(6, dt, 1).sum(axis=1), [1.0, 0.0], atol=1e-12)
    with pytest.raises(ValueError, match="order must be 1 or 2"):
        QuadraticPmu(dt, Tw, order=3)


@pytest.mark.parametrize("kw", [{}, {"order": 1, "Tw_rocof": 0.2}])
def test_update_allocates_no_arrays(kw):
    pmu = QuadraticPmu(0.001, 0.1, **kw)
    for k in range(200):
        pmu.update(0.001 * k)
    tracemalloc.start()
    before = tracemalloc.take_snapshot()
    for k in range(200, 5200):
        pmu.update(_wrap(0.001 * k))
    after = tracemalloc.take_snapshot()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    grown = sum(s.size_diff for s in after.compare_to(before, "filename"))
    assert grown < 2_000 and peak < 20_000          # a window is 101 doubles = 808 B per copy


class FakeModel:
    """theta_<bus> in the COI frame of a system running at f_sys, COI at omega_coi."""

    def __init__(self, f_sys=50.2, omega_coi=1.002, f_n=50.0):
        self.f_sys, self.omega_coi, self.f_n, self.t = f_sys, omega_coi, f_n, 0.0

    def get_value(self, name):
        if name == "omega_coi":
            return self.omega_coi
        assert name == "theta_POI"
        return _wrap(TWO_PI * (self.f_sys - self.f_n * self.omega_coi) * self.t + 0.1)


def test_bus_pmu_frame_and_interpolation():
    model = FakeModel()
    pmu = bus_pmu(model, "POI", dt=0.001, Tw=0.05)
    assert bus_pmu(model, "POI", dt=0.001, Tw=0.05) is pmu
    assert bus_pmu(model, "POI", dt=0.001, Tw=0.2) is not pmu
    assert bus_pmu(FakeModel(), "POI", dt=0.001, Tw=0.05) is not pmu

    for k in range(0, 101):                           # solver step 5 ms, PMU at 1 ms
        model.t = 0.005 * k
        pmu.update(model, model.t)
        pmu.update(model, model.t)                    # a second controller: no-op
    assert pmu.est._count == 501
    assert pmu.ready
    assert pmu.freq == pytest.approx(50.2, abs=1e-6)  # absolute: includes the COI motion
    assert pmu.omega == pytest.approx(50.2 / 50.0, abs=1e-8)
    assert pmu.dfreq == pytest.approx(0.0, abs=1e-4)

    plain = BusPmu("POI", dt=0.001, Tw=0.05)          # no omega_coi in the model: nominal frame

    class NoCoi(FakeModel):
        def get_value(self, name):
            if name == "omega_coi":
                raise KeyError(name)
            return super().get_value(name)
    m = NoCoi(omega_coi=1.0)
    for k in range(0, 101):
        m.t = 0.005 * k
        plain.update(m, m.t)
    assert plain.freq == pytest.approx(50.2, abs=1e-6)


@pytest.mark.model
def test_on_model(tmp_path, monkeypatch):
    from tests.bps.pfrs.test_pfr_droop import _net
    from tests.bps.ppcs.test_sppc import _construct, _model

    model = _model(_construct(_net(), "pmu_model", tmp_path, monkeypatch))
    model.Dt = 0.002
    pmu = bus_pmu(model, "PV", dt=0.001, Tw=0.1)
    W_N, d_omega = TWO_PI * 50.0, 0.004
    for t in np.arange(model.Dt, 3.0 + model.Dt / 2, model.Dt):
        pmu.update(model, t - model.Dt)               # samples the state at the start of the step
        model.run(t, {"theta_ref_GRID": W_N * d_omega * (t - 1.0) if t > 1.0 else 0.0})
    pmu.update(model, 3.0)
    assert pmu.freq == pytest.approx(50.0 * (1 + d_omega), abs=1e-4)
    assert pmu.freq / 50.0 == pytest.approx(model.get_value("omega_pll_PV"), abs=1e-5)
    assert abs(pmu.dfreq) < 1e-3


def _dae():
    from pydae.core.builder import MathBackend
    backend = MathBackend(use_casadi=True)
    dae = {k: [] for k in ("f", "x", "g", "y_ini", "y_run")}
    dae.update({k: {} for k in ("params_dict", "xy_0_dict", "h_dict", "u_ini_dict", "u_run_dict")})
    dae["y_ini"] += [backend.symbols("V_POI")]
    return dae, backend


def test_bus_pmu_input():
    from pydae.bps.measurements.pmu import PmuInput, bus_pmu_input

    dae, backend = _dae()
    w = bus_pmu_input(dae, backend, "POI", {"type": "pmu", "dt": 0.001, "Tw": 0.05})
    assert str(w) == "omega_pmu_POI" and dae["x"] == [] and dae["g"] == []
    assert dae["u_run_dict"] == {"omega_pmu_POI": 1.0, "rocof_pmu_POI": 0.0}
    (entry,) = dae["discrete"]["measurements"]
    assert entry == {"type": "pmu", "name": "POI", "bus": "POI", "dt": 0.001, "Tw": 0.05,
                     "f_n": 50.0, "order": 1, "Tw_rocof": 0.05}
    assert str(bus_pmu_input(dae, backend, "POI")) == "omega_pmu_POI"            # reused
    assert str(bus_pmu_input(dae, backend, "POI", {"dt": 0.001, "Tw": 0.05})) == "omega_pmu_POI"
    assert len(dae["discrete"]["measurements"]) == 1
    with pytest.raises(ValueError, match="one PMU per bus"):
        bus_pmu_input(dae, backend, "POI", {"Tw": 0.2})
    with pytest.raises(ValueError, match="not a bus"):
        bus_pmu_input(dae, backend, "NOPE")

    class M(FakeModel):
        def set_value(self, name, value):
            self.written[name] = value
    model = M(f_sys=50.2, omega_coi=1.0)
    model.written = {}
    writer = PmuInput(entry)
    for k in range(0, 61):                            # solver step 5 ms
        model.t = 0.005 * k
        writer.step(model, model.t)
    assert model.written["omega_pmu_POI"] == pytest.approx(50.2 / 50.0, abs=1e-8)
    assert model.written["rocof_pmu_POI"] == pytest.approx(0.0, abs=1e-4)
    assert writer.report["ready"] == 1.0


def test_class_presets():
    from pydae.bps.measurements.pmu import bus_pmu_input, pmu_class_settings

    assert pmu_class_settings("P") == pytest.approx({"Tw": 0.09, "Tw_rocof": 0.12, "order": 2})
    assert pmu_class_settings("p", f_n=60.0) == pytest.approx({"Tw": 0.075, "Tw_rocof": 0.1, "order": 2})
    assert pmu_class_settings("M") == pytest.approx({"Tw": 0.28, "Tw_rocof": 0.28, "order": 2})
    assert pmu_class_settings("M", Fs=100.0) == pytest.approx({"Tw": 0.14, "Tw_rocof": 0.14, "order": 2})
    with pytest.raises(ValueError, match="unknown class"):
        pmu_class_settings("X")

    dae, backend = _dae()
    bus_pmu_input(dae, backend, "POI", {"type": "pmu", "class": "M", "Fs": 100.0, "dt": 0.01, "order": 1})
    (entry,) = dae["discrete"]["measurements"]
    assert (entry["Tw"], entry["Tw_rocof"], entry["order"]) == pytest.approx((0.14, 0.14, 1))   # order overridden


@pytest.mark.parametrize("cls, Fs, rt_f, rt_r, rfe_step, rfe_ramp", [
    ("P", None, 4.5 / 50, 6.0 / 50, 0.4, 0.4),
    ("M", 50.0, 14 / 50, 14 / 50, 0.1, 0.2),
])
def test_class_compliance(cls, Fs, rt_f, rt_r, rfe_step, rfe_ramp):
    from pydae.bps.measurements.pmu import pmu_class_settings

    dt = 0.001
    kw = pmu_class_settings(cls, Fs=Fs)
    t = np.arange(0, 1.0, dt)
    phi = np.where(t >= 0.5, math.pi / 18, 0.0)                         # 10° phase step at 0.5 s
    _, freq, dfreq = estimate_series(phi, dt, f_0=50.0, wrapped=False, **kw)

    def response(err, limit):
        out = np.where(np.abs(err) > limit)[0]
        return t[out[-1]] - 0.5 if len(out) else 0.0
    assert response(freq - 50.0, 0.005) <= rt_f + 1e-9
    assert response(dfreq, rfe_step) <= rt_r + 1e-9

    ramp = TWO_PI * 0.5 * 1.0 * t**2                                     # +1 Hz/s
    _, freq, dfreq = estimate_series(ramp, dt, f_0=50.0, wrapped=False, **kw)
    full = t >= max(kw["Tw"], kw["Tw_rocof"])
    assert np.max(np.abs(freq[full] - (50.0 + t[full]))) <= 0.01
    assert np.max(np.abs(dfreq[full] - 1.0)) <= rfe_ramp
