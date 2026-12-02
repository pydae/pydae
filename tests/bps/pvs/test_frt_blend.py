# -*- coding: utf-8 -*-
"""FRT relays must not dip the converter current on a mode transition.

``pv_pq_ss`` blends its two current sources with the ramped mode,
``i = (1 - lvrt_ext) i_pq + lvrt_ext i_ref``. A relay that ramps ``lvrt_ext``
and ``i_ref`` together makes the product fall quadratically: on the
``pv_plant`` PPC case the TED/749 release dipped the inverter active power from
0.92 to 0.69 pu with the fault long cleared. These tests drive the relays
against a fake model that blends exactly like ``pv_pq_ss`` (no compiler
needed) and require the blended current to move monotonically between its
two endpoints across every transition.
"""
import numpy as np
import pytest
from pydae.bps.discrete import DiscreteOrchestrator
from pydae.bps.pvs.pvs_discrete import make_discrete
from pydae.bps.utils.frt import Ted749Controller, VrtController

pytestmark = pytest.mark.bps

DT = 0.01


class BlendModel:
    """One converter, name ``1`` on bus ``B1``, with the pv_pq_ss current blend."""

    def __init__(self, ia_pq, iq_pq):
        self.ia_pq, self.iq_pq = ia_pq, iq_pq
        self.v = {'V_B1': 1.0, 'lvrt_ext_1': 0.0, 'i_sa_ref_1': 0.0,
                  'i_sr_ref_1': 0.0}
        self.t = 0.0
        self.blend()

    def get_value(self, name):
        return self.v[name]

    def set_value(self, name, value):
        self.v[name] = value

    def blend(self):
        L = self.v['lvrt_ext_1']
        self.ia = (1 - L) * self.ia_pq + L * self.v['i_sa_ref_1']
        self.iq = (1 - L) * self.iq_pq + L * self.v['i_sr_ref_1']
        V = self.v['V_B1']
        self.v['p_s_1'], self.v['q_s_1'] = V * self.ia, V * self.iq


def simulate(relay, model, v_of_t, t_end):
    log = []
    while model.t < t_end - 1e-9:
        model.v['V_B1'] = v_of_t(model.t)
        relay.step(model, model.t)
        model.blend()
        log.append((model.t, model.v['lvrt_ext_1'], model.ia, model.iq))
        model.t = round(model.t + DT, 9)
    return np.array(log)


def transitions(log):
    """Index ranges where lvrt_ext is strictly between 0 and 1, plus one step
    either side (the two endpoints of the blend)."""
    L = log[:, 1]
    moving = (L > 0.0) & (L < 1.0)
    edges = np.flatnonzero(np.diff(moving.astype(int)))
    starts, ends = edges[::2] + 1, edges[1::2] + 1
    return [(s - 1, e) for s, e in zip(starts, ends)]


def assert_monotone(log, col):
    spans = transitions(log)
    assert spans, "the relay never changed mode"
    for s, e in spans:
        seg = log[s:e + 1, col]
        d = np.diff(seg)
        assert np.all(d >= -1e-12) or np.all(d <= 1e-12), (
            f"current not monotone across the transition at t={log[s, 0]:.2f}: {seg}")


def dip(v_fault, t_on=0.5, t_off=0.7):
    return lambda t: v_fault if t_on <= t < t_off else 1.0


def test_ted749_release_holds_current():
    model = BlendModel(ia_pq=0.92, iq_pq=0.077)
    relay = Ted749Controller(['1'], K_1=3.5, t_hold=1.0, t_r=0.03,
                             buses={'1': 'B1'})
    log = simulate(relay, model, dip(0.2), 2.5)
    assert_monotone(log, 2)
    assert_monotone(log, 3)
    # After the latch the converter is back on its PQ source, untouched.
    release = log[log[:, 0] > 1.5]
    assert np.allclose(release[:, 2], 0.92) and np.allclose(release[:, 3], 0.077)
    assert release[-1, 1] == 0.0
    assert model.v['i_sa_ref_1'] == 0.0 and model.v['i_sr_ref_1'] == 0.0


def test_po123_release_is_monotone():
    # PQ-mode reactive setpoint different from the LVRT reference: the case a
    # joint ramp dips below both endpoints.
    model = BlendModel(ia_pq=0.3, iq_pq=0.3)
    relay = VrtController(['1'], buses={'1': 'B1'})
    log = simulate(relay, model, dip(0.6), 1.5)
    assert_monotone(log, 3)
    assert log[-1, 1] == 0.0 and model.v['i_sr_ref_1'] == 0.0


def test_orchestrator_fault_response_uses_device_laws():
    entries = [{'type': 'pv_pq_ss', 'name': '1', 'bus': 'B1',
                'frt': {'law': 'ted749', 'K_1': 3.5}}]
    model = BlendModel(ia_pq=0.9, iq_pq=0.0)
    disc = DiscreteOrchestrator([make_discrete(model, entries)])
    response = disc.fault_response()
    response(model)                           # first sweep latches the pre-fault point
    model.v['V_B1'] = 0.3                     # a deep dip, frozen in time
    for _ in range(60):                       # FaultManager's relaxation sweeps
        change = response(model)
    assert change < 1e-9
    assert model.v['lvrt_ext_1'] == pytest.approx(1.0)
    assert model.v['i_sr_ref_1'] == pytest.approx(0.9)   # 3.5*(1-0.3) clipped


def filtered_dip(v_fault, t_on=0.5, t_off=1.0, T=0.02):
    """A dip seen through a first-order voltage filter (time constant T): it
    reaches V_min several samples after it starts, with no abrupt step."""
    def v(t):
        if t < t_on:
            return 1.0
        v_on = v_fault + (1.0 - v_fault) * np.exp(-(min(t, t_off) - t_on) / T)
        if t < t_off:
            return v_on
        return 1.0 + (v_on - 1.0) * np.exp(-(t - t_off) / T)
    return v


def test_ted749_slow_dip_latches_the_pre_disturbance_point_and_releases():
    # Shallow dip crossing V_min slowly: the relay arms on the band, not on an
    # abrupt change, when the last sample is already depressed (~0.85 pu).
    model = BlendModel(ia_pq=0.9, iq_pq=0.0)
    relay = Ted749Controller(['1'], K_1=2.0, t_hold=1.0, buses={'1': 'B1'})
    log = simulate(relay, model, filtered_dip(0.84), 3.0)
    armed = log[log[:, 1] > 0.0]
    assert armed[0, 0] > 0.55                  # armed on the band crossing
    # U1 is the voltage before the dip, not the depressed sample before arming.
    assert relay.v_pre['1'] == pytest.approx(1.0)
    # After the recovery the voltage is back at U1: the reactive current is the
    # pre-dip one, not an absorption of K_1 * (V_arm - 1).
    recovered = log[(log[:, 0] > 1.2) & (log[:, 1] > 0.0)]
    assert np.all(recovered[:, 3] > -1e-3)
    # The recovery (from 0.84 to 1.0, through the filter) is not an abrupt
    # change against a frozen sample: the relay releases after t_hold.
    assert log[-1, 1] == 0.0
    assert armed[-1, 0] < armed[0, 0] + 1.0 + 0.1


def test_ted749_abrupt_change_between_consecutive_samples():
    model = BlendModel(ia_pq=0.9, iq_pq=0.0)
    relay = Ted749Controller(['1'], t_hold=1.0, buses={'1': 'B1'})
    # In-band step of 0.12 pu: armed by the abrupt-change criterion.
    log = simulate(relay, model, lambda t: 0.88 if t >= 0.5 else 1.0, 0.6)
    assert log[-1, 1] > 0.0 and relay.v_pre['1'] == pytest.approx(1.0)
