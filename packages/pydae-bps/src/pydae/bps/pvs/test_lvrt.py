# -*- coding: utf-8 -*-
"""
LVRT of a single pv_pq_ss inverter.

    vsource (bus 1) ---- line ---- (bus 2) PV

Same network and PV as test_lvrt_chatter.py (the PV absorbs q = -0.3 pu in
PQ mode). The source voltage dips to 0.7 pu at t = 1 s and recovers at
t = 1.15-1.16 s: LVRT switches on once, the reactive current settles on the
PO 12.3 curve with V = 0.77 pu, well below the 0.9 pu exit, and LVRT switches
off on recovery. No limit cycle.
The PV's grid code is set per device in its ``frt`` block. The time loop only
calls the discrete orchestrator and then the continuous solver.
"""
import matplotlib.pyplot as plt
import numpy as np
from pydae.bps import BpsBuilder
from pydae.bps.discrete import DiscreteOrchestrator
from pydae.core import Builder, Model

data = {
    "system": {"name": "test_lvrt", "S_base": 100e6,
               "K_p_agc": 0.0, "K_i_agc": 0.0, "K_xif": 1e-6},
    "buses": [{"name": "1", "P_W": 0.0, "Q_var": 0.0, "U_kV": 20.0},
              {"name": "2", "P_W": 0.0, "Q_var": 0.0, "U_kV": 20.0}],
    "lines": [{"bus_j": "1", "bus_k": "2", "X_pu": 0.3, "R_pu": 0.01,
               "Bs_pu": 1e-6, "S_mva": 10}],
    "pvs": [{"type": "pv_pq_ss", "bus": "2", "S_n": 10e6, "I_max": 1.2,
             "p_s_ppc": 0.3, "q_s_ppc": -0.3, "frt": {"law": "po123"}}],
    "sources": [{"type": "vsource", "bus": "1"}],
}

# build
grid = BpsBuilder(data)
grid.construct("test_lvrt")
Builder(grid.sys_dict, target="ctypes", sparse=False).build()

# initialise
model = Model("test_lvrt")
model.Dt = 0.001
model.ini({}, grid.dae["xy_0_dict"])

# simulate: discrete part, then continuous part, every step
disc = DiscreteOrchestrator.from_model(model)
times = np.arange(model.Dt, 3.0, model.Dt)
log = []
for t in times:
    # fault: source dips to 0.7 pu, recovers with a 10 ms ramp (a one-step
    # jump back to 1.0 pu is too large for the fixed-step Newton)
    model.set_value("v_ref_1", np.interp(t, [0.999, 1.0, 1.15, 1.16],
                                            [1.0, 0.7, 0.7, 1.0]))
    disc.step(model, t)
    model.run(t, {})
    log.append(disc.report["pvs"]["2"])
model.post()

# plot
fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
axes[0].plot(model.Time, model.get_values("V_2"))
axes[0].set_ylabel("V_2 (pu)")
axes[1].plot(model.Time, model.get_values("p_s_2"), label="p_s")
axes[1].plot(model.Time, model.get_values("q_s_2"), label="q_s")
axes[1].set_ylabel("Power (pu)")
axes[1].legend()
axes[2].plot(times, [r["lvrt_ext"] for r in log], label="lvrt_ext")
axes[2].plot(times, [r["i_sr_ref"] for r in log], label="i_sr_ref")
axes[2].plot(times, [r["i_sa_ref"] for r in log], label="i_sa_ref")
axes[2].set_xlabel("Time (s)")
axes[2].legend()
for ax in axes:
    ax.grid(True)
fig.tight_layout()
fig.savefig("test_lvrt.svg")
