# -*- coding: utf-8 -*-
"""
LVRT limit cycle of a single pv_pq_ss inverter: PO 12.3 vs TED/749.

    vsource (bus 1) ---- line, X = 0.3 pu ---- (bus 2) PV

Same network and PV as test_lvrt.py: the PV absorbs q = -0.3 pu in PQ mode
(a voltage-control setpoint). The source dips only slightly, to 0.92 pu.

PO 12.3 relay:

1. PQ mode: absorbing q pulls V below 0.85 -> LVRT on
2. LVRT mode: absorption stops, V rises to ~0.92, above 0.9 -> LVRT off
3. PQ mode again: absorption resumes, V falls below 0.85 -> LVRT on ...

for as long as the dip lasts. Neither mode has an equilibrium inside its own
region, so the 0.85/0.9 hysteresis cannot stop it.

TED/749 relay: the reactive current is incremental to the pre-disturbance
one (here the -0.3 pu absorption), so arming does not remove the absorption
abruptly, and the 5 s time latch keeps it armed: no cycle.

The same PV is simulated twice, once per law, each with its own ``frt`` block.
"""
import matplotlib.pyplot as plt
import numpy as np
from pydae.bps import BpsBuilder
from pydae.bps.discrete import DiscreteOrchestrator
from pydae.core import Builder, Model


def simulate(law):
    name = f"test_lvrt_chatter_{law}"
    data = {
        "system": {"name": name, "S_base": 100e6,
                   "K_p_agc": 0.0, "K_i_agc": 0.0, "K_xif": 1e-6},
        "buses": [{"name": "1", "P_W": 0.0, "Q_var": 0.0, "U_kV": 20.0},
                  {"name": "2", "P_W": 0.0, "Q_var": 0.0, "U_kV": 20.0}],
        "lines": [{"bus_j": "1", "bus_k": "2", "X_pu": 0.3, "R_pu": 0.01,
                   "Bs_pu": 1e-6, "S_mva": 10}],
        "pvs": [{"type": "pv_pq_ss", "bus": "2", "S_n": 10e6, "I_max": 1.2,
                 "p_s_ppc": 0.3, "q_s_ppc": -0.3, "frt": {"law": law}}],
        "sources": [{"type": "vsource", "bus": "1"}],
    }

    # build
    grid = BpsBuilder(data)
    grid.construct(name)
    Builder(grid.sys_dict, target="ctypes", sparse=False).build()

    # initialise
    model = Model(name)
    model.Dt = 0.001
    model.ini({}, grid.dae["xy_0_dict"])

    # simulate: discrete part, then continuous part, every step
    disc = DiscreteOrchestrator.from_model(model)
    times = np.arange(model.Dt, 1.5, model.Dt)
    log = []
    for t in times:
        # source dips to 0.92 pu from 0.5 s to 1.0 s (10 ms recovery ramp)
        model.set_value("v_ref_1", np.interp(t, [0.499, 0.5, 1.0, 1.01],
                                                [1.0, 0.92, 0.92, 1.0]))
        disc.step(model, t)
        model.run(t, {})
        log.append(disc.report["pvs"]["2"])
    model.post()

    mode = np.array([r["mode"] for r in log])
    print(f"{law}: LVRT mode switched {int(np.abs(np.diff(mode)).sum())} times")
    return times, model, log


results = {law: simulate(law) for law in ["po123", "ted749"]}

# plot: one column per law
fig, axes = plt.subplots(3, 2, figsize=(11, 7), sharex=True, sharey="row")
for col, (law, (times, model, log)) in enumerate(results.items()):
    ax = axes[:, col]
    ax[0].set_title(law)
    ax[0].plot(model.Time, model.get_values("V_2"))
    ax[0].axhline(0.85, ls="--", c="k", lw=0.8)
    ax[0].axhline(0.90, ls=":", c="k", lw=0.8)
    ax[1].step(times, [r["mode"] for r in log], where="post", label="mode (latched)")
    ax[1].plot(times, [r["lvrt_ext"] for r in log], label="lvrt_ext")
    ax[2].plot(times, [r["i_sr_ref"] for r in log], label="i_sr_ref")
    ax[2].plot(times, [r["i_sa_ref"] for r in log], label="i_sa_ref")
    ax[2].plot(model.Time, model.get_values("q_s_2"), label="q_s")
    ax[2].plot(model.Time, model.get_values("p_s_2"), label="p_s")
    ax[2].set_xlabel("Time (s)")
axes[0, 0].set_ylabel("V_2 (pu)")
axes[1, 0].set_ylabel("LVRT")
axes[2, 0].set_ylabel("Currents / powers (pu)")
axes[1, 1].legend()
axes[2, 1].legend()
for ax in axes.flat:
    ax.grid(True)
    ax.set_xlim(0.45, 1.1)
fig.tight_layout()
fig.savefig("test_lvrt_chatter.svg")

# zoom on a few cycles
for ax in axes.flat:
    ax.set_xlim(0.6, 0.65)
fig.savefig("test_lvrt_chatter_zoom.svg")
