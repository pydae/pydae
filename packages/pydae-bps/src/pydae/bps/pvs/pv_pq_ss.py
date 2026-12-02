# -*- coding: utf-8 -*-
r"""
PV inverter with VRT and optional state-space p/q reference filter.

Combines the VRT blending and soft saturation of ``pv_dq_vrt`` with the
optional state-space low-pass filter for active/reactive power references from
``pv_dq_ss``.  No DC-link, PV-array physics, or L-filter — the model is purely
algebraic in p/q injection, and its only dynamic states are those of the
optional SS filter.

Unlike ``pv_dq_vrt``, the LVRT trigger has **no ramp state**: ``lvrt_ext``
enters the blend directly.  The commutation is rate-limited outside the DAE
instead, by the discrete relay in :mod:`pydae.bps.utils.frt` (re-exported
below), which steps ``lvrt_ext`` toward its target once per time step.  Keeping
it out of the DAE means the relay's hysteresis and rate limit can be retuned
without rebuilding the model.

**Auxiliary equations**

$$v_{sr} = V \cos(\theta), \quad v_{si} = V \sin(\theta)$$
$$v_{sq\_mag} = v_{sr}^2 + v_{si}^2 + \epsilon$$
$$v_m = \sqrt{v_{sq\_mag}}$$

**Dynamic equations**

Optional state-space filter for p/q references (active when ``A_pq`` or
``A_p`` are supplied in data_dict):

$$\dot{x} = A_{pq}\, x + B_{pq} \begin{bmatrix} p_{s,ppc} \\ q_{s,ppc} \end{bmatrix}$$
$$\begin{bmatrix} p_{s,ppc,d} \\ q_{s,ppc,d} \end{bmatrix} =
C_{pq}\, x + D_{pq} \begin{bmatrix} p_{s,ppc} \\ q_{s,ppc} \end{bmatrix}$$

**Q-V droop**

Reactive power absorbed in proportion to the overvoltage, so the inverter
supports the terminal voltage.  With the default $K_{qv} = 0$ the term
vanishes and the fixed reference is used unchanged:

$$q_{s,ppc,droop} = q_{s,ppc,d} + K_{qv}\,(V_{qref} - v_m)$$

**Current references (PQ mode)**

$$i_{sr,pq} = \frac{p_{s,ppc,d}\, v_{sr} + q_{s,ppc,droop}\, v_{si}}{v_{sq\_mag}}$$
$$i_{si,pq} = \frac{p_{s,ppc,d}\, v_{si} - q_{s,ppc,droop}\, v_{sr}}{v_{sq\_mag}}$$

**Current references (arbitrary mode)**

$$i_{sr,ar} = \frac{i_{sa,ref}\, v_{sr} + i_{sr,ref}\, v_{si}}{v_m}$$
$$i_{si,ar} = \frac{i_{sa,ref}\, v_{si} - i_{sr,ref}\, v_{sr}}{v_m}$$

**Blending and soft saturation**

$$i_{sr,nosat} = (1 - \text{lvrt\_ext})\, i_{sr,pq} + \text{lvrt\_ext}\cdot i_{sr,ar}$$
$$i_{si,nosat} = (1 - \text{lvrt\_ext})\, i_{si,pq} + \text{lvrt\_ext}\cdot i_{si,ar}$$
$$i_{mod} = \sqrt{i_{sr,nosat}^2 + i_{si,nosat}^2 + \epsilon}$$
$$i_{mod,sat} = \tfrac{1}{2}\!\left(i_{mod} + I_{max}
    - \sqrt{(i_{mod} - I_{max})^2 + \epsilon}\right)$$

**Algebraic equations**

$$0 = v_{sr} i_{sr} + v_{si} i_{si} - p_s$$
$$0 = v_{si} i_{sr} - v_{sr} i_{si} - q_s$$
"""
import io

import numpy as np
import sympy as sym  # noqa: F401 – used by symbolic_dev()


def descriptions():
    """Single source of truth for model parameters, inputs, states, and outputs."""
    descriptions_list = []

    # Parameters
    descriptions_list += [
        {"type": "Parameter", "tex": "S_n", "data": "S_n", "model": "S_n",
         "default": 1e6, "description": "Nominal power", "units": "VA"}]
    descriptions_list += [
        {"type": "Parameter", "tex": "I_{max}", "data": "I_max",
         "model": "I_max", "default": 1.2,
         "description": "Maximum current magnitude", "units": "pu"}]
    descriptions_list += [
        {"type": "Parameter", "tex": "\\epsilon", "data": "Epsilon",
         "model": "Epsilon", "default": 1e-8,
         "description": "Regularization for soft saturation", "units": "-"}]
    descriptions_list += [
        {"type": "Parameter", "tex": "K_{qv}", "data": "K_qv",
         "model": "K_qv", "default": 0.0,
         "description": "Q-V droop gain (reactive absorbed per pu overvoltage)",
         "units": "pu/pu"}]
    descriptions_list += [
        {"type": "Parameter", "tex": "V_{qref}", "data": "V_qref",
         "model": "V_qref", "default": 1.0,
         "description": "Q-V droop reference voltage", "units": "pu"}]

    # Inputs
    descriptions_list += [
        {"type": "Input", "tex": "p_{s,ppc}", "data": "p_s_ppc",
         "model": "p_s_ppc", "default": 1.0,
         "description": "Active power reference from PPC", "units": "pu"}]
    descriptions_list += [
        {"type": "Input", "tex": "q_{s,ppc}", "data": "q_s_ppc",
         "model": "q_s_ppc", "default": 0.0,
         "description": "Reactive power reference from PPC", "units": "pu"}]
    descriptions_list += [
        {"type": "Input", "tex": "\\text{lvrt}_{\\text{ext}}",
         "data": "lvrt_ext", "model": "lvrt_ext", "default": 0.0,
         "description": "External LVRT trigger", "units": "-"}]
    descriptions_list += [
        {"type": "Input", "tex": "i_{sa,ref}", "data": "i_sa_ref",
         "model": "i_sa_ref", "default": 0.0,
         "description": "Active current reference (arbitrary mode)",
         "units": "pu"}]
    descriptions_list += [
        {"type": "Input", "tex": "i_{sr,ref}", "data": "i_sr_ref",
         "model": "i_sr_ref", "default": 0.0,
         "description": "Reactive current reference (arbitrary mode)",
         "units": "pu"}]

    # Dynamic States
    descriptions_list += [
        {"type": "Dynamic State", "tex": "x_{pq}", "data": "",
         "model": "x_pq", "default": "",
         "description": "State-space filter states (when A_pq/A_p provided)",
         "units": "-"}]

    # Algebraic States
    descriptions_list += [
        {"type": "Algebraic State", "tex": "p_s", "data": "",
         "model": "p_s", "default": "",
         "description": "Injected active power", "units": "pu"}]
    descriptions_list += [
        {"type": "Algebraic State", "tex": "q_s", "data": "",
         "model": "q_s", "default": "",
         "description": "Injected reactive power", "units": "pu"}]

    # Outputs
    descriptions_list += [
        {"type": "Output", "tex": "i_{mod}", "data": "",
         "model": "i_mod", "default": "",
         "description": "Current magnitude before saturation", "units": "pu"}]
    descriptions_list += [
        {"type": "Output", "tex": "i_{mod,sat}", "data": "",
         "model": "i_mod_sat", "default": "",
         "description": "Saturated current magnitude", "units": "pu"}]

    return descriptions_list


def pv_pq_ss(grid, name, bus_name, data_dict):
    r"""
    PV inverter with VRT and optional state-space p/q reference filter.

    The model is a grid-following inverter in stationary (r-i) coordinates
    whose inner current loops are ideal (algebraic).  Power references from
    the PPC can optionally pass through a state-space low-pass filter before
    driving the current references.  An LVRT trigger ramps the operating mode
    from PQ to arbitrary current injection.  Current magnitude is limited via a
    smooth saturation.

    Parameters
    ----------
    grid : BpsBuilder
        Builder instance.
    name : str
        Unique instance identifier (e.g. ``"1"``).
    bus_name : str
        Bus the inverter is connected to.
    data_dict : dict
        User-supplied parameters.  Optionally contains ``A_pq``/``B_pq``/
        ``C_pq``/``D_pq`` (MIMO filter) *or* ``A_p``/``B_p``/``C_p``/``D_p``
        (SISO P filter, optionally ``A_q``/``B_q``/``C_q``/``D_q`` for Q).

    Returns
    -------
    p_W : expression
        Active power injection in watts.
    q_var : expression
        Reactive power injection in vars.
    """
    backend = grid.backend
    sin = backend.sin
    cos = backend.cos

    # 1. Fetch defaults
    meta = descriptions()
    default_map = {
        item["data"]: item["default"]
        for item in meta if "data" in item and item["data"]
    }

    # 2. Bus voltages
    V_s = backend.symbols(f"V_{bus_name}")
    theta_s = backend.symbols(f"theta_{bus_name}")

    # 3. Inputs
    p_s_ppc = backend.symbols(f"p_s_ppc_{name}")
    q_s_ppc = backend.symbols(f"q_s_ppc_{name}")
    lvrt_ext = backend.symbols(f"lvrt_ext_{name}")
    i_sa_ref = backend.symbols(f"i_sa_ref_{name}")
    i_sr_ref = backend.symbols(f"i_sr_ref_{name}")

    # 4. LVRT blend signal – lvrt_ext is fed through directly (no ramp lag)

    # 5. Algebraic states
    p_s = backend.symbols(f"p_s_{name}")
    q_s = backend.symbols(f"q_s_{name}")

    # 6. Parameters
    S_n = backend.symbols(f"S_n_{name}")
    I_max = backend.symbols(f"I_max_{name}")
    Epsilon = backend.symbols(f"Epsilon_{name}")
    K_qv = backend.symbols(f"K_qv_{name}")        # Q-V droop gain (pu Q per pu V)
    V_qref = backend.symbols(f"V_qref_{name}")    # droop reference voltage (pu)

    # 7. Optional state-space filter for p/q references
    from pydae.bps.utils.ss_num2sym import ss_num2sym

    def _replace(expr, old, new):
        if backend.use_casadi:
            import casadi as ca
            return ca.substitute(expr, old, new)
        return expr.replace(old, new)

    def _to_list(mat):
        if backend.use_casadi:
            return [mat[i, 0] for i in range(mat.shape[0])]
        return list(mat)

    # 7a. P reference: the plant command plus, if a 'pfr' / 'si' function is nested
    # in this entry, its frequency / inertial response (measured at this converter's bus)
    p_s_in = p_s_ppc
    if "pfr" in data_dict:
        from pydae.bps.pfrs.pfrs import add_pfr
        p_s_in = p_s_ppc + add_pfr(grid.dae, data_dict["pfr"], name, backend, default_bus=bus_name)
    if "si" in data_dict:                    # synthetic inertia, on the same bus PMU
        from pydae.bps.sis.sis import add_si
        p_s_in = p_s_in + add_si(grid.dae, data_dict["si"], name, backend, default_bus=bus_name)

    p_s_ppc_d = p_s_in
    q_s_ppc_d = q_s_ppc

    if "A_pq" in data_dict:
        A_pq = np.array(data_dict["A_pq"])
        B_pq = np.array(data_dict["B_pq"])
        C_pq = np.array(data_dict["C_pq"])
        D_pq = np.array(data_dict["D_pq"])

        sys_pq = ss_num2sym(f"pq_{name}", A_pq, B_pq, C_pq, D_pq, backend=backend)
        sys_pq["dx"] = _replace(sys_pq["dx"], sys_pq["u"][0, 0], p_s_in)
        sys_pq["dx"] = _replace(sys_pq["dx"], sys_pq["u"][1, 0], q_s_ppc)
        sys_pq["z_evaluated"] = _replace(sys_pq["z_evaluated"], sys_pq["u"][0, 0], p_s_in)
        sys_pq["z_evaluated"] = _replace(sys_pq["z_evaluated"], sys_pq["u"][1, 0], q_s_ppc)

        p_s_ppc_d = sys_pq["z_evaluated"][0, 0]
        q_s_ppc_d = sys_pq["z_evaluated"][1, 0]

        grid.dae["f"] += _to_list(sys_pq["dx"])
        grid.dae["x"] += _to_list(sys_pq["x"])
        grid.dae["params_dict"].update(sys_pq["params_dict"])

    elif "A_p" in data_dict:
        A_p = np.array(data_dict["A_p"])
        B_p = np.array(data_dict["B_p"])
        C_p = np.array(data_dict["C_p"])
        D_p = np.array(data_dict["D_p"])

        sys_p = ss_num2sym(f"p_{name}", A_p, B_p, C_p, D_p, backend=backend)
        sys_p["dx"] = _replace(sys_p["dx"], sys_p["u"][0, 0], p_s_in)
        sys_p["z_evaluated"] = _replace(sys_p["z_evaluated"], sys_p["u"][0, 0], p_s_in)

        p_s_ppc_d = sys_p["z_evaluated"][0, 0]

        grid.dae["f"] += _to_list(sys_p["dx"])
        grid.dae["x"] += _to_list(sys_p["x"])
        grid.dae["params_dict"].update(sys_p["params_dict"])

        A_q = np.array(data_dict.get("A_q", A_p))
        B_q = np.array(data_dict.get("B_q", B_p))
        C_q = np.array(data_dict.get("C_q", C_p))
        D_q = np.array(data_dict.get("D_q", D_p))

        sys_q = ss_num2sym(f"q_{name}", A_q, B_q, C_q, D_q, backend=backend)
        sys_q["dx"] = _replace(sys_q["dx"], sys_q["u"][0, 0], q_s_ppc)
        sys_q["z_evaluated"] = _replace(sys_q["z_evaluated"], sys_q["u"][0, 0], q_s_ppc)

        q_s_ppc_d = sys_q["z_evaluated"][0, 0]

        grid.dae["f"] += _to_list(sys_q["dx"])
        grid.dae["x"] += _to_list(sys_q["x"])
        grid.dae["params_dict"].update(sys_q["params_dict"])

    # 8. Grid voltages in stationary (r-i) frame
    v_sr = V_s * cos(theta_s)
    v_si = V_s * sin(theta_s)
    v_sq_mag = v_sr**2 + v_si**2 + Epsilon
    v_m = backend.sqrt(v_sq_mag)

    # 8b. Q-V droop: as the terminal voltage rises above V_qref the inverter
    # absorbs reactive power (grid-code voltage support). With K_qv = 0 (default)
    # this term vanishes and the model reduces to the fixed-reference behaviour.
    # V_qref should be seeded to the equilibrium voltage so the droop contributes
    # nothing at the operating point (load flow preserved).
    q_s_ppc_droop = q_s_ppc_d + K_qv * (V_qref - v_m)

    # 9. PQ-mode current references (use filtered + droop-adjusted references)
    i_sr_pq = (p_s_ppc_d * v_sr + q_s_ppc_droop * v_si) / v_sq_mag
    i_si_pq = (p_s_ppc_d * v_si - q_s_ppc_droop * v_sr) / v_sq_mag

    # 10. Arbitrary-mode current references
    i_sr_ar = (i_sa_ref * v_sr + i_sr_ref * v_si) / v_m
    i_si_ar = (i_sa_ref * v_si - i_sr_ref * v_sr) / v_m

    # 11. Blend via LVRT trigger (fed directly, no ramp dynamics)
    i_sr_nosat = (1.0 - lvrt_ext) * i_sr_pq + lvrt_ext * i_sr_ar
    i_si_nosat = (1.0 - lvrt_ext) * i_si_pq + lvrt_ext * i_si_ar

    # 12. Soft saturation
    i_mod = backend.sqrt(i_sr_nosat**2 + i_si_nosat**2 + Epsilon)
    i_mod_sat = 0.5 * (i_mod + I_max - backend.sqrt(
        (i_mod - I_max)**2 + Epsilon
    ))
    ratio = i_mod_sat / i_mod
    i_sr = i_sr_nosat * ratio
    i_si = i_si_nosat * ratio

    # 13. Injected power
    g_p_s = v_sr * i_sr + v_si * i_si - p_s
    g_q_s = v_si * i_sr - v_sr * i_si - q_s

    # 14. Assembly – algebraic injection equations
    grid.dae["g"] += [g_p_s, g_q_s]
    grid.dae["y_ini"] += [p_s, q_s]
    grid.dae["y_run"] += [p_s, q_s]

    # 15. Inputs
    p_s_ppc_val = data_dict.get("p_s_ppc", default_map.get("p_s_ppc", 1.0))
    q_s_ppc_val = data_dict.get("q_s_ppc", default_map.get("q_s_ppc", 0.0))

    grid.dae["u_ini_dict"].update({str(p_s_ppc): p_s_ppc_val})
    grid.dae["u_run_dict"].update({str(p_s_ppc): p_s_ppc_val})

    grid.dae["u_ini_dict"].update({str(q_s_ppc): q_s_ppc_val})
    grid.dae["u_run_dict"].update({str(q_s_ppc): q_s_ppc_val})

    grid.dae["u_ini_dict"].update({str(lvrt_ext): 0.0})
    grid.dae["u_run_dict"].update({str(lvrt_ext): 0.0})

    grid.dae["u_ini_dict"].update({str(i_sa_ref): 0.0})
    grid.dae["u_run_dict"].update({str(i_sa_ref): 0.0})

    grid.dae["u_ini_dict"].update({str(i_sr_ref): 0.0})
    grid.dae["u_run_dict"].update({str(i_sr_ref): 0.0})

    # 16. Parameters
    S_n_val = data_dict.get("S_n", default_map.get("S_n", 1e6))
    I_max_val = data_dict.get("I_max", default_map.get("I_max", 1.2))
    Epsilon_val = data_dict.get("Epsilon", default_map.get("Epsilon", 1e-8))

    K_qv_val = data_dict.get("K_qv", default_map.get("K_qv", 0.0))
    V_qref_val = data_dict.get("V_qref", default_map.get("V_qref", 1.0))

    grid.dae["params_dict"].update({str(S_n): S_n_val})
    grid.dae["params_dict"].update({str(I_max): I_max_val})
    grid.dae["params_dict"].update({str(Epsilon): Epsilon_val})
    grid.dae["params_dict"].update({str(K_qv): K_qv_val})
    grid.dae["params_dict"].update({str(V_qref): V_qref_val})

    # 17. Initialization hints
    grid.dae["xy_0_dict"].update({str(p_s): p_s_ppc_val})
    grid.dae["xy_0_dict"].update({str(q_s): q_s_ppc_val})

    # 18. Outputs
    grid.dae["h_dict"].update({f"p_s_{name}": p_s})
    grid.dae["h_dict"].update({f"q_s_{name}": q_s})
    grid.dae["h_dict"].update({f"i_mod_{name}": i_mod})
    grid.dae["h_dict"].update({f"i_mod_sat_{name}": i_mod_sat})
    grid.dae["h_dict"].update({f"q_s_ppc_droop_{name}": q_s_ppc_droop})

    # 19. Discrete-domain declaration: read back by the discrete orchestrator
    # (pydae.bps.discrete) to build this device's PvPqSsDiscrete. ``frt`` is the
    # per-device grid-code block from the hjson, e.g. {law: "ted749", K_1: 3}.
    grid.dae.setdefault("discrete", {}).setdefault("pvs", []).append(
        {"type": "pv_pq_ss", "name": name, "bus": bus_name,
         "frt": dict(data_dict.get("frt", {}))})

    p_W = p_s * S_n
    q_var = q_s * S_n

    return p_W, q_var


# =============================================================================
# Runtime fault-ride-through (FRT) control
# =============================================================================
# The discrete grid-code ride-through relay is shared grid-following-converter
# behaviour (pv_pq_ss inverters and bess_pq_ss VSCs expose the same
# ``lvrt_ext_`` / ``i_sr_ref_`` / ``i_sa_ref_`` interface), so it is defined once
# in pydae.bps.utils.frt and re-exported here (and by bess_pq_ss). Import from
# either model, or from pydae.bps.utils.frt directly.
from pydae.bps.utils.frt import (  # noqa: E402,F401  (re-export)
    VrtController,
    iq_po123,
    make_discrete_controller,
    make_relay,
    vrt,
)


class PvPqSsDiscrete:
    """Discrete-domain part of ONE ``pv_pq_ss`` inverter.

    Built by the pvs family orchestrator (:mod:`pydae.bps.pvs.pvs_discrete`)
    from the device's declaration in ``sys_dict['discrete']['pvs']``. Today its
    only discrete mode is fault ride-through: it owns one FRT relay whose grid
    code comes from the device's own ``frt`` hjson block::

        pvs: [{type: "pv_pq_ss", bus: "2", frt: {law: "ted749", K_1: 3.0}}]

    ``law`` is ``"po123"`` or ``"ted749"``; the remaining keys are that relay's
    tunables. Without a ``frt`` block (or without ``law`` in it) the
    orchestrator-wide default is used (``DiscreteOrchestrator.from_model(model,
    law=...)``, itself defaulting to ``"po123"``). Orchestrator-wide tunables
    apply only to devices on the default law, since the two laws take
    different parameters.
    """
    level = "low"      # local fast control: every solver step

    def __init__(self, name, bus, frt=None, law="po123", **defaults):
        cfg = dict(frt or {})
        dev_law = cfg.pop("law", law)
        params = {**defaults, **cfg} if dev_law == law else cfg
        self.name, self.bus, self.law = name, bus, dev_law
        self.relay = make_relay(dev_law, [name], buses={name: bus}, **params)

    def sync(self, model):
        self.relay.sync(model)

    def fault_response(self, gain=0.5):
        """This device's FaultManager callback, following its own ``frt`` law."""
        return self.relay.fault_response(gain=gain)

    def step(self, model, t=None):
        """Run the device's discrete part once; returns a small status report.

        ``mode`` is the relay's latched decision (1 = LVRT, 0 = PQ) before the
        rate limit; ``lvrt_ext`` is the ramped value actually sent to the model.
        """
        n = self.relay.step(model, t)
        latch = getattr(self.relay, "target", None) or self.relay.active
        return {"lvrt": bool(n),
                "mode": float(latch[self.name]),
                "lvrt_ext": self.relay.lvrt_level[self.name],
                "i_sr_ref": self.relay.iq_level[self.name],
                "i_sa_ref": getattr(self.relay, "ia_level", {}).get(self.name, 0.0)}


# =============================================================================
# Sphinx Documentation Auto-Generator
# =============================================================================
def dict_list_to_aligned_markdown_table(data: list[dict]) -> str:
    if not data or not isinstance(data, list):
        return ""
    dict_data = [item for item in data if isinstance(item, dict)]
    if not dict_data:
        return ""

    all_headers = []
    header_set = set()
    for row_dict in dict_data:
        for key in row_dict.keys():
            if key not in header_set:
                header_set.add(key)
                all_headers.append(key)

    max_widths = {header: len(header) for header in all_headers}
    for row_dict in dict_data:
        for header in all_headers:
            max_widths[header] = max(
                max_widths[header], len(str(row_dict.get(header, "")))
            )

    output = io.StringIO()
    padded_headers = [
        header.ljust(max_widths[header]) for header in all_headers
    ]
    output.write("| " + " | ".join(padded_headers) + " |\n")
    separators = ["-" * max_widths[header] for header in all_headers]
    output.write("| " + " | ".join(separators) + " |\n")

    for row_dict in dict_data:
        padded_values = [
            str(row_dict.get(header, "")).ljust(max_widths[header])
            for header in all_headers
        ]
        output.write("| " + " | ".join(padded_values) + " |\n")

    return output.getvalue().strip()


def generate_sphinx_tables():
    docs = ""
    categories = [
        "Parameter", "Input", "Dynamic State", "Algebraic State", "Output"
    ]
    full_list = descriptions()

    for cat in categories:
        cat_list = [
            {k: v for k, v in item.items() if k != "type"}
            for item in full_list if item.get("type") == cat
        ]
        if cat_list:
            docs += f"\n### {cat}s\n\n"
            docs += dict_list_to_aligned_markdown_table(cat_list)
            docs += "\n"

    return docs


__doc__ += generate_sphinx_tables()


# =============================================================================
# Testing Block
# =============================================================================
def test_build():
    from pydae.bps import BpsBuilder
    from pydae.core import Builder

    grid = BpsBuilder("pv_pq_ss.hjson")
    grid.checker()
    grid.uz_jacs = False
    grid.construct("temp_pv_pq_ss")
    bld = Builder(grid.sys_dict, target="ctypes", sparse=False)
    bld.build()


def test_ini():
    from pydae.core import Model

    model = Model("temp_pv_pq_ss")
    model.ini({}, "xy_0.json")
    model.report_x()
    model.report_y()


def test_run():
    import matplotlib.pyplot as plt
    from pydae.core import Model

    model = Model("temp_pv_pq_ss")

    model.ini({"p_s_ppc_1": 0.5, "q_s_ppc_1": 0.0}, "xy_0.json")
    model.run(1.0, {})

    # Step in p reference
    model.run(5.0, {"p_s_ppc_1": 0.8})

    # LVRT trigger
    model.run(6.0, {"lvrt_ext_1": 1.0, "i_sa_ref_1": 0.5, "i_sr_ref_1": 0.3})
    model.run(8.0, {"lvrt_ext_1": 0.0})

    model.post()

    fig, axes = plt.subplots(3, 1, figsize=(8, 8))

    axes[0].plot(model.Time, model.get_values("p_s_1"), label="$p_s$")
    axes[0].set_ylabel("Active Power (pu)")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(model.Time, model.get_values("q_s_1"), label="$q_s$")
    axes[1].set_ylabel("Reactive Power (pu)")
    axes[1].legend()
    axes[1].grid(True)

    # lvrt_ext is an input fed straight into the blend (no ramp state), so the
    # interesting trace here is what the saturation does to the current.
    axes[2].plot(model.Time, model.get_values("i_mod_1"), label="$i_{mod}$")
    axes[2].plot(model.Time, model.get_values("i_mod_sat_1"), '--',
                 label="$i_{mod,sat}$")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Current magnitude (pu)")
    axes[2].legend()
    axes[2].grid(True)

    fig.tight_layout()
    fig.savefig("pv_pq_ss_response.svg")
    print("Test completed. Plot saved as 'pv_pq_ss_response.svg'.")


if __name__ == "__main__":
    test_build()
    test_ini()
