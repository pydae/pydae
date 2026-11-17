# -*- coding: utf-8 -*-
r"""
Simple open-loop plant power controller (SPPC), continuous version.

A minimal, **open-loop** plant-level controller: it exposes two plant setpoints
``p_poi_ref`` / ``q_poi_ref`` and dispatches them to the active/reactive-power
setpoints (``p_s_ppc`` / ``q_s_ppc``) of a configured list of PV and BESS
converters. There is **no feedback** — it does not read the POI power.

In this version the dispatch is **algebraic and instantaneous**: each
converter's ``p_s_ppc_{conv}`` / ``q_s_ppc_{conv}`` is promoted from an input to
an algebraic variable driven by the plant setpoint. For the sampled
(centralized, ~200 ms) dispatch with a low-voltage freeze, use
:mod:`pydae.bps.ppcs.sppc_d` (``type: "sppc_d"``).

Declared as a ``ppcs`` entry in the HJSON::

    ppcs: [{
        type: "sppc",
        name: "POI",
        pvs:  ["LV0101", "LV0102"],   // pv_pq_ss converter names
        bess: ["BESS01", "BESS02"],   // bess_pq_ss converter names
        p_poi_ref: 1.0,               // initial plant active setpoint (pu)
        q_poi_ref: 0.0,               // initial plant reactive setpoint (pu)
        share: false                  // false: broadcast; true: split by count
    }]

**Dispatch law.** With ``share=false`` (default) every converter's setpoint is
set to the plant reference (``p_s_ppc = p_poi_ref``): since each ``p_s_ppc`` is
per-unit of that converter's own rating, the plant then produces ``p_poi_ref``
per-unit of total capacity. With ``share=true`` the reference is split equally,
``p_s_ppc = p_poi_ref / N``.

.. math::

    0 &= k\,p_{poi,ref} - p_{s,ppc,i} \\
    0 &= k\,q_{poi,ref} - q_{s,ppc,i}, \qquad k = 1 \text{ or } 1/N

There is no low-voltage freeze here: a sample-and-hold is not expressible as
an algebraic equation. Use ``sppc_d`` when the plant controller must not fight
the converters' fault ride-through.
"""


def descriptions():
    """Single source of truth for SPPC inputs and algebraic variables."""
    d = []
    d += [{"type": "Input", "tex": "p_{poi,ref}", "data": "p_poi_ref",
           "model": "p_poi_ref", "default": 1.0,
           "description": "Plant active-power setpoint (dispatched to converters)",
           "units": "pu"}]
    d += [{"type": "Input", "tex": "q_{poi,ref}", "data": "q_poi_ref",
           "model": "q_poi_ref", "default": 0.0,
           "description": "Plant reactive-power setpoint (dispatched to converters)",
           "units": "pu"}]
    d += [{"type": "Flag", "tex": "share", "data": "share", "model": "-",
           "default": False,
           "description": "False: broadcast the setpoint; True: split it by converter count",
           "units": "-"}]
    d += [{"type": "Algebraic State", "tex": "p_{s,ppc}", "data": "-",
           "model": "p_s_ppc_{conv}", "default": 1.0,
           "description": "Converter active-power setpoint, promoted from input",
           "units": "pu"}]
    d += [{"type": "Algebraic State", "tex": "q_{s,ppc}", "data": "-",
           "model": "q_s_ppc_{conv}", "default": 0.0,
           "description": "Converter reactive-power setpoint, promoted from input",
           "units": "pu"}]
    return d


def converters_of(dae, data, name):
    """The converters an SPPC entry drives, checked against the built devices.

    Converters must already be built (``add_ppcs`` runs after ``add_pvs``), so a
    misspelt name is reported here instead of silently creating a new input.
    """
    converters = list(data.get('pvs', [])) + list(data.get('bess', []))
    for conv in converters:
        if f'p_s_ppc_{conv}' not in dae['u_ini_dict']:
            raise ValueError(f"sppc '{name}': converter '{conv}' has no input "
                             f"'p_s_ppc_{conv}' (unknown name, or already driven "
                             f"by another controller).")
    return converters


def sppc(dae, data, name, backend):
    """Add the continuous SPPC *name* to the DAE system.

    Registers the plant setpoints ``p_poi_ref`` / ``q_poi_ref`` (names overridable
    via ``p_ref_name`` / ``q_ref_name``) as runtime inputs and promotes every
    configured converter's ``p_s_ppc`` / ``q_s_ppc`` to an algebraic variable
    equal to the (broadcast or shared) setpoint.
    """
    p_ref_name = data.get('p_ref_name', 'p_poi_ref')
    q_ref_name = data.get('q_ref_name', 'q_poi_ref')
    p_poi_ref = backend.symbols(p_ref_name)
    q_poi_ref = backend.symbols(q_ref_name)

    p_ref_0 = data.get('p_poi_ref', 1.0)
    q_ref_0 = data.get('q_poi_ref', 0.0)
    for d, val in ((p_ref_name, p_ref_0), (q_ref_name, q_ref_0)):
        dae['u_ini_dict'].update({d: val})
        dae['u_run_dict'].update({d: val})

    # Expose the setpoints as outputs too (observable via GET /measurements) and,
    # importantly, anchor the input symbols in the expression graph.
    dae['h_dict'].update({p_ref_name: p_poi_ref, q_ref_name: q_poi_ref})

    converters = converters_of(dae, data, name)
    k = 1.0 / len(converters) if data.get('share', False) and converters else 1.0

    for conv in converters:
        p_s_ppc = backend.symbols(f'p_s_ppc_{conv}')
        q_s_ppc = backend.symbols(f'q_s_ppc_{conv}')

        dae['g'] += [k * p_poi_ref - p_s_ppc, k * q_poi_ref - q_s_ppc]
        dae['y_ini'] += [p_s_ppc, q_s_ppc]
        dae['y_run'] += [p_s_ppc, q_s_ppc]

        # promoted: no longer inputs
        for key in (str(p_s_ppc), str(q_s_ppc)):
            dae['u_ini_dict'].pop(key, None)
            dae['u_run_dict'].pop(key, None)

        dae['xy_0_dict'].update({str(p_s_ppc): k * p_ref_0,
                                 str(q_s_ppc): k * q_ref_0})
