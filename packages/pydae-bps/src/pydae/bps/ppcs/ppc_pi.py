# -*- coding: utf-8 -*-
r"""
Plant power controller ``ppc_pi``: one PI on P and one on Q at the POI.

A minimal closed-loop plant controller. It measures the POI line flow, drives
it to the plant setpoints ``p_poi_ref`` / ``q_poi_ref`` with two independent PI
controllers, limits the commands and broadcasts them to every configured PV /
BESS converter. The integrators have **back-calculation anti-windup**.

Units: setpoints, POI measurement and commands are in pu of the plant base
:math:`P_b = \sum_i S_{n,i}` (the controlled converters' ratings). Each
converter receives the same command, which is pu of its own rating, so the
plant produces ``p_cmd`` pu of its total rating and the loop gain is about 1.

HJSON ``ppcs`` entry::

    ppcs: [{
        type: "ppc_pi", name: "POI",
        pvs:  ["PV1", "PV2"],        // pv converter names (need p_s_ppc_<name> inputs)
        bess: [],                    // bess_pq_ss converter names
        poi_line: "POI_GRID",        // monitored line at the POI (monitor: true)
        poi_sign: -1.0,              // +1 if p_line_pu_<poi_line> > 0 when the plant exports
        p_poi_ref: 0.8, q_poi_ref: 0.0,
        K_pp: 0.1, K_pi: 2.0, K_qp: 0.1, K_qi: 2.0,
        K_aw: 1.0,                   // anti-windup back-calculation gain
        p_max: 1.0, p_min: 0.0, q_max: 0.6, q_min: -0.6
    }]

Equations (Q is the same with ``q``)
------------------------------------
.. math::

    p_{poi} &= \sigma\, p_{line}\, S_{base}/P_b \\
    \varepsilon_p &= p^* - p_{poi} \\
    u_p &= K_{pp}\,\varepsilon_p + K_{pi}\,\xi_p \\
    0 &= \mathrm{sat}_{[p_{min},\,p_{max}]}(u_p) - p_{cmd} \\
    \dot\xi_p &= \varepsilon_p + K_{aw}\,(p_{cmd} - u_p) \\
    0 &= p_{cmd} - p_{s,ppc,i} \quad \forall i

While the command is not limited, :math:`p_{cmd} = u_p` and the PI is plain.
When it is limited, the back-calculation term pulls :math:`u_p` back to the
limit at a rate :math:`K_{pi} K_{aw}` (1/s), so the integrator does not wind up
and the PI leaves the limit as soon as the error changes sign. Unlike a
switched (clamping) anti-windup it keeps :math:`\dot\xi` continuous, which the
Newton iterations of ``ini()`` and the implicit integrator prefer.
:math:`K_{aw} = 0` disables it.

The discrete (sampled) version is :mod:`pydae.bps.ppcs.ppc_pi_d`.

Variable naming (``{name}`` = PPC name)
---------------------------------------
* States     : ``xi_pi_p_{name}``, ``xi_pi_q_{name}``
* Algebraic  : ``p_cmd_{name}``, ``q_cmd_{name}``, plus ``p_s_ppc_{conv}`` /
  ``q_s_ppc_{conv}`` of every converter (promoted from inputs)
* Inputs     : ``p_poi_ref_{name}``, ``q_poi_ref_{name}``
* Parameters : ``K_pp_{name}``, ``K_pi_{name}``, ``K_qp_{name}``, ``K_qi_{name}``,
  ``K_aw_{name}``, ``p_max_{name}``, ``p_min_{name}``, ``q_max_{name}``, ``q_min_{name}``
* Outputs    : ``p_poi_{name}``, ``q_poi_{name}`` (POI flow, plant base),
  ``p_pi_{name}``, ``q_pi_{name}`` (PI output before the limit), ``p_cmd_{name}``,
  ``q_cmd_{name}``
"""
from pydae.bps.ppcs.sppc import converters_of

_PARAMS = {  # hjson key: default
    'K_pp': 0.1, 'K_pi': 2.0, 'K_qp': 0.1, 'K_qi': 2.0, 'K_aw': 1.0,
    'p_max': 1.0, 'p_min': 0.0, 'q_max': 0.6, 'q_min': -0.6,
}


def descriptions():
    """Single source of truth for ``ppc_pi`` parameters, states and I/O.

    Model names carry the ``_{name}`` suffix of the PPC instance.
    """
    d = []
    d += [{"type": "Parameter", "tex": "K_{pp}", "data": "K_pp", "model": "K_pp", "default": 0.1, "description": "P proportional gain", "units": "pu/pu"}]
    d += [{"type": "Parameter", "tex": "K_{pi}", "data": "K_pi", "model": "K_pi", "default": 2.0, "description": "P integral gain", "units": "pu/(pu·s)"}]
    d += [{"type": "Parameter", "tex": "K_{qp}", "data": "K_qp", "model": "K_qp", "default": 0.1, "description": "Q proportional gain", "units": "pu/pu"}]
    d += [{"type": "Parameter", "tex": "K_{qi}", "data": "K_qi", "model": "K_qi", "default": 2.0, "description": "Q integral gain", "units": "pu/(pu·s)"}]
    d += [{"type": "Parameter", "tex": "K_{aw}", "data": "K_aw", "model": "K_aw", "default": 1.0, "description": "Anti-windup back-calculation gain (both loops); u returns to the limit at K_i·K_aw 1/s; 0 = off", "units": "-"}]
    d += [{"type": "Parameter", "tex": "p_{max}", "data": "p_max", "model": "p_max", "default": 1.0, "description": "P command upper limit", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "p_{min}", "data": "p_min", "model": "p_min", "default": 0.0, "description": "P command lower limit", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "q_{max}", "data": "q_max", "model": "q_max", "default": 0.6, "description": "Q command upper limit", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "q_{min}", "data": "q_min", "model": "q_min", "default": -0.6, "description": "Q command lower limit", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "\\sigma", "data": "poi_sign", "model": "-", "default": -1.0, "description": "+1 if the POI line flow is positive when the plant exports", "units": "-"}]
    d += [{"type": "Input", "tex": "p^*", "data": "p_poi_ref", "model": "p_poi_ref", "default": 0.8, "description": "POI active-power setpoint (plant base)", "units": "pu"}]
    d += [{"type": "Input", "tex": "q^*", "data": "q_poi_ref", "model": "q_poi_ref", "default": 0.0, "description": "POI reactive-power setpoint (plant base)", "units": "pu"}]
    d += [{"type": "Dynamic State", "tex": "\\xi_p", "data": "-", "model": "xi_pi_p", "default": 0.0, "description": "P integrator (with anti-windup)", "units": "pu·s"}]
    d += [{"type": "Dynamic State", "tex": "\\xi_q", "data": "-", "model": "xi_pi_q", "default": 0.0, "description": "Q integrator (with anti-windup)", "units": "pu·s"}]
    d += [{"type": "Algebraic State", "tex": "p_{cmd}", "data": "-", "model": "p_cmd", "default": 0.0, "description": "Limited P command, sent to every converter", "units": "pu"}]
    d += [{"type": "Algebraic State", "tex": "q_{cmd}", "data": "-", "model": "q_cmd", "default": 0.0, "description": "Limited Q command, sent to every converter", "units": "pu"}]
    d += [{"type": "Output", "tex": "p_{poi}", "data": "-", "model": "p_poi", "default": 0.0, "description": "POI active power, positive = export (plant base)", "units": "pu"}]
    d += [{"type": "Output", "tex": "q_{poi}", "data": "-", "model": "q_poi", "default": 0.0, "description": "POI reactive power, positive = export (plant base)", "units": "pu"}]
    d += [{"type": "Output", "tex": "u_p", "data": "-", "model": "p_pi", "default": 0.0, "description": "P PI output, before the limit", "units": "pu"}]
    d += [{"type": "Output", "tex": "u_q", "data": "-", "model": "q_pi", "default": 0.0, "description": "Q PI output, before the limit", "units": "pu"}]
    return d


def ppc_pi(dae, data, name, backend):
    """Add the ``ppc_pi`` plant controller *name* to the DAE (see module docstring)."""
    converters = converters_of(dae, data, name)
    if not converters:
        raise ValueError(f"ppc_pi '{name}': give at least one converter in 'pvs' or 'bess'.")
    poi_line = data['poi_line']
    poi_sign = float(data.get('poi_sign', -1.0))
    params = {key: float(data.get(key, default)) for key, default in _PARAMS.items()}

    S_base = backend.symbols('S_base')
    P_b = sum(backend.symbols(f'S_n_{conv}') for conv in converters)   # plant base (VA)
    K_aw = backend.symbols(f'K_aw_{name}')

    p_ref_0 = float(data.get('p_poi_ref', 0.8))
    q_ref_0 = float(data.get('q_poi_ref', 0.0))

    for x, ref_0, (kp, ki) in (('p', p_ref_0, ('K_pp', 'K_pi')), ('q', q_ref_0, ('K_qp', 'K_qi'))):
        line = backend.symbols(f'{x}_line_pu_{poi_line}')
        x_ref = backend.symbols(f'{x}_poi_ref_{name}')
        xi = backend.symbols(f'xi_pi_{x}_{name}')
        x_cmd = backend.symbols(f'{x}_cmd_{name}')
        K_p = backend.symbols(f'{kp}_{name}')
        K_i = backend.symbols(f'{ki}_{name}')
        x_max = backend.symbols(f'{x}_max_{name}')
        x_min = backend.symbols(f'{x}_min_{name}')

        x_poi = poi_sign * line * S_base / P_b                     # POI flow, plant base
        epsilon = x_ref - x_poi
        u = K_p * epsilon + K_i * xi                               # PI

        dae['f'] += [epsilon + K_aw * (x_cmd - u)]                 # back-calculation anti-windup
        dae['x'] += [xi]
        dae['g'] += [backend.hard_limits(u, x_min, x_max) - x_cmd]
        dae['y_ini'] += [x_cmd]
        dae['y_run'] += [x_cmd]

        # broadcast the command: every converter's setpoint becomes algebraic
        for conv in converters:
            x_s = backend.symbols(f'{x}_s_ppc_{conv}')
            dae['g'] += [x_cmd - x_s]
            dae['y_ini'] += [x_s]
            dae['y_run'] += [x_s]
            dae['u_ini_dict'].pop(str(x_s), None)
            dae['u_run_dict'].pop(str(x_s), None)
            dae['xy_0_dict'][str(x_s)] = ref_0

        for u_dict in ('u_ini_dict', 'u_run_dict'):
            dae[u_dict][str(x_ref)] = ref_0
        dae['params_dict'][str(K_p)] = params[kp]
        dae['params_dict'][str(K_i)] = params[ki]
        dae['params_dict'][str(x_max)] = params[f'{x}_max']
        dae['params_dict'][str(x_min)] = params[f'{x}_min']

        # seed: command on the setpoint (plant gain ~1), all of it from the integrator
        ki_0 = params[ki]
        dae['xy_0_dict'][str(xi)] = ref_0 / ki_0 if ki_0 != 0.0 else 0.0
        dae['xy_0_dict'][str(x_cmd)] = ref_0

        dae['h_dict'].update({
            f'{x}_poi_ref_{name}': x_ref,
            f'{x}_poi_{name}': x_poi,
            f'{x}_pi_{name}': u,
            f'{x}_cmd_{name}': x_cmd,
        })

    dae['params_dict'][str(K_aw)] = params['K_aw']
