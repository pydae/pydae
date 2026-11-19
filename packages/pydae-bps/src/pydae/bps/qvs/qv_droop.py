r"""
Reactive power–voltage characteristic ``qv_droop``: proportional Q(V) with dead band.

A grid-support function, not a device: it produces a reactive-power deviation
:math:`\Delta q_{qv}` that its **parent** adds to its reactive-power reference.
It is nested in the parent's HJSON entry under ``qv``. In a plant controller
(``ppcs`` entry, e.g. pydae-pro's ``ppc_piff``) :math:`\Delta q_{qv}` is added to
the POI Q setpoint, which then plays the role of :math:`Q_0` of the
characteristic (plant base):

.. math::

    q_{ref} = q_{poi}^* + \Delta q_{qv}

With :math:`q_{poi}^* = 0` this is the pure Q(V) mode of the grid codes; with
``K = 0`` it is the plain Q-setpoint mode. (Converters such as ``pv_pq_ss``
already carry their own local Q(V) droop, ``K_qv``/``V_qref``.)

Voltage: the filtered magnitude of ``bus``
(:func:`pydae.bps.measurements.v_filter.bus_voltage`, shared with any other
function on that bus); without ``bus``, the parent's default bus.

Equations
---------
.. math::

    \Delta v &= V_m - V_{ref} \\
    \Delta v_{db} &= \Delta v - \mathrm{sat}_{[-db,\,db]}(\Delta v) \\
    T_{qv}\,\dot x_{qv} &= -K\,\Delta v_{db} - x_{qv}
        \quad (\text{only if } T_{qv} > 0;\ \text{else } x_{qv} = -K\,\Delta v_{db}) \\
    0 &= \mathrm{sat}_{[\Delta q_{min},\,\Delta q_{max}]}(x_{qv}) - \Delta q_{qv}

A voltage above :math:`V_{ref} + db` makes the plant absorb reactive power. With
``K = 10``, a 5 % overvoltage beyond the dead band asks for −0.5 pu. The dead
band acts on the excess only (no step at the band edge). :math:`V_{ref}` is an
input (``v_ref_qv_{name}``): the voltage setpoint an operator dispatches.

HJSON (nested in the parent)::

    qv: {type: "qv_droop", bus: "POI",
         K: 10.0, db: 0.0, T_qv: 0.0,
         Dq_max: 0.33, Dq_min: -0.33, v_ref: 1.0}

Names (``{name}`` = parent name): algebraic ``q_qv_{name}``; state
``x_qv_{name}`` (if ``T_qv > 0``); input ``v_ref_qv_{name}``; parameters
``K_v_qv_{name}``, ``db_qv_{name}``, ``T_qv_{name}``, ``Dq_max_qv_{name}``,
``Dq_min_qv_{name}``; outputs ``q_qv_{name}``, ``v_qv_{name}`` (the voltage it
uses), ``v_ref_qv_{name}``.

Block diagram: ``qv_droop.drawio`` next to this module (hover a block for its
pydae name, default and description).
"""
from pydae.bps.measurements.v_filter import bus_voltage

_PARAMS = {'K': 10.0, 'db': 0.0, 'T_qv': 0.0, 'Dq_max': 1.0, 'Dq_min': -1.0}


def descriptions():
    """Single source of truth for ``qv_droop`` parameters, inputs, states and outputs."""
    d = []
    d += [{"type": "Parameter", "tex": "K", "data": "K", "model": "K_v_qv", "default": 10.0, "description": "Slope: reactive power (parent base) per pu of voltage deviation beyond the dead band", "units": "pu/pu"}]
    d += [{"type": "Parameter", "tex": "db", "data": "db", "model": "db_qv", "default": 0.0, "description": "Voltage dead band, symmetric", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "T_{qv}", "data": "T_qv", "model": "T_qv", "default": 0.0, "description": "Response lag; 0 = algebraic (no state)", "units": "s"}]
    d += [{"type": "Parameter", "tex": r"\Delta q_{max}", "data": "Dq_max", "model": "Dq_max_qv", "default": 1.0, "description": "Upper limit of the response (parent base)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": r"\Delta q_{min}", "data": "Dq_min", "model": "Dq_min_qv", "default": -1.0, "description": "Lower limit of the response (parent base)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "-", "data": "bus", "model": "-", "default": "parent's bus", "description": "Bus whose filtered voltage is used", "units": "-"}]
    d += [{"type": "Input", "tex": "V_{ref}", "data": "v_ref", "model": "v_ref_qv", "default": 1.0, "description": "Voltage setpoint of the characteristic", "units": "pu"}]
    d += [{"type": "Dynamic State", "tex": "x_{qv}", "data": "-", "model": "x_qv", "default": 0.0, "description": "Lagged response (only if T_qv > 0)", "units": "pu"}]
    d += [{"type": "Algebraic State", "tex": r"\Delta q_{qv}", "data": "-", "model": "q_qv", "default": 0.0, "description": "Reactive-power deviation added to the parent's Q reference", "units": "pu"}]
    d += [{"type": "Output", "tex": "V_m", "data": "-", "model": "v_qv", "default": 1.0, "description": "Voltage used by the characteristic", "units": "pu"}]
    return d


def qv_droop(dae, data, name, backend, default_bus=None):
    """Add the Q(V) characteristic of parent *name*; returns the symbol ``q_qv_{name}``."""
    params = {key: float(data.get(key, default)) for key, default in _PARAMS.items()}
    with_lag = params['T_qv'] > 0.0

    # ------------------------------------------------------------------
    # Voltage measurement
    # ------------------------------------------------------------------
    bus = data.get('bus', default_bus)
    if bus is None:
        raise ValueError(f"qv_droop of '{name}': give the 'bus' whose voltage it controls.")
    V_m = bus_voltage(dae, backend, bus, data.get('meas'))

    # ------------------------------------------------------------------
    # Symbols
    # ------------------------------------------------------------------
    K = backend.symbols(f'K_v_qv_{name}')
    db = backend.symbols(f'db_qv_{name}')
    T_qv = backend.symbols(f'T_qv_{name}')
    Dq_max = backend.symbols(f'Dq_max_qv_{name}')
    Dq_min = backend.symbols(f'Dq_min_qv_{name}')
    V_ref = backend.symbols(f'v_ref_qv_{name}')
    q_qv = backend.symbols(f'q_qv_{name}')

    # ------------------------------------------------------------------
    # Characteristic with dead band
    # ------------------------------------------------------------------
    Dv = V_m - V_ref
    Dv_db = Dv - backend.hard_limits(Dv, -db, db)              # excess over the dead band
    q_droop = -K * Dv_db

    if with_lag:
        x_qv = backend.symbols(f'x_qv_{name}')
        dx_qv = (q_droop - x_qv) / T_qv
        dae['f'] += [dx_qv]
        dae['x'] += [x_qv]
        dae['xy_0_dict'][str(x_qv)] = 0.0
        q_unlimited = x_qv
    else:
        q_unlimited = q_droop

    g_q_qv = backend.hard_limits(q_unlimited, Dq_min, Dq_max) - q_qv

    # ------------------------------------------------------------------
    # DAE
    # ------------------------------------------------------------------
    dae['g'] += [g_q_qv]
    dae['y_ini'] += [q_qv]
    dae['y_run'] += [q_qv]
    dae['xy_0_dict'][str(q_qv)] = 0.0

    v_ref_0 = float(data.get('v_ref', 1.0))
    dae['u_ini_dict'][str(V_ref)] = v_ref_0
    dae['u_run_dict'][str(V_ref)] = v_ref_0

    dae['params_dict'].update({
        str(K): params['K'], str(db): params['db'],
        str(Dq_max): params['Dq_max'], str(Dq_min): params['Dq_min'],
    })
    if with_lag:
        dae['params_dict'][str(T_qv)] = params['T_qv']

    dae['h_dict'][f'q_qv_{name}'] = q_qv
    dae['h_dict'][f'v_qv_{name}'] = V_m
    dae['h_dict'][f'v_ref_qv_{name}'] = V_ref
    return q_qv
