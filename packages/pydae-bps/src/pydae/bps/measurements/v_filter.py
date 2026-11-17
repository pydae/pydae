r"""
Bus voltage measurement ``v_filter``: filtered magnitude, continuous, in the DAE.

A measurement is built **once per bus** and reused by every controller that
asks for it. It is not an HJSON entry of its own: functions such as
``qv_droop`` build it through :func:`bus_voltage` (their optional ``meas``
block overrides the default).

.. math::

    T_v\,\dot V_m = V - V_m

:math:`V_m` (``V_meas_{bus}``) is the measured voltage magnitude (pu), filtered
by :math:`T_v` = 0.02 s (parameter ``T_v_meas_{bus}``). The filter also keeps a
voltage-dependent reference (Q(V)) from closing an algebraic loop through the
network.

Names (``{bus}`` = bus name): state and output ``V_meas_{bus}``; parameter
``T_v_meas_{bus}``.
"""

_VOLTAGE_DEFAULTS = {'T_v': 0.02}


def descriptions():
    """Single source of truth for the voltage filter parameter and state."""
    d = []
    d += [{"type": "Parameter", "tex": "T_v", "data": "T_v", "model": "T_v_meas", "default": 0.02, "description": "Measurement filter time constant", "units": "s"}]
    d += [{"type": "Dynamic State", "tex": "V_m", "data": "-", "model": "V_meas", "default": 1.0, "description": "Measured (filtered) voltage magnitude; also an output", "units": "pu"}]
    return d


def bus_voltage(dae, backend, bus, data=None):
    """Measured voltage magnitude of *bus* (pu), filtered, built once per bus.

    *data* may override ``T_v`` the first time the measurement of that bus is
    built; later calls return the existing signal.
    """
    V_m = backend.symbols(f'V_meas_{bus}')
    if str(V_m) in [str(x) for x in dae['x']]:            # already measured
        return V_m

    data = data or {}
    V = backend.symbols(f'V_{bus}')
    if str(V) not in [str(y) for y in dae['y_ini']]:
        raise ValueError(f"bus_voltage: '{bus}' is not a bus.")
    T_v = backend.symbols(f'T_v_meas_{bus}')

    dV_m = (V - V_m) / T_v

    dae['f'] += [dV_m]
    dae['x'] += [V_m]
    dae['params_dict'][str(T_v)] = float(data.get('T_v', _VOLTAGE_DEFAULTS['T_v']))
    dae['xy_0_dict'][str(V_m)] = dae['xy_0_dict'].get(str(V), 1.0)
    dae['h_dict'][f'V_meas_{bus}'] = V_m
    return V_m
