r"""
Bus frequency measurement ``pll``: phasor PLL, continuous, in the DAE.

A measurement is built **once per bus** and reused by every controller that
asks for it, so a PPC and its frequency response read the same signal. It is
not an HJSON entry of its own: functions such as ``pfr_droop`` build it through
:func:`bus_frequency` (their optional ``pll`` block overrides the defaults).
For a discrete measurement outside the DAE see :mod:`pydae.bps.measurements.pmu`.

The network is phasor: the bus angle :math:`\theta` is measured in the frame
rotating at :math:`\omega_{coi}`. A PLL locks :math:`\theta_{pll}` to it and its
frequency estimate is the bus frequency, in pu of the nominal frequency
:math:`f_n`:

.. math::

    v_{pll}            &= V \sin(\theta - \theta_{pll}) \\
    \Delta\omega_{pll} &= K_p\, v_{pll} + K_i\, \xi_{pll} \\
    \dot\xi_{pll}      &= v_{pll} \\
    \dot\theta_{pll}   &= 2\pi f_n\, (1 + \Delta\omega_{pll} - \omega_{coi}) \\
    T_f\,\dot\omega_{f} &= 1 + \Delta\omega_{pll} - \omega_{f}

:math:`\omega_f` (``omega_pll_{bus}``) is the measured frequency, filtered by
:math:`T_f`. The defaults, :math:`K_p = 0.3`, :math:`K_i = 12`, put the PLL near
10 Hz with damping 0.75 (:math:`s^2 + 2\pi f_n K_p s + 2\pi f_n K_i`);
:math:`T_f = 0.02` s.

Names (``{bus}`` = bus name): states ``theta_pll_{bus}``, ``xi_pll_{bus}``,
``omega_pll_{bus}``; parameters ``K_p_pll_{bus}``, ``K_i_pll_{bus}``,
``T_f_pll_{bus}``, ``f_n_pll_{bus}``; output ``omega_pll_{bus}``.
"""

_PLL_DEFAULTS = {'K_p': 0.3, 'K_i': 12.0, 'T_f': 0.02, 'f_n': 50.0}


def descriptions():
    """Single source of truth for the PLL parameters, states and outputs."""
    d = []
    d += [{"type": "Parameter", "tex": "K_p", "data": "K_p", "model": "K_p_pll", "default": 0.3, "description": "Proportional gain (pu frequency per pu voltage)", "units": "pu/pu"}]
    d += [{"type": "Parameter", "tex": "K_i", "data": "K_i", "model": "K_i_pll", "default": 12.0, "description": "Integral gain", "units": "pu/(pu·s)"}]
    d += [{"type": "Parameter", "tex": "T_f", "data": "T_f", "model": "T_f_pll", "default": 0.02, "description": "Output frequency filter time constant", "units": "s"}]
    d += [{"type": "Parameter", "tex": "f_n", "data": "f_n", "model": "f_n_pll", "default": 50.0, "description": "Nominal frequency", "units": "Hz"}]
    d += [{"type": "Dynamic State", "tex": r"\theta_{pll}", "data": "-", "model": "theta_pll", "default": 0.0, "description": "PLL angle (COI frame)", "units": "rad"}]
    d += [{"type": "Dynamic State", "tex": r"\xi_{pll}", "data": "-", "model": "xi_pll", "default": 0.0, "description": "PI integrator", "units": "pu"}]
    d += [{"type": "Dynamic State", "tex": r"\omega_f", "data": "-", "model": "omega_pll", "default": 1.0, "description": "Measured (filtered) frequency; also an output", "units": "pu"}]
    return d


def bus_frequency(dae, backend, bus, data=None):
    """Measured frequency of *bus* (pu), from a PLL built once per bus.

    *data* may override ``K_p``, ``K_i``, ``T_f``, ``f_n`` the first time the
    PLL of that bus is built; later calls return the existing signal.
    """
    omega_f = backend.symbols(f'omega_pll_{bus}')
    if str(omega_f) in [str(x) for x in dae['x']]:          # already measured
        return omega_f

    data = data or {}
    V = backend.symbols(f'V_{bus}')
    theta = backend.symbols(f'theta_{bus}')
    if str(V) not in [str(y) for y in dae['y_ini']]:
        raise ValueError(f"bus_frequency: '{bus}' is not a bus.")
    omega_coi = backend.symbols('omega_coi')

    theta_pll = backend.symbols(f'theta_pll_{bus}')
    xi_pll = backend.symbols(f'xi_pll_{bus}')
    K_p = backend.symbols(f'K_p_pll_{bus}')
    K_i = backend.symbols(f'K_i_pll_{bus}')
    T_f = backend.symbols(f'T_f_pll_{bus}')
    f_n = backend.symbols(f'f_n_pll_{bus}')

    v_pll = V * backend.sin(theta - theta_pll)
    Domega_pll = K_p * v_pll + K_i * xi_pll
    omega_pll = 1.0 + Domega_pll

    dtheta_pll = 2 * 3.141592653589793 * f_n * (omega_pll - omega_coi)
    dxi_pll = v_pll
    domega_f = (omega_pll - omega_f) / T_f

    dae['f'] += [dtheta_pll, dxi_pll, domega_f]
    dae['x'] += [theta_pll, xi_pll, omega_f]
    dae['params_dict'].update({
        str(K_p): float(data.get('K_p', _PLL_DEFAULTS['K_p'])),
        str(K_i): float(data.get('K_i', _PLL_DEFAULTS['K_i'])),
        str(T_f): float(data.get('T_f', _PLL_DEFAULTS['T_f'])),
        str(f_n): float(data.get('f_n', _PLL_DEFAULTS['f_n'])),
    })
    dae['xy_0_dict'].update({str(theta_pll): dae['xy_0_dict'].get(str(theta), 0.0),
                             str(xi_pll): 0.0, str(omega_f): 1.0})
    dae['h_dict'][f'omega_pll_{bus}'] = omega_f
    return omega_f
