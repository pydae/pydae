r"""
Synthetic inertia ``si_rocof``: power proportional to the measured RoCoF.

A grid-support function, not a device: it produces a power deviation
:math:`\Delta p_h` that its **parent** adds to its active-power reference, like
:mod:`pydae.bps.pfrs.pfr_droop`. It is nested in the parent's HJSON entry under
``si`` (in a converter, ``pv_pq_ss`` or ``bess_pq_ss``: added to ``p_s_ppc``,
with the ``pfr`` response in ``pv_pq_ss``, before the converter's filter;
converter base).

The law is the inertial response of a machine with inertia constant :math:`H`
(on the parent's rating):

.. math::

    \mathrm{RoCoF}_{pu} &= \dot f / f_n \\
    r_{db} &= \mathrm{RoCoF}_{pu} - \mathrm{sat}_{[-db,\,db]}(\mathrm{RoCoF}_{pu})
        \qquad\text{excess over the dead band} \\
    T_{si}\,\dot x_{si} &= -2H\,r_{db} - x_{si}
        \quad (\text{only if } T_{si} > 0;\ \text{else } x_{si} = -2H\,r_{db}) \\
    0 &= \mathrm{sat}_{[\Delta p_{min},\,\Delta p_{max}]}(x_{si}) - \Delta p_h

A falling frequency (:math:`\dot f < 0`) injects power. With :math:`H = 5` s a
RoCoF of −0.5 Hz/s at 50 Hz asks for :math:`-2\cdot 5\cdot(-0.01) = +0.1` pu.

RoCoF: the discrete PMU of ``bus``
(:func:`pydae.bps.measurements.pmu.bus_pmu_input`, one per bus, shared with any
``pfr`` on it), through the input ``rocof_pmu_{bus}`` (Hz/s) that the
``measurements`` discrete family writes every solver step. Its settings come
from the ``freq`` block (``dt``, ``Tw``, ``Tw_rocof``, ``order``, ``f_n``, or
``class``); the RoCoF window ``Tw_rocof`` sets the speed. A short window is
fast but turns phase jumps into large RoCoF pulses (they grow as
:math:`1/T_{w,rocof}^2`, see :mod:`pydae.bps.measurements.pmu`): the dead band,
the limits and the lag ``T_si`` are there to contain them. Without ``bus``,
the parent's default bus (a converter's own bus). The RoCoF only moves while
something steps :class:`pydae.bps.discrete.DiscreteOrchestrator`.

HJSON (nested in the parent)::

    si: {type: "si_rocof", bus: "POI",
         H: 5.0, db: 0.05, T_si: 0.02,                // db in Hz/s
         Dp_max: 0.2, Dp_min: -0.2,
         freq: {type: "pmu", dt: 0.002, class: "P", Tw_rocof: 0.04}}

Names (``{name}`` = parent name): algebraic ``p_si_{name}``; state
``x_si_{name}`` (if ``T_si > 0``); parameters ``H_si_{name}``, ``db_si_{name}``,
``f_n_si_{name}``, ``T_si_{name}``, ``Dp_max_si_{name}``, ``Dp_min_si_{name}``;
outputs ``p_si_{name}``, ``rocof_si_{name}`` (the RoCoF it uses, Hz/s).
"""
from pydae.bps.measurements.pmu import bus_pmu_input

_PARAMS = {'H': 5.0, 'db': 0.0, 'T_si': 0.0, 'Dp_max': 1.0, 'Dp_min': -1.0}


def descriptions():
    """Single source of truth for ``si_rocof`` parameters, states and outputs."""
    d = []
    d += [{"type": "Parameter", "tex": "H", "data": "H", "model": "H_si", "default": 5.0, "description": "Synthetic inertia constant on the parent's rating", "units": "s"}]
    d += [{"type": "Parameter", "tex": "db", "data": "db", "model": "db_si", "default": 0.0, "description": "RoCoF dead band, symmetric (stored in pu/s: db/f_n)", "units": "Hz/s"}]
    d += [{"type": "Parameter", "tex": "T_{si}", "data": "T_si", "model": "T_si", "default": 0.0, "description": "Response lag; 0 = algebraic (no state)", "units": "s"}]
    d += [{"type": "Parameter", "tex": r"\Delta p_{max}", "data": "Dp_max", "model": "Dp_max_si", "default": 1.0, "description": "Upper limit of the response (parent base)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": r"\Delta p_{min}", "data": "Dp_min", "model": "Dp_min_si", "default": -1.0, "description": "Lower limit of the response (parent base)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "f_n", "data": "freq.f_n", "model": "f_n_si", "default": 50.0, "description": "Nominal frequency (RoCoF to pu/s)", "units": "Hz"}]
    d += [{"type": "Parameter", "tex": "-", "data": "bus", "model": "-", "default": "parent's bus", "description": "Bus whose PMU RoCoF is used", "units": "-"}]
    d += [{"type": "Parameter", "tex": "-", "data": "freq", "model": "-", "default": "{type: pmu}", "description": "PMU settings: dt, Tw, Tw_rocof, order, f_n or class (P/M, Fs)", "units": "-"}]
    d += [{"type": "Dynamic State", "tex": "x_{si}", "data": "-", "model": "x_si", "default": 0.0, "description": "Lagged response (only if T_si > 0)", "units": "pu"}]
    d += [{"type": "Algebraic State", "tex": r"\Delta p_h", "data": "-", "model": "p_si", "default": 0.0, "description": "Power deviation added to the parent's P reference", "units": "pu"}]
    d += [{"type": "Output", "tex": r"\dot f", "data": "-", "model": "rocof_si", "default": 0.0, "description": "RoCoF used by the function", "units": "Hz/s"}]
    return d


def si_rocof(dae, data, name, backend, default_bus=None):
    """Add the synthetic inertia of parent *name*; returns the symbol ``p_si_{name}``."""
    params = {key: float(data.get(key, default)) for key, default in _PARAMS.items()}
    with_lag = params['T_si'] > 0.0

    # ------------------------------------------------------------------
    # RoCoF measurement: the shared PMU of the bus
    # ------------------------------------------------------------------
    bus = data.get('bus', default_bus)
    if bus is None:
        raise ValueError(f"si_rocof of '{name}': give the 'bus' whose RoCoF it uses.")
    freq = dict(data.get('freq', {}))
    if freq.get('type', 'pmu') != 'pmu':
        raise ValueError(f"si_rocof of '{name}': the RoCoF comes from a PMU (freq type 'pmu').")
    bus_pmu_input(dae, backend, bus, freq)
    rocof = backend.symbols(f'rocof_pmu_{bus}')                 # Hz/s
    f_n_value = float(freq.get('f_n', 50.0))

    # ------------------------------------------------------------------
    # Symbols
    # ------------------------------------------------------------------
    H = backend.symbols(f'H_si_{name}')
    db = backend.symbols(f'db_si_{name}')
    f_n = backend.symbols(f'f_n_si_{name}')
    T_si = backend.symbols(f'T_si_{name}')
    Dp_max = backend.symbols(f'Dp_max_si_{name}')
    Dp_min = backend.symbols(f'Dp_min_si_{name}')
    p_si = backend.symbols(f'p_si_{name}')

    # ------------------------------------------------------------------
    # Inertial response with dead band
    # ------------------------------------------------------------------
    rocof_pu = rocof / f_n
    r_db = rocof_pu - backend.hard_limits(rocof_pu, -db, db)     # excess over the dead band
    p_inertia = -2.0 * H * r_db

    if with_lag:
        x_si = backend.symbols(f'x_si_{name}')
        dae['f'] += [(p_inertia - x_si) / T_si]
        dae['x'] += [x_si]
        dae['xy_0_dict'][str(x_si)] = 0.0
        p_unlimited = x_si
    else:
        p_unlimited = p_inertia

    # ------------------------------------------------------------------
    # DAE
    # ------------------------------------------------------------------
    dae['g'] += [backend.hard_limits(p_unlimited, Dp_min, Dp_max) - p_si]
    dae['y_ini'] += [p_si]
    dae['y_run'] += [p_si]
    dae['xy_0_dict'][str(p_si)] = 0.0

    dae['params_dict'].update({
        str(H): params['H'], str(db): params['db'] / f_n_value, str(f_n): f_n_value,
        str(Dp_max): params['Dp_max'], str(Dp_min): params['Dp_min'],
    })
    if with_lag:
        dae['params_dict'][str(T_si)] = params['T_si']

    dae['h_dict'][f'p_si_{name}'] = p_si
    dae['h_dict'][f'rocof_si_{name}'] = rocof
    return p_si
