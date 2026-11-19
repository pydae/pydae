r"""
Primary frequency response ``pfr_droop``: proportional P–f droop with dead band.

A grid-support function, not a device: it produces a power deviation
:math:`\Delta p_{pfr}` that its **parent** adds to its active-power reference,
the way a governor's output drives a machine. It is nested in the parent's
HJSON entry under ``pfr``:

* in a plant controller (``ppcs`` entry): :math:`\Delta p_{pfr}` is added to the
  PPC's P setpoint (plant base);
* in a converter (``pvs`` entry, ``pv_pq_ss``): it is added to the converter's
  ``p_s_ppc`` (converter base). Do not use both levels on the same converters:
  a PPC integrator would cancel a converter-level response.

Frequency, chosen with ``freq: {type: ...}``:

* ``"pll"`` (default): the PLL of ``bus``
  (:func:`pydae.bps.measurements.pll.bus_frequency`, shared with any other
  function on that bus); without ``bus``, the parent's default bus (a
  converter's own bus); without either, ``omega_coi``.
* ``"pmu"``: the discrete PMU of ``bus``
  (:func:`pydae.bps.measurements.pmu.bus_pmu_input`, one per bus, shared),
  written into the input ``omega_pmu_{bus}`` every solver step; the droop
  stays continuous. Settings ``dt``, ``Tw``, ``order`` (default 1),
  ``Tw_rocof``, ``f_n``, or ``class: "P" | "M"`` (+ ``Fs``) for the
  IEC/IEEE 60255-118-1 preset (:func:`~pydae.bps.measurements.pmu.pmu_class_settings`). The frequency then only moves while something steps
  :class:`pydae.bps.discrete.DiscreteOrchestrator`
  (``disc.step(model, t); model.run(t)``, or the real-time API), and is held
  between solver steps. Any run method works; in a step-by-step loop with
  ``idas_grid`` pass ``reuse_integrator=True``, or every ``run(t)`` call builds
  a new integrator (measured 0.26 vs 0.09 ms/step on the pfr_droop fixture).
  Needs a bus.

Equations
---------
.. math::

    \Delta\omega &= \omega - \omega_{ref} \\
    \Delta\omega_{db} &= \Delta\omega - \mathrm{sat}_{[-db,\,db]}(\Delta\omega) \\
    T_{pfr}\,\dot x_{pfr} &= -\Delta\omega_{db}/R - x_{pfr}
        \quad (\text{only if } T_{pfr} > 0;\ \text{else } x_{pfr} = -\Delta\omega_{db}/R) \\
    0 &= \mathrm{sat}_{[\Delta p_{min},\,\Delta p_{max}]}(x_{pfr}) - \Delta p_{pfr}

With :math:`R = 0.05` a 5 % frequency rise gives :math:`\Delta p = -1` pu. The dead
band is in pu of :math:`f_n` (0.0002 = 10 mHz at 50 Hz); outside it the droop
acts on the excess only (no step at the band edge).

HJSON (nested in the parent)::

    pfr: {type: "pfr_droop", bus: "POI",
          R: 0.05, db: 0.0002, T_pfr: 0.0,
          Dp_max: 0.1, Dp_min: -0.1, omega_ref: 1.0,
          freq: {type: "pmu", dt: 0.01, Tw: 0.05, order: 1}}   // optional; default PLL

Names (``{name}`` = parent name): algebraic ``p_pfr_{name}``; state
``x_pfr_{name}`` (if ``T_pfr > 0``); parameters ``R_pfr_{name}``,
``db_pfr_{name}``, ``T_pfr_{name}``, ``Dp_max_pfr_{name}``, ``Dp_min_pfr_{name}``,
``omega_ref_pfr_{name}``; outputs ``p_pfr_{name}``, ``omega_pfr_{name}`` (the
frequency it uses).

Block diagram: ``pfr_droop.drawio`` next to this module (hover a block for its
pydae name, default and description).
"""
from pydae.bps.measurements.pll import bus_frequency
from pydae.bps.measurements.pmu import bus_pmu_input

_PARAMS = {'R': 0.05, 'db': 0.0, 'T_pfr': 0.0, 'Dp_max': 1.0, 'Dp_min': -1.0, 'omega_ref': 1.0}


def descriptions():
    """Single source of truth for ``pfr_droop`` parameters, states and outputs."""
    d = []
    d += [{"type": "Parameter", "tex": "R", "data": "R", "model": "R_pfr", "default": 0.05, "description": "Droop: frequency deviation (pu) for a 1 pu power change", "units": "pu/pu"}]
    d += [{"type": "Parameter", "tex": "db", "data": "db", "model": "db_pfr", "default": 0.0, "description": "Dead band, symmetric, in pu of f_n (0.0002 = 10 mHz at 50 Hz)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "T_{pfr}", "data": "T_pfr", "model": "T_pfr", "default": 0.0, "description": "Response lag; 0 = algebraic (no state)", "units": "s"}]
    d += [{"type": "Parameter", "tex": r"\Delta p_{max}", "data": "Dp_max", "model": "Dp_max_pfr", "default": 1.0, "description": "Upper limit of the response (parent base)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": r"\Delta p_{min}", "data": "Dp_min", "model": "Dp_min_pfr", "default": -1.0, "description": "Lower limit of the response (parent base)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": r"\omega_{ref}", "data": "omega_ref", "model": "omega_ref_pfr", "default": 1.0, "description": "Frequency reference", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "-", "data": "bus", "model": "-", "default": "parent's bus / omega_coi", "description": "Bus whose frequency is used", "units": "-"}]
    d += [{"type": "Parameter", "tex": "-", "data": "freq", "model": "-", "default": "{type: pll}", "description": "Frequency measurement: {type: pll} (continuous PLL) or {type: pmu, dt, Tw, order, Tw_rocof, f_n} (discrete PMU written into omega_pmu_<bus>)", "units": "-"}]
    d += [{"type": "Dynamic State", "tex": "x_{pfr}", "data": "-", "model": "x_pfr", "default": 0.0, "description": "Lagged response (only if T_pfr > 0)", "units": "pu"}]
    d += [{"type": "Algebraic State", "tex": r"\Delta p_{pfr}", "data": "-", "model": "p_pfr", "default": 0.0, "description": "Power deviation added to the parent's P reference", "units": "pu"}]
    d += [{"type": "Output", "tex": r"\omega", "data": "-", "model": "omega_pfr", "default": 1.0, "description": "Frequency used by the droop", "units": "pu"}]
    return d


def measured_frequency(dae, data, name, backend, bus, kind):
    """The frequency symbol selected by ``data['freq']`` (PLL, COI or PMU input)."""
    freq = dict(data.get('freq', {}))
    freq_type = freq.get('type', 'pll')
    if freq_type == 'pll':
        if bus is not None:
            return bus_frequency(dae, backend, bus, data.get('pll'))
        return backend.symbols('omega_coi')
    if freq_type == 'pmu':
        if bus is None:
            raise ValueError(f"{kind} of '{name}': the pmu measurement needs a 'bus'.")
        return bus_pmu_input(dae, backend, bus, freq)
    raise ValueError(f"{kind} of '{name}': unknown freq type {freq_type!r} (pll, pmu).")


def pfr_droop(dae, data, name, backend, default_bus=None):
    """Add the droop of parent *name*; returns the symbol ``p_pfr_{name}``."""
    params = {key: float(data.get(key, default)) for key, default in _PARAMS.items()}
    with_lag = params['T_pfr'] > 0.0

    # ------------------------------------------------------------------
    # Frequency measurement
    # ------------------------------------------------------------------
    bus = data.get('bus', default_bus)
    omega = measured_frequency(dae, data, name, backend, bus, 'pfr_droop')

    # ------------------------------------------------------------------
    # Symbols
    # ------------------------------------------------------------------
    R = backend.symbols(f'R_pfr_{name}')
    db = backend.symbols(f'db_pfr_{name}')
    T_pfr = backend.symbols(f'T_pfr_{name}')
    Dp_max = backend.symbols(f'Dp_max_pfr_{name}')
    Dp_min = backend.symbols(f'Dp_min_pfr_{name}')
    omega_ref = backend.symbols(f'omega_ref_pfr_{name}')
    p_pfr = backend.symbols(f'p_pfr_{name}')

    # ------------------------------------------------------------------
    # Droop with dead band
    # ------------------------------------------------------------------
    Domega = omega - omega_ref
    Domega_db = Domega - backend.hard_limits(Domega, -db, db)    # excess over the dead band
    p_droop = -Domega_db / R

    if with_lag:
        x_pfr = backend.symbols(f'x_pfr_{name}')
        dx_pfr = (p_droop - x_pfr) / T_pfr
        dae['f'] += [dx_pfr]
        dae['x'] += [x_pfr]
        dae['xy_0_dict'][str(x_pfr)] = 0.0
        p_unlimited = x_pfr
    else:
        p_unlimited = p_droop

    g_p_pfr = backend.hard_limits(p_unlimited, Dp_min, Dp_max) - p_pfr

    # ------------------------------------------------------------------
    # DAE
    # ------------------------------------------------------------------
    dae['g'] += [g_p_pfr]
    dae['y_ini'] += [p_pfr]
    dae['y_run'] += [p_pfr]
    dae['xy_0_dict'][str(p_pfr)] = 0.0

    dae['params_dict'].update({
        str(R): params['R'], str(db): params['db'],
        str(Dp_max): params['Dp_max'], str(Dp_min): params['Dp_min'],
        str(omega_ref): params['omega_ref'],
    })
    if with_lag:
        dae['params_dict'][str(T_pfr)] = params['T_pfr']

    dae['h_dict'][f'p_pfr_{name}'] = p_pfr
    dae['h_dict'][f'omega_pfr_{name}'] = omega
    return p_pfr
