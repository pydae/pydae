r"""
Primary frequency response ``pfr_droop_d``: the discrete-time version of ``pfr_droop``.

Same P–f droop as :mod:`pydae.bps.pfrs.pfr_droop`, but the **control law is not
part of the DAE**: it runs outside the solver, sampled every ``Ts``, called by
:class:`pydae.bps.discrete.DiscreteOrchestrator` through the ``pfrs`` family
(:mod:`pydae.bps.pfrs.pfrs_discrete`).

Frequency measurement, chosen with ``freq: {type: ...}``:

* ``"pll"`` (default) — **continuous**: the PLL of ``bus``
  (:func:`pydae.bps.measurements.pll.bus_frequency`) is in the DAE, like a
  transducer, and the controller samples its ``omega_pll_{bus}``; without
  ``bus`` (and no parent default) it samples ``omega_coi``.
* ``"pmu"`` — **discrete**: the sliding-window PMU of ``bus``
  (:func:`pydae.bps.measurements.pmu.bus_pmu_input`, one per bus, shared with
  every function and controller on it), written into the input
  ``omega_pmu_{bus}`` every solver step by the ``measurements`` family, which
  is stepped before ``pfrs``. Nothing is added to the DAE. Settings ``dt``,
  ``Tw`` (defaults 1 ms, 100 ms), ``order`` (default 1: no overshoot on a
  step, lags a ramp by ``Tw/2``; 2: exact on a ramp, overshoots a step by
  50 %), ``Tw_rocof``, ``f_n``; or ``class: "P" | "M"`` (+ ``Fs``) for the
  IEC/IEEE 60255-118-1 preset. ROCOF is published as ``rocof_pmu_{bus}``.
  Needs a bus.

:math:`\Delta p_{pfr}` (``p_pfr_{name}``) becomes a model **input** that the
controller writes every sample. The parent uses it exactly as with ``pfr_droop``:
a converter adds the symbol to its P reference inside the DAE (piecewise
constant between samples); a discrete plant controller samples it.

Each sample (same law as ``pfr_droop``)::

    Δω    = ω − ω_ref
    Δω_db = Δω − sat(Δω, [−db, db])                       excess over the dead band
    x     ← a·x + (1 − a)·(−Δω_db/R),   a = exp(−Ts/T_pfr)  lag, exact ZOH (a = 0 if T_pfr = 0)
    p_pfr = sat(x, [Δp_min, Δp_max])

* Discretisation: the lag is exact for a sampled input, so it is stable for any
  ``Ts``; with ``T_pfr = 0`` the response is the droop of the present sample.
* Start-up: the first call starts bumpless, the lag already on the droop of the
  present frequency (the equilibrium ``pfr_droop`` reaches in ``ini()``).
* Order: ``add_pfr`` runs inside the parent's builder, before the parent
  declares its own discrete part, so the ``pfrs`` family is stepped first and a
  discrete parent sampling at the same instant reads this sample's value.

HJSON (nested in the parent; the keys of ``pfr_droop`` plus ``Ts``)::

    pfr: {type: "pfr_droop_d", bus: "POI", Ts: 0.1,
          R: 0.05, db: 0.0002, T_pfr: 0.0,
          Dp_max: 0.1, Dp_min: -0.1, omega_ref: 1.0,
          freq: {type: "pmu", dt: 0.001, Tw: 0.1, order: 1, Tw_rocof: 0.1, f_n: 50.0}}   // optional; default PLL

Names (``{name}`` = parent name): input ``p_pfr_{name}`` (written by the
controller each sample; do not set it yourself); outputs ``p_pfr_{name}``,
``omega_pfr_{name}`` (the frequency it samples, pu). Internal signals:
``DiscreteOrchestrator.report['pfrs'][<name>]``.
"""
import math

from pydae.bps.pfrs.pfr_droop import _PARAMS as _CONT_PARAMS
from pydae.bps.pfrs.pfr_droop import measured_frequency

_PARAMS = {**_CONT_PARAMS, 'Ts': 0.1}


def descriptions():
    """Single source of truth for ``pfr_droop_d`` settings, inputs and outputs.

    No equations: settings are fixed at build time (they are not model
    parameters). Model names carry the ``_{name}`` suffix (parent name).
    """
    d = []
    d += [{"type": "Parameter", "tex": "T_s", "data": "Ts", "model": "-", "default": 0.1, "description": "Sample time", "units": "s"}]
    d += [{"type": "Parameter", "tex": "R", "data": "R", "model": "-", "default": 0.05, "description": "Droop: frequency deviation (pu) for a 1 pu power change", "units": "pu/pu"}]
    d += [{"type": "Parameter", "tex": "db", "data": "db", "model": "-", "default": 0.0, "description": "Dead band, symmetric, in pu of f_n (0.0002 = 10 mHz at 50 Hz)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "T_{pfr}", "data": "T_pfr", "model": "-", "default": 0.0, "description": "Response lag, discretised exactly (ZOH); 0 = no lag", "units": "s"}]
    d += [{"type": "Parameter", "tex": r"\Delta p_{max}", "data": "Dp_max", "model": "-", "default": 1.0, "description": "Upper limit of the response (parent base)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": r"\Delta p_{min}", "data": "Dp_min", "model": "-", "default": -1.0, "description": "Lower limit of the response (parent base)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": r"\omega_{ref}", "data": "omega_ref", "model": "-", "default": 1.0, "description": "Frequency reference", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "-", "data": "bus", "model": "-", "default": "parent's bus / omega_coi", "description": "Bus whose frequency is measured", "units": "-"}]
    d += [{"type": "Parameter", "tex": "-", "data": "freq", "model": "-", "default": "{type: pll}", "description": "Frequency measurement: {type: pll} (continuous PLL) or {type: pmu, dt, Tw, order, Tw_rocof, f_n} (discrete PMU written into omega_pmu_<bus>; order 1 by default)", "units": "-"}]
    d += [{"type": "Output", "tex": r"\Delta p_{pfr}", "data": "-", "model": "p_pfr", "default": 0.0, "description": "Power deviation added to the parent's P reference (input written each sample)", "units": "pu"}]
    d += [{"type": "Output", "tex": r"\omega", "data": "-", "model": "omega_pfr", "default": 1.0, "description": "Frequency sampled by the droop", "units": "pu"}]
    return d


# =============================================================================
# Builder: the measurement goes in the DAE, the law is declared as discrete.
# =============================================================================
def pfr_droop_d(dae, data, name, backend, default_bus=None):
    """Add the sampled droop of parent *name*; returns the input symbol ``p_pfr_{name}``."""
    params = {key: float(data.get(key, default)) for key, default in _PARAMS.items()}
    if params['Ts'] <= 0.0:
        raise ValueError(f"pfr_droop_d of '{name}': Ts must be positive.")
    if params['R'] <= 0.0:
        raise ValueError(f"pfr_droop_d of '{name}': R must be positive.")

    # measurement: PLL / COI in the DAE, or the PMU input of the bus
    bus = data.get('bus', default_bus)
    omega = measured_frequency(dae, data, name, backend, bus, 'pfr_droop_d')

    # Δp_pfr is an input written by the controller
    p_pfr = backend.symbols(f'p_pfr_{name}')
    dae['u_ini_dict'][str(p_pfr)] = 0.0
    dae['u_run_dict'][str(p_pfr)] = 0.0
    dae['h_dict'][f'p_pfr_{name}'] = p_pfr
    dae['h_dict'][f'omega_pfr_{name}'] = omega

    entry = {'type': 'pfr_droop_d', 'name': name}
    entry.update(params)
    dae.setdefault('discrete', {}).setdefault('pfrs', []).append(entry)
    return p_pfr


# =============================================================================
# Discrete controller (one per parent), stepped by the pfrs family orchestrator.
# =============================================================================
class PfrDroopD:
    """Sampled ``pfr_droop``: P–f droop with dead band, lag and limits."""
    level = 'low'      # called every solver step; it decides itself when a sample is due

    def __init__(self, entry):
        self.name = entry['name']
        self.Ts = entry['Ts']
        self.R = entry['R']
        self.db = entry['db']
        self.Dp_min = entry['Dp_min']
        self.Dp_max = entry['Dp_max']
        self.omega_ref = entry['omega_ref']
        T_pfr = entry['T_pfr']
        self.a = math.exp(-self.Ts / T_pfr) if T_pfr > 0.0 else 0.0

        # ---- states and signals ----
        self.x = 0.0            # lagged droop, before the limit
        self.p_pfr = 0.0        # limited response written to the model
        self.omega = 1.0        # last sampled frequency
        self.t_next_sample = None
        self.started = False
        self.report = {}

    # -------------------------------------------------------------------------
    def droop(self, model):
        """−Δω_db/R for the present frequency (stores the sample)."""
        self.omega = model.get_value(f'omega_pfr_{self.name}')
        Domega = self.omega - self.omega_ref
        Domega_db = Domega - min(max(Domega, -self.db), self.db)     # excess over the dead band
        return -Domega_db / self.R

    def _write(self, model):
        self.p_pfr = min(max(self.x, self.Dp_min), self.Dp_max)
        model.set_value(f'p_pfr_{self.name}', self.p_pfr)

    # -------------------------------------------------------------------------
    def start(self, model):
        """Bumpless start: the lag already on the present droop."""
        self.x = self.droop(model)
        self._write(model)
        self.started = True

    def step(self, model, t=None):
        """Called by DiscreteOrchestrator once per solver step; acts every ``Ts``."""
        if t is None:
            t = getattr(model, 't', None)
        if not self.started:
            self.start(model)
            self.t_next_sample = t + self.Ts

        sampled = t >= self.t_next_sample - 1e-9
        if sampled:
            nxt = self.t_next_sample + self.Ts
            self.t_next_sample = nxt if nxt > t else t + self.Ts     # no burst after a long gap
            self.x = self.a * self.x + (1.0 - self.a) * self.droop(model)
            self._write(model)

        self.report = {'sampled': float(sampled), 'omega': self.omega,
                       'x': self.x, 'p_pfr': self.p_pfr}
        return self.report

    def sync(self, model):
        """Called after FaultManager apply()/clear(): nothing to do once started."""
        if not self.started:
            self.start(model)
