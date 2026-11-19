r"""
Reactive power–voltage characteristic ``qv_droop_d``: the discrete-time version of ``qv_droop``.

Same Q(V) characteristic as :mod:`pydae.bps.qvs.qv_droop`, but the **control law
is not part of the DAE**: it runs outside the solver, sampled every ``Ts``,
called by :class:`pydae.bps.discrete.DiscreteOrchestrator` through the ``qvs``
family (:mod:`pydae.bps.qvs.qvs_discrete`). The **measurement stays
continuous**: the filtered voltage magnitude of ``bus``
(:func:`pydae.bps.measurements.v_filter.bus_voltage`) is in the DAE, like a
transducer with its anti-aliasing filter, and the controller samples
``V_meas_{bus}``.

:math:`\Delta q_{qv}` (``q_qv_{name}``) becomes a model **input** that the
controller writes every sample; the parent uses it exactly as with
``qv_droop`` (:math:`q_{ref} = q_{poi}^* + \Delta q_{qv}`). :math:`V_{ref}` stays
an input (``v_ref_qv_{name}``), sampled with the voltage.

Each sample (same law as ``qv_droop``)::

    Δv    = V_m − V_ref
    Δv_db = Δv − sat(Δv, [−db, db])                       excess over the dead band
    x     ← a·x + (1 − a)·(−K·Δv_db),   a = exp(−Ts/T_qv)   lag, exact ZOH (a = 0 if T_qv = 0)
    q_qv  = sat(x, [Δq_min, Δq_max])

* Discretisation: the lag is exact for a sampled input, so it is stable for any
  ``Ts``; with ``T_qv = 0`` the response is the characteristic at the present
  sample. Sampling also removes the need for the filter to break an algebraic
  loop (the continuous version relies on it): the response always acts one
  sample late on the voltage it changes. Keep ``K`` such that the loop gain
  ``K·ΔV/ΔQ`` of the grid stays below 1 at ``T_qv = 0``, or add a lag.
* Start-up: the first call starts bumpless, the lag already on the present
  characteristic (the equilibrium ``qv_droop`` reaches in ``ini()``).
* Order: ``add_qv`` runs inside the parent's builder, before the parent declares
  its own discrete part, so the ``qvs`` family is stepped first and a discrete
  parent sampling at the same instant reads this sample's value.

HJSON (nested in the parent; the keys of ``qv_droop`` plus ``Ts``)::

    qv: {type: "qv_droop_d", bus: "POI", Ts: 0.1,
         K: 10.0, db: 0.0, T_qv: 0.0,
         Dq_max: 0.33, Dq_min: -0.33, v_ref: 1.0}

Names (``{name}`` = parent name): inputs ``v_ref_qv_{name}`` and ``q_qv_{name}``
(the latter written by the controller each sample; do not set it yourself);
outputs ``q_qv_{name}``, ``v_qv_{name}`` (the voltage it samples),
``v_ref_qv_{name}``. Internal signals: ``DiscreteOrchestrator.report['qvs'][<name>]``.
"""
import math

from pydae.bps.qvs.qv_droop import _PARAMS as _CONT_PARAMS
from pydae.bps.measurements.v_filter import bus_voltage

_PARAMS = {**_CONT_PARAMS, 'Ts': 0.1}


def descriptions():
    """Single source of truth for ``qv_droop_d`` settings, inputs and outputs.

    No equations: settings are fixed at build time (they are not model
    parameters). Model names carry the ``_{name}`` suffix (parent name).
    """
    d = []
    d += [{"type": "Parameter", "tex": "T_s", "data": "Ts", "model": "-", "default": 0.1, "description": "Sample time", "units": "s"}]
    d += [{"type": "Parameter", "tex": "K", "data": "K", "model": "-", "default": 10.0, "description": "Slope: reactive power (parent base) per pu of voltage deviation beyond the dead band", "units": "pu/pu"}]
    d += [{"type": "Parameter", "tex": "db", "data": "db", "model": "-", "default": 0.0, "description": "Voltage dead band, symmetric", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "T_{qv}", "data": "T_qv", "model": "-", "default": 0.0, "description": "Response lag, discretised exactly (ZOH); 0 = no lag", "units": "s"}]
    d += [{"type": "Parameter", "tex": r"\Delta q_{max}", "data": "Dq_max", "model": "-", "default": 1.0, "description": "Upper limit of the response (parent base)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": r"\Delta q_{min}", "data": "Dq_min", "model": "-", "default": -1.0, "description": "Lower limit of the response (parent base)", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "-", "data": "bus", "model": "-", "default": "parent's bus", "description": "Bus whose filtered voltage is sampled", "units": "-"}]
    d += [{"type": "Input", "tex": "V_{ref}", "data": "v_ref", "model": "v_ref_qv", "default": 1.0, "description": "Voltage setpoint of the characteristic", "units": "pu"}]
    d += [{"type": "Output", "tex": r"\Delta q_{qv}", "data": "-", "model": "q_qv", "default": 0.0, "description": "Reactive-power deviation added to the parent's Q reference (input written each sample)", "units": "pu"}]
    d += [{"type": "Output", "tex": "V_m", "data": "-", "model": "v_qv", "default": 1.0, "description": "Voltage sampled by the characteristic", "units": "pu"}]
    return d


# =============================================================================
# Builder: the measurement goes in the DAE, the law is declared as discrete.
# =============================================================================
def qv_droop_d(dae, data, name, backend, default_bus=None):
    """Add the sampled Q(V) characteristic of parent *name*; returns the input symbol ``q_qv_{name}``."""
    params = {key: float(data.get(key, default)) for key, default in _PARAMS.items()}
    if params['Ts'] <= 0.0:
        raise ValueError(f"qv_droop_d of '{name}': Ts must be positive.")

    # continuous measurement: filtered voltage magnitude of the bus
    bus = data.get('bus', default_bus)
    if bus is None:
        raise ValueError(f"qv_droop_d of '{name}': give the 'bus' whose voltage it controls.")
    V_m = bus_voltage(dae, backend, bus, data.get('meas'))

    # Δq_qv is an input written by the controller; V_ref an input set by the operator
    q_qv = backend.symbols(f'q_qv_{name}')
    V_ref = backend.symbols(f'v_ref_qv_{name}')
    v_ref_0 = float(data.get('v_ref', 1.0))
    for u_dict in ('u_ini_dict', 'u_run_dict'):
        dae[u_dict][str(q_qv)] = 0.0
        dae[u_dict][str(V_ref)] = v_ref_0

    dae['h_dict'][f'q_qv_{name}'] = q_qv
    dae['h_dict'][f'v_qv_{name}'] = V_m
    dae['h_dict'][f'v_ref_qv_{name}'] = V_ref

    entry = {'type': 'qv_droop_d', 'name': name}
    entry.update(params)
    dae.setdefault('discrete', {}).setdefault('qvs', []).append(entry)
    return q_qv


# =============================================================================
# Discrete controller (one per parent), stepped by the qvs family orchestrator.
# =============================================================================
class QvDroopD:
    """Sampled ``qv_droop``: Q(V) with dead band, lag and limits."""
    level = 'low'      # called every solver step; it decides itself when a sample is due

    def __init__(self, entry):
        self.name = entry['name']
        self.Ts = entry['Ts']
        self.K = entry['K']
        self.db = entry['db']
        self.Dq_min = entry['Dq_min']
        self.Dq_max = entry['Dq_max']
        T_qv = entry['T_qv']
        self.a = math.exp(-self.Ts / T_qv) if T_qv > 0.0 else 0.0

        # ---- states and signals ----
        self.x = 0.0            # lagged characteristic, before the limit
        self.q_qv = 0.0         # limited response written to the model
        self.v = 1.0            # last sampled voltage
        self.t_next_sample = None
        self.started = False
        self.report = {}

    # -------------------------------------------------------------------------
    def characteristic(self, model):
        """−K·Δv_db for the present voltage (stores the sample)."""
        self.v = model.get_value(f'v_qv_{self.name}')
        Dv = self.v - model.get_value(f'v_ref_qv_{self.name}')
        Dv_db = Dv - min(max(Dv, -self.db), self.db)                 # excess over the dead band
        return -self.K * Dv_db

    def _write(self, model):
        self.q_qv = min(max(self.x, self.Dq_min), self.Dq_max)
        model.set_value(f'q_qv_{self.name}', self.q_qv)

    # -------------------------------------------------------------------------
    def start(self, model):
        """Bumpless start: the lag already on the present characteristic."""
        self.x = self.characteristic(model)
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
            self.x = self.a * self.x + (1.0 - self.a) * self.characteristic(model)
            self._write(model)

        self.report = {'sampled': float(sampled), 'v': self.v,
                       'x': self.x, 'q_qv': self.q_qv}
        return self.report

    def sync(self, model):
        """Called after FaultManager apply()/clear(): nothing to do once started."""
        if not self.started:
            self.start(model)
