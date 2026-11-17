# -*- coding: utf-8 -*-
r"""
Simple open-loop plant power controller (SPPC), discrete version.

Same dispatch as :mod:`pydae.bps.ppcs.sppc`, but **not part of the DAE**: it runs
outside the solver, sampled every ``Ts`` (default 0.2 s, a centralized plant
controller), called by :class:`pydae.bps.discrete.DiscreteOrchestrator` through
the ``ppcs`` family (:mod:`pydae.bps.ppcs.ppcs_discrete`). It reads the plant
setpoints ``p_poi_ref`` / ``q_poi_ref`` and writes the converters'
``p_s_ppc`` / ``q_s_ppc``, which stay model inputs. There is **no feedback**.

Declared as a ``ppcs`` entry in the HJSON::

    ppcs: [{
        type: "sppc_d",
        name: "POI",
        pvs:  ["LV0101", "LV0102"],   // pv_pq_ss converter names
        bess: ["BESS01", "BESS02"],   // bess_pq_ss converter names
        p_poi_ref: 1.0,               // initial plant active setpoint (pu)
        q_poi_ref: 0.0,               // initial plant reactive setpoint (pu)
        share: false,                 // false: broadcast; true: split by count
        Ts: 0.2,                      // dispatch sample time (s)
        reg_bus: "POI",               // bus whose voltage gates the freeze (default: name)
        freeze_v: 0.8                 // freeze dispatch below this voltage (pu)
    }]

**Low-voltage freeze.** While the regulated bus voltage is below ``freeze_v``
(default 0.8 pu) the dispatch is *frozen* -- the converter setpoints are held so
the plant controller does not fight the local ride-through relay during a fault
-- and it resumes automatically once the voltage recovers. ``reg_bus`` defaults
to the controller ``name``; if no bus has that name the freeze is disabled with
a warning (an explicit ``reg_bus`` that does not exist is an error).

**Dispatch law.** ``share=false``: ``p_s_ppc = p_poi_ref`` for every converter;
``share=true``: ``p_s_ppc = p_poi_ref / N``. The converters' initial
``p_s_ppc`` / ``q_s_ppc`` are set to that value at build time, so ``ini()``
starts on the dispatched point.

Because the dispatch reads its setpoints from the model, it also works over the
real-time API where ``p_poi_ref`` / ``q_poi_ref`` are written via
``POST /setpoints``. Internal signals:
``DiscreteOrchestrator.report['ppcs'][<name>]``.
"""
import warnings

from pydae.bps.ppcs.sppc import converters_of


def descriptions():
    """Single source of truth for SPPC_D inputs and settings (no states)."""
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
    d += [{"type": "Parameter", "tex": "T_s", "data": "Ts", "model": "-",
           "default": 0.2, "description": "Dispatch sample time", "units": "s"}]
    d += [{"type": "Parameter", "tex": "V_{freeze}", "data": "freeze_v",
           "model": "-", "default": 0.8,
           "description": "Dispatch frozen while V(reg_bus) is below this value",
           "units": "pu"}]
    return d


def resolve_reg_bus(dae, data, name, kind):
    """Bus whose voltage gates a plant controller's low-voltage freeze.

    ``data['reg_bus']`` if given (must exist), else ``name`` if a bus has that
    name, else ``None`` (freeze disabled, with a warning).
    """
    buses = {str(v)[2:] for v in list(dae['y_ini']) + list(dae['y_run'])
             if str(v).startswith('V_')}
    reg_bus = data.get('reg_bus')
    if reg_bus is not None:
        if str(reg_bus) not in buses:
            raise ValueError(f"{kind} '{name}': reg_bus '{reg_bus}' is not a bus.")
        return str(reg_bus)
    if str(name) in buses:
        return str(name)
    warnings.warn(f"{kind} '{name}': no bus named '{name}' and no reg_bus given; "
                  f"the low-voltage freeze is disabled.", stacklevel=3)
    return None


def sppc_d(dae, data, name, backend):
    """Add the discrete SPPC *name*: inputs only, plus its discrete declaration.

    Registers ``p_poi_ref`` / ``q_poi_ref`` (names overridable via ``p_ref_name``
    / ``q_ref_name``) as runtime inputs and appends the resolved configuration
    to ``dae['discrete']['ppcs']`` for :class:`SppcD`. Adds no equations.
    """
    p_ref_name = data.get('p_ref_name', 'p_poi_ref')
    q_ref_name = data.get('q_ref_name', 'q_poi_ref')
    p_ref_0 = float(data.get('p_poi_ref', 1.0))
    q_ref_0 = float(data.get('q_poi_ref', 0.0))
    Ts = float(data.get('Ts', 0.2))
    if Ts <= 0.0:
        raise ValueError(f"sppc_d '{name}': Ts must be positive.")

    for d, val in ((p_ref_name, p_ref_0), (q_ref_name, q_ref_0)):
        dae['u_ini_dict'][d] = val
        dae['u_run_dict'][d] = val
        dae['h_dict'][d] = backend.symbols(d)   # also an output

    converters = converters_of(dae, data, name)
    share = bool(data.get('share', False))
    k = 1.0 / len(converters) if share and converters else 1.0
    # start on the dispatched point, so the first sample is not a step
    for conv in converters:
        for u_dict in ('u_ini_dict', 'u_run_dict'):
            dae[u_dict][f'p_s_ppc_{conv}'] = k * p_ref_0
            dae[u_dict][f'q_s_ppc_{conv}'] = k * q_ref_0

    dae.setdefault('discrete', {}).setdefault('ppcs', []).append(
        {'type': 'sppc_d', 'name': name,
         'p_ref': p_ref_name, 'q_ref': q_ref_name,
         'converters': converters, 'share': share, 'Ts': Ts,
         'reg_bus': resolve_reg_bus(dae, data, name, 'sppc_d'),
         'freeze_v': float(data.get('freeze_v', 0.8))})


# =============================================================================
# Discrete controller (one per SPPC), stepped by the ppcs family orchestrator.
# =============================================================================
class SppcD:
    """Open-loop plant dispatch of one SPPC, sampled every ``Ts``."""
    level = 'low'      # stepped every solver step; it gates its own Ts

    def __init__(self, entry):
        self.name = entry['name']
        self.p_ref = entry['p_ref']
        self.q_ref = entry['q_ref']
        self.converters = list(entry['converters'])
        self.share = entry['share']
        self.Ts = entry['Ts']
        self.reg_bus = entry.get('reg_bus')
        self.freeze_v = entry.get('freeze_v', 0.8)
        self.t_next_sample = None
        self.report = {}

    def frozen(self, model):
        """True while the regulated bus voltage is below ``freeze_v``."""
        return (self.reg_bus is not None
                and model.get_value(f'V_{self.reg_bus}') < self.freeze_v)

    def step(self, model, t=None):
        """Dispatch the plant references if a sample is due and not frozen."""
        if t is None:
            t = getattr(model, 't', None)
        sampled = (t is None or self.t_next_sample is None
                   or t >= self.t_next_sample - 1e-9)
        frozen = False
        if sampled:
            if t is not None:
                base = t if self.t_next_sample is None else self.t_next_sample
                nxt = base + self.Ts
                # clamp forward after a long gap instead of bursting catch-up samples
                self.t_next_sample = nxt if nxt > t else t + self.Ts
            frozen = self.frozen(model)
            if not frozen:                       # frozen: hold setpoints (low voltage)
                k = 1.0 / len(self.converters) if self.share and self.converters else 1.0
                p_i = k * model.get_value(self.p_ref)
                q_i = k * model.get_value(self.q_ref)
                for conv in self.converters:
                    model.set_value(f'p_s_ppc_{conv}', p_i)
                    model.set_value(f'q_s_ppc_{conv}', q_i)
        self.report = {'sampled': float(sampled), 'frozen': float(frozen)}
        return self.report

    def sync(self, model):
        """Called after FaultManager apply()/clear(): open loop, nothing to latch."""
