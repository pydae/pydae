# -*- coding: utf-8 -*-
r"""
Plant power controller ``ppc_pi_d``: the discrete-time version of ``ppc_pi``.

Same controller as :mod:`pydae.bps.ppcs.ppc_pi`, but **not part of the DAE**: it
runs outside the solver, sampled every ``Ts``, called by
:class:`pydae.bps.discrete.DiscreteOrchestrator` through the ``ppcs`` family
(:mod:`pydae.bps.ppcs.ppcs_discrete`). It reads the POI line flow and writes the
converters' ``p_s_ppc_<conv>`` / ``q_s_ppc_<conv>``, which stay model inputs.

Each sample (Q is the same)::

    ε     = p* − p_poi
    u     = K_pp·ε + K_pi·ξ                               PI
    cmd   = sat(u, [min, max])  ->  p_s_ppc_<conv> = cmd  (every converter)
    ξ    += Ts·(ε + K_aw·(cmd − u))                       back-calculation anti-windup

* Discretisation: forward Euler, updated after the output. For the unity-gain
  plant it is stable while ``K_i·Ts < 2`` (checked at build). Retune ``K_i``
  with ``Ts``: the slower the sampling, the lower the integral gain.
* **Low-voltage freeze.** While ``V_<reg_bus>`` is below ``freeze_v`` (0.8 pu) a
  due sample is skipped: integrators and converter references are held (no
  wind-up, no fighting the converters' FRT); the controller resumes from the
  held state. ``reg_bus`` defaults to the PPC name; if no bus has that name the
  freeze is disabled with a warning.
* Start-up: :meth:`PpcPiD.settle` moves ``ini()`` to the PPC equilibrium (the
  POI on its setpoints, losses included), then the first call starts bumpless
  from the present converter references.

HJSON ``ppcs`` entry (the keys of ``ppc_pi`` plus ``Ts``, ``reg_bus``, ``freeze_v``)::

    ppcs: [{
        type: "ppc_pi_d", name: "POI", Ts: 0.1,
        pvs: ["PV1", "PV2"], bess: [],
        poi_line: "POI_GRID", poi_sign: -1.0,
        p_poi_ref: 0.8, q_poi_ref: 0.0,
        K_pp: 0.1, K_pi: 2.0, K_qp: 0.1, K_qi: 2.0, K_aw: 1.0,
        p_max: 1.0, p_min: 0.0, q_max: 0.6, q_min: -0.6,
        reg_bus: "POI", freeze_v: 0.8
    }]

Inputs (changeable with ``model.set_value``): ``p/q_poi_ref_<name>``. Outputs
(``h_dict``), named as in ``ppc_pi``: ``p/q_poi_<name>``, ``p/q_pi_<name>``
(before the limit), ``p/q_cmd_<name>``. The controller signals are computed
outside the DAE, so ``p/q_pi`` and ``p/q_cmd`` are inputs of the same name that
the controller writes every sample (do not set them yourself). Internal
signals: ``DiscreteOrchestrator.report['ppcs'][<name>]``.
"""
from pydae.bps.ppcs.ppc_pi import _PARAMS as _PI_PARAMS
from pydae.bps.ppcs.sppc import converters_of
from pydae.bps.ppcs.sppc_d import resolve_reg_bus

_PARAMS = {**_PI_PARAMS, 'Ts': 0.1, 'poi_sign': -1.0, 'freeze_v': 0.8}


def descriptions():
    """Single source of truth for ``ppc_pi_d`` settings, inputs and outputs.

    No states or equations: gains and settings are fixed at build time (they are
    not model parameters). Model names carry the ``_{name}`` suffix.
    """
    d = []
    d += [{"type": "Parameter", "tex": "T_s", "data": "Ts", "model": "-", "default": 0.1, "description": "Sample time; forward-Euler integrator stable while K_i·Ts < 2", "units": "s"}]
    d += [{"type": "Parameter", "tex": "K_{pp}", "data": "K_pp", "model": "-", "default": 0.1, "description": "P proportional gain", "units": "pu/pu"}]
    d += [{"type": "Parameter", "tex": "K_{pi}", "data": "K_pi", "model": "-", "default": 2.0, "description": "P integral gain (continuous)", "units": "pu/(pu·s)"}]
    d += [{"type": "Parameter", "tex": "K_{qp}", "data": "K_qp", "model": "-", "default": 0.1, "description": "Q proportional gain", "units": "pu/pu"}]
    d += [{"type": "Parameter", "tex": "K_{qi}", "data": "K_qi", "model": "-", "default": 2.0, "description": "Q integral gain (continuous)", "units": "pu/(pu·s)"}]
    d += [{"type": "Parameter", "tex": "K_{aw}", "data": "K_aw", "model": "-", "default": 1.0, "description": "Anti-windup back-calculation gain; 0 = off", "units": "-"}]
    d += [{"type": "Parameter", "tex": "p_{max}", "data": "p_max", "model": "-", "default": 1.0, "description": "P command upper limit", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "p_{min}", "data": "p_min", "model": "-", "default": 0.0, "description": "P command lower limit", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "q_{max}", "data": "q_max", "model": "-", "default": 0.6, "description": "Q command upper limit", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "q_{min}", "data": "q_min", "model": "-", "default": -0.6, "description": "Q command lower limit", "units": "pu"}]
    d += [{"type": "Parameter", "tex": "\\sigma", "data": "poi_sign", "model": "-", "default": -1.0, "description": "+1 if the POI line flow is positive when the plant exports", "units": "-"}]
    d += [{"type": "Parameter", "tex": "V_{freeze}", "data": "freeze_v", "model": "-", "default": 0.8, "description": "Controller frozen while V(reg_bus) is below this value", "units": "pu"}]
    d += [{"type": "Input", "tex": "p^*", "data": "p_poi_ref", "model": "p_poi_ref", "default": 0.8, "description": "POI active-power setpoint (plant base)", "units": "pu"}]
    d += [{"type": "Input", "tex": "q^*", "data": "q_poi_ref", "model": "q_poi_ref", "default": 0.0, "description": "POI reactive-power setpoint (plant base)", "units": "pu"}]
    d += [{"type": "Output", "tex": "p_{poi}", "data": "-", "model": "p_poi", "default": 0.0, "description": "POI active power, positive = export (plant base)", "units": "pu"}]
    d += [{"type": "Output", "tex": "q_{poi}", "data": "-", "model": "q_poi", "default": 0.0, "description": "POI reactive power, positive = export (plant base)", "units": "pu"}]
    d += [{"type": "Output", "tex": "u_p", "data": "-", "model": "p_pi", "default": 0.0, "description": "P PI output before the limit (written each sample)", "units": "pu"}]
    d += [{"type": "Output", "tex": "u_q", "data": "-", "model": "q_pi", "default": 0.0, "description": "Q PI output before the limit (written each sample)", "units": "pu"}]
    d += [{"type": "Output", "tex": "p_{cmd}", "data": "-", "model": "p_cmd", "default": 0.0, "description": "Limited P command sent to every converter (written each sample)", "units": "pu"}]
    d += [{"type": "Output", "tex": "q_{cmd}", "data": "-", "model": "q_cmd", "default": 0.0, "description": "Limited Q command sent to every converter (written each sample)", "units": "pu"}]
    return d


# =============================================================================
# Builder: adds no equations, only inputs/outputs and the discrete declaration.
# =============================================================================
def ppc_pi_d(dae, data, name, backend):
    """Add the discrete ``ppc_pi_d`` plant controller *name* (see module docstring)."""
    converters = converters_of(dae, data, name)
    if not converters:
        raise ValueError(f"ppc_pi_d '{name}': give at least one converter in 'pvs' or 'bess'.")
    params = {key: float(data.get(key, default)) for key, default in _PARAMS.items()}
    if params['Ts'] <= 0.0:
        raise ValueError(f"ppc_pi_d '{name}': Ts must be positive.")
    for ki in ('K_pi', 'K_qi'):
        if params[ki] * params['Ts'] >= 2.0:
            raise ValueError(f"ppc_pi_d '{name}': {ki}·Ts = {params[ki] * params['Ts']:g} >= 2, "
                             "the sampled integrator would be unstable; reduce Ts or the gain.")
    poi_line = data['poi_line']
    p_ref_0 = float(data.get('p_poi_ref', 0.8))
    q_ref_0 = float(data.get('q_poi_ref', 0.0))

    # inputs; p/q_pi and p/q_cmd only carry controller signals written by PpcPiD
    inputs = {
        f'p_poi_ref_{name}': p_ref_0, f'q_poi_ref_{name}': q_ref_0,
        f'p_pi_{name}': p_ref_0, f'q_pi_{name}': q_ref_0,
        f'p_cmd_{name}': p_ref_0, f'q_cmd_{name}': q_ref_0,
    }
    for u_name, u_value in inputs.items():
        dae['u_ini_dict'][u_name] = u_value
        dae['u_run_dict'][u_name] = u_value
        dae['h_dict'][u_name] = backend.symbols(u_name)          # also an output

    # POI flow in plant base, as in ppc_pi
    S_base = backend.symbols('S_base')
    P_b = sum(backend.symbols(f'S_n_{conv}') for conv in converters)
    for x in 'pq':
        line = backend.symbols(f'{x}_line_pu_{poi_line}')
        dae['h_dict'][f'{x}_poi_{name}'] = params['poi_sign'] * line * S_base / P_b

    # converters start on the setpoints (plant gain ~1); settle() removes the losses
    for conv in converters:
        for u_dict in ('u_ini_dict', 'u_run_dict'):
            dae[u_dict][f'p_s_ppc_{conv}'] = p_ref_0
            dae[u_dict][f'q_s_ppc_{conv}'] = q_ref_0

    entry = {'type': 'ppc_pi_d', 'name': name, 'converters': converters, 'poi_line': poi_line,
             'reg_bus': resolve_reg_bus(dae, data, name, 'ppc_pi_d')}
    entry.update(params)
    dae.setdefault('discrete', {}).setdefault('ppcs', []).append(entry)


# =============================================================================
# Discrete controller (one per PPC), stepped by the ppcs family orchestrator.
# =============================================================================
class PpcPiD:
    """Sampled ``ppc_pi``: P and Q PI with back-calculation anti-windup."""
    level = 'low'      # stepped every solver step; it gates its own Ts

    def __init__(self, entry):
        self.name = entry['name']
        self.converters = list(entry['converters'])
        self.Ts = entry['Ts']
        self.K_p = {'p': entry['K_pp'], 'q': entry['K_qp']}
        self.K_i = {'p': entry['K_pi'], 'q': entry['K_qi']}
        self.K_aw = entry['K_aw']
        self.lim = {'p': (entry['p_min'], entry['p_max']), 'q': (entry['q_min'], entry['q_max'])}
        self.reg_bus = entry.get('reg_bus')
        self.freeze_v = entry.get('freeze_v', 0.8)

        # ---- states ----
        self.xi = {'p': 0.0, 'q': 0.0}       # integrators
        self.cmd = {'p': 0.0, 'q': 0.0}      # commands sent to the converters
        self.u = {'p': 0.0, 'q': 0.0}
        self.t_next_sample = None
        self.started = False
        self.report = {}

    # -------------------------------------------------------------------------
    def refs(self, model):
        return {x: model.get_value(f'{x}_poi_ref_{self.name}') for x in 'pq'}

    def poi(self, model):
        """POI flow, plant base (positive = export)."""
        return {x: model.get_value(f'{x}_poi_{self.name}') for x in 'pq'}

    def frozen(self, model):
        """True while the regulated bus voltage is below ``freeze_v``."""
        return self.reg_bus is not None and model.get_value(f'V_{self.reg_bus}') < self.freeze_v

    def _write(self, model):
        for conv in self.converters:
            model.set_value(f'p_s_ppc_{conv}', self.cmd['p'])
            model.set_value(f'q_s_ppc_{conv}', self.cmd['q'])
        for x in 'pq':
            model.set_value(f'{x}_cmd_{self.name}', self.cmd[x])
            model.set_value(f'{x}_pi_{self.name}', self.u[x])

    # -------------------------------------------------------------------------
    def start(self, model):
        """Bumpless start: integrators such that the PI gives the present references."""
        conv = self.converters[0]
        ref, poi = self.refs(model), self.poi(model)
        self.cmd = {'p': model.get_value(f'p_s_ppc_{conv}'), 'q': model.get_value(f'q_s_ppc_{conv}')}
        for x in 'pq':
            pre = self.K_p[x] * (ref[x] - poi[x])
            self.xi[x] = (self.cmd[x] - pre) / self.K_i[x] if self.K_i[x] != 0.0 else 0.0
            self.u[x] = self.cmd[x]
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
        frozen = False
        if sampled:
            nxt = self.t_next_sample + self.Ts
            self.t_next_sample = nxt if nxt > t else t + self.Ts     # no burst after a long gap
            frozen = self.frozen(model)                          # low voltage: hold everything
        if sampled and not frozen:
            ref, poi = self.refs(model), self.poi(model)
            for x in 'pq':
                eps = ref[x] - poi[x]
                u = self.K_p[x] * eps + self.K_i[x] * self.xi[x]
                lo, hi = self.lim[x]
                cmd = min(max(u, lo), hi)
                self.xi[x] += self.Ts * (eps + self.K_aw * (cmd - u))   # after the output
                self.u[x], self.cmd[x] = u, cmd
            self._write(model)

        self.report = {'sampled': float(sampled), 'frozen': float(frozen),
                       'p_cmd': self.cmd['p'], 'q_cmd': self.cmd['q'],
                       'p_pi': self.u['p'], 'q_pi': self.u['q'],
                       'xi_p': self.xi['p'], 'xi_q': self.xi['q']}
        return self.report

    def sync(self, model):
        """Called after FaultManager apply()/clear(): nothing to do once started."""
        if not self.started:
            self.start(model)

    def settle(self, model, tol=1e-9, max_iter=50):
        """Move ``model.ini()`` to the PPC equilibrium (POI on its setpoints).

        The PPC is not in the DAE, so ``ini()`` does not include it. This loop
        corrects the converter references by the POI error (plant gain ~1) and
        repeats ``ini()`` until the error is below ``tol``. Call it once, after
        ``model.ini()``; the next step starts the controller bumpless from there.
        """
        conv = self.converters[0]
        for iteration in range(max_iter):
            ref, poi = self.refs(model), self.poi(model)
            err = {x: ref[x] - poi[x] for x in 'pq'}
            if max(abs(e) for e in err.values()) < tol:
                break
            new_refs = {}
            for x in 'pq':
                new = model.get_value(f'{x}_s_ppc_{conv}') + err[x]
                new_refs.update({f'{x}_s_ppc_{c}': new for c in self.converters})
            previous = {n: model.get_value(n) for n in list(model.x_list) + list(model.y_ini_list)}
            model.ini(new_refs, xy_0=previous)
        else:
            raise RuntimeError(f"ppc_pi_d '{self.name}': settle() did not converge.")
        self.started = False
        return iteration
