# qv_droop_d

*Q(V) characteristics — pydae-bps model.*

## Model description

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

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `qv_droop_d` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

### Parameters

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $T_s$ | `-` | 0.1 | s | Sample time |
| $K$ | `-` | 10.0 | pu/pu | Slope: reactive power (parent base) per pu of voltage deviation beyond the dead band |
| $db$ | `-` | 0.0 | pu | Voltage dead band, symmetric |
| $T_{qv}$ | `-` | 0.0 | s | Response lag, discretised exactly (ZOH); 0 = no lag |
| $\Delta q_{max}$ | `-` | 1.0 | pu | Upper limit of the response (parent base) |
| $\Delta q_{min}$ | `-` | -1.0 | pu | Lower limit of the response (parent base) |
| $-$ | `-` | parent's bus | - | Bus whose filtered voltage is sampled |

### Inputs

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $V_{ref}$ | `v_ref_qv` | 1.0 | pu | Voltage setpoint of the characteristic |

### Outputs

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\Delta q_{qv}$ | `q_qv` | 0.0 | pu | Reactive-power deviation added to the parent's Q reference (input written each sample) |
| $V_m$ | `v_qv` | 1.0 | pu | Voltage sampled by the characteristic |


## Source

- Module: `pydae.bps.qvs.qv_droop_d`
- File: [`packages/pydae-bps/src/pydae/bps/qvs/qv_droop_d.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/qvs/qv_droop_d.py)
