# qv_droop

*Q(V) characteristics — pydae-bps model.*

## Model description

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

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `qv_droop` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

### Parameters

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $K$ | `K_v_qv` | 10.0 | pu/pu | Slope: reactive power (parent base) per pu of voltage deviation beyond the dead band |
| $db$ | `db_qv` | 0.0 | pu | Voltage dead band, symmetric |
| $T_{qv}$ | `T_qv` | 0.0 | s | Response lag; 0 = algebraic (no state) |
| $\Delta q_{max}$ | `Dq_max_qv` | 1.0 | pu | Upper limit of the response (parent base) |
| $\Delta q_{min}$ | `Dq_min_qv` | -1.0 | pu | Lower limit of the response (parent base) |
| $-$ | `-` | parent's bus | - | Bus whose filtered voltage is used |

### Inputs

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $V_{ref}$ | `v_ref_qv` | 1.0 | pu | Voltage setpoint of the characteristic |

### Dynamic States

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $x_{qv}$ | `x_qv` | 0.0 | pu | Lagged response (only if T_qv > 0) |

### Algebraic States

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\Delta q_{qv}$ | `q_qv` | 0.0 | pu | Reactive-power deviation added to the parent's Q reference |

### Outputs

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $V_m$ | `v_qv` | 1.0 | pu | Voltage used by the characteristic |


## Source

- Module: `pydae.bps.qvs.qv_droop`
- File: [`packages/pydae-bps/src/pydae/bps/qvs/qv_droop.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/qvs/qv_droop.py)
