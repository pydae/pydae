# v_filter

*Measurements — pydae-bps model.*

## Model description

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

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `v_filter` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

### Parameters

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $T_v$ | `T_v_meas` | 0.02 | s | Measurement filter time constant |

### Dynamic States

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $V_m$ | `V_meas` | 1.0 | pu | Measured (filtered) voltage magnitude; also an output |


## Source

- Module: `pydae.bps.measurements.v_filter`
- File: [`packages/pydae-bps/src/pydae/bps/measurements/v_filter.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/measurements/v_filter.py)
