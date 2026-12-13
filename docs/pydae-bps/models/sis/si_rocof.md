# si_rocof

*Synthetic inertia — pydae-bps model.*

## Model description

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

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `si_rocof` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

### Parameters

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $H$ | `H_si` | 5.0 | s | Synthetic inertia constant on the parent's rating |
| $db$ | `db_si` | 0.0 | Hz/s | RoCoF dead band, symmetric (stored in pu/s: db/f_n) |
| $T_{si}$ | `T_si` | 0.0 | s | Response lag; 0 = algebraic (no state) |
| $\Delta p_{max}$ | `Dp_max_si` | 1.0 | pu | Upper limit of the response (parent base) |
| $\Delta p_{min}$ | `Dp_min_si` | -1.0 | pu | Lower limit of the response (parent base) |
| $f_n$ | `f_n_si` | 50.0 | Hz | Nominal frequency (RoCoF to pu/s) |
| $-$ | `-` | parent's bus | - | Bus whose PMU RoCoF is used |
| $-$ | `-` | {type: pmu} | - | PMU settings: dt, Tw, Tw_rocof, order, f_n or class (P/M, Fs) |

### Dynamic States

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $x_{si}$ | `x_si` | 0.0 | pu | Lagged response (only if T_si > 0) |

### Algebraic States

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\Delta p_h$ | `p_si` | 0.0 | pu | Power deviation added to the parent's P reference |

### Outputs

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\dot f$ | `rocof_si` | 0.0 | Hz/s | RoCoF used by the function |


## Source

- Module: `pydae.bps.sis.si_rocof`
- File: [`packages/pydae-bps/src/pydae/bps/sis/si_rocof.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/sis/si_rocof.py)
