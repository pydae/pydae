# pfr_droop

*Primary frequency response — pydae-bps model.*

## Model description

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

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `pfr_droop` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

### Parameters

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $R$ | `R_pfr` | 0.05 | pu/pu | Droop: frequency deviation (pu) for a 1 pu power change |
| $db$ | `db_pfr` | 0.0 | pu | Dead band, symmetric, in pu of f_n (0.0002 = 10 mHz at 50 Hz) |
| $T_{pfr}$ | `T_pfr` | 0.0 | s | Response lag; 0 = algebraic (no state) |
| $\Delta p_{max}$ | `Dp_max_pfr` | 1.0 | pu | Upper limit of the response (parent base) |
| $\Delta p_{min}$ | `Dp_min_pfr` | -1.0 | pu | Lower limit of the response (parent base) |
| $\omega_{ref}$ | `omega_ref_pfr` | 1.0 | pu | Frequency reference |
| $-$ | `-` | parent's bus / omega_coi | - | Bus whose frequency is used |
| $-$ | `-` | {type: pll} | - | Frequency measurement: {type: pll} (continuous PLL) or {type: pmu, dt, Tw, order, Tw_rocof, f_n} (discrete PMU written into omega_pmu_<bus>) |

### Dynamic States

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $x_{pfr}$ | `x_pfr` | 0.0 | pu | Lagged response (only if T_pfr > 0) |

### Algebraic States

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\Delta p_{pfr}$ | `p_pfr` | 0.0 | pu | Power deviation added to the parent's P reference |

### Outputs

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\omega$ | `omega_pfr` | 1.0 | pu | Frequency used by the droop |


## Source

- Module: `pydae.bps.pfrs.pfr_droop`
- File: [`packages/pydae-bps/src/pydae/bps/pfrs/pfr_droop.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/pfrs/pfr_droop.py)
