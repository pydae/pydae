# pfr_droop_d

*Primary frequency response — pydae-bps model.*

## Model description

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
* ``"pmu"`` — **discrete**: the sliding-window least-squares PMU of
  :mod:`pydae.bps.measurements.pmu` on ``theta_{bus}``, sampled every ``dt`` over a
  window ``Tw`` (defaults 1 ms, 100 ms) and shared with any other controller
  asking for the same PMU on that bus. The frequency fit defaults to
  ``order: 1`` (no overshoot on a step, lags a ramp by ``Tw/2``); ``order: 2``
  is exact on a ramp but overshoots a step by 50 %. ``rocof_pfr`` always comes
  from a quadratic fit over ``Tw_rocof`` (default ``Tw``). Nothing is added to the DAE. It needs a
  ``bus`` and is updated on every call (every solver step), not only every
  ``Ts``.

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
``omega_pfr_{name}`` (the frequency it samples, pu; with the PMU an input the
controller writes, with ``rocof_pfr_{name}``, Hz/s, alongside). Internal signals:
``DiscreteOrchestrator.report['pfrs'][<name>]``.

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `pfr_droop_d` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

### Parameters

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $T_s$ | `-` | 0.1 | s | Sample time |
| $R$ | `-` | 0.05 | pu/pu | Droop: frequency deviation (pu) for a 1 pu power change |
| $db$ | `-` | 0.0 | pu | Dead band, symmetric, in pu of f_n (0.0002 = 10 mHz at 50 Hz) |
| $T_{pfr}$ | `-` | 0.0 | s | Response lag, discretised exactly (ZOH); 0 = no lag |
| $\Delta p_{max}$ | `-` | 1.0 | pu | Upper limit of the response (parent base) |
| $\Delta p_{min}$ | `-` | -1.0 | pu | Lower limit of the response (parent base) |
| $\omega_{ref}$ | `-` | 1.0 | pu | Frequency reference |
| $-$ | `-` | parent's bus / omega_coi | - | Bus whose frequency is measured |
| $-$ | `-` | {type: pll} | - | Frequency measurement: {type: pll} (continuous PLL) or {type: pmu, dt, Tw, order, Tw_rocof, f_n} (sliding-window PMU; order 1 by default) |

### Outputs

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\Delta p_{pfr}$ | `p_pfr` | 0.0 | pu | Power deviation added to the parent's P reference (input written each sample) |
| $\omega$ | `omega_pfr` | 1.0 | pu | Frequency sampled by the droop |
| $\dot f$ | `rocof_pfr` | 0.0 | Hz/s | ROCOF from the PMU (only with freq type pmu) |


## Source

- Module: `pydae.bps.pfrs.pfr_droop_d`
- File: [`packages/pydae-bps/src/pydae/bps/pfrs/pfr_droop_d.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/pfrs/pfr_droop_d.py)
