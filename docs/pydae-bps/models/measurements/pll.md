# pll

*Measurements — pydae-bps model.*

## Model description

Bus frequency measurement ``pll``: phasor PLL, continuous, in the DAE.

A measurement is built **once per bus** and reused by every controller that
asks for it, so a PPC and its frequency response read the same signal. It is
not an HJSON entry of its own: functions such as ``pfr_droop`` build it through
:func:`bus_frequency` (their optional ``pll`` block overrides the defaults).
For a discrete measurement outside the DAE see :mod:`pydae.bps.measurements.pmu`.

The network is phasor: the bus angle :math:`\theta` is measured in the frame
rotating at :math:`\omega_{coi}`. A PLL locks :math:`\theta_{pll}` to it and its
frequency estimate is the bus frequency, in pu of the nominal frequency
:math:`f_n`:

.. math::

    v_{pll}            &= V \sin(\theta - \theta_{pll}) \\
    \Delta\omega_{pll} &= K_p\, v_{pll} + K_i\, \xi_{pll} \\
    \dot\xi_{pll}      &= v_{pll} \\
    \dot\theta_{pll}   &= 2\pi f_n\, (1 + \Delta\omega_{pll} - \omega_{coi}) \\
    T_f\,\dot\omega_{f} &= 1 + \Delta\omega_{pll} - \omega_{f}

:math:`\omega_f` (``omega_pll_{bus}``) is the measured frequency, filtered by
:math:`T_f`. The defaults, :math:`K_p = 0.3`, :math:`K_i = 12`, put the PLL near
10 Hz with damping 0.75 (:math:`s^2 + 2\pi f_n K_p s + 2\pi f_n K_i`);
:math:`T_f = 0.02` s.

Names (``{bus}`` = bus name): states ``theta_pll_{bus}``, ``xi_pll_{bus}``,
``omega_pll_{bus}``; parameters ``K_p_pll_{bus}``, ``K_i_pll_{bus}``,
``T_f_pll_{bus}``, ``f_n_pll_{bus}``; output ``omega_pll_{bus}``.

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `pll` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

### Parameters

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $K_p$ | `K_p_pll` | 0.3 | pu/pu | Proportional gain (pu frequency per pu voltage) |
| $K_i$ | `K_i_pll` | 12.0 | pu/(pu·s) | Integral gain |
| $T_f$ | `T_f_pll` | 0.02 | s | Output frequency filter time constant |
| $f_n$ | `f_n_pll` | 50.0 | Hz | Nominal frequency |

### Dynamic States

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\theta_{pll}$ | `theta_pll` | 0.0 | rad | PLL angle (COI frame) |
| $\xi_{pll}$ | `xi_pll` | 0.0 | pu | PI integrator |
| $\omega_f$ | `omega_pll` | 1.0 | pu | Measured (filtered) frequency; also an output |


## Source

- Module: `pydae.bps.measurements.pll`
- File: [`packages/pydae-bps/src/pydae/bps/measurements/pll.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/measurements/pll.py)
