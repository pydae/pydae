# pmu

*Measurements — pydae-bps model.*

## Model description

Sliding-window least-squares PMU estimator: phase angle, frequency (FREQ) and
rate of change of frequency (DFREQ / ROCOF), from a linear or quadratic fit.

One shared, discrete-domain measurement for every controller that needs a bus
frequency or its ROCOF (frequency responses, plant controllers, protection,
load models such as ``dc_jrm``). It lives **outside the DAE**, like a real PMU:
it is sampled every ``dt`` and adds no states. For a continuous measurement
inside the DAE use the PLL of :func:`pydae.bps.measurements.pll.bus_frequency`.

Two layers:

* :class:`QuadraticPmu` — the estimator alone, numpy only, no pydae. Feed it an
  angle per sample (from a model, a recorded PMU stream or a test signal).
* :class:`BusPmu` — the adapter to a pydae-bps model: samples ``theta_<bus>``
  on its own ``dt`` clock, whatever the solver step, and removes the rotating
  reference frame (see below). :func:`bus_pmu` returns one shared instance per
  (model, bus, settings), so every controller on a bus reads the same signal.

Estimator
---------
The last :math:`N = T_w/\Delta t + 1` samples, at times
:math:`\tau_i = -(N-1-i)\,\Delta t` relative to the newest one
(:math:`\tau_{N-1} = 0`), are fitted in the least-squares sense by a
polynomial of ``order`` 2 (default) or 1,

.. math::

    \theta(\tau) \approx a + b\,\tau + c\,\tau^2 \qquad (c = 0 \text{ for order } 1)

and the fit is evaluated at the window endpoint :math:`\tau = 0`:

.. math::

    \hat\theta = a, \qquad
    f = f_0 + \frac{b}{2\pi}, \qquad
    \dot f = \frac{2c}{2\pi}

where :math:`f_0` is the frequency of the frame the angle is measured in (the
nominal frequency for a PMU angle). DFREQ always comes from a **quadratic**
fit (a line has no curvature), over its own window ``Tw_rocof`` (default
``Tw``); with ``order=2`` and equal windows both come from the same fit.

The coefficients are linear in the samples, :math:`[a, b, 2c]^T =
W\,\theta_{window}` with :math:`W = \mathrm{diag}(1, 1, 2)\,(V^T V)^{-1} V^T` and
:math:`V` the Vandermonde matrix of the :math:`\tau_i`. :math:`W` is computed
once, on the time axis normalised by the window for conditioning, so each
estimate is one ``numpy.dot`` (two with separate windows) into preallocated
memory.

Ring buffer: every sample is written twice, at ``k`` and ``k + N`` of a 2N
array (N the longer window), so each window is always one contiguous slice.
The slices are created once too, so an update allocates no arrays.

Angles may come wrapped (as from a PMU): each sample is unwrapped against the
previous one, which is exact while the angle moves less than π per sample
(:math:`|f - f_0| < 1/(2\Delta t)`, 500 Hz at 1 ms). The buffer is shifted by
whole turns, in place, when the accumulated angle grows large, so precision
does not degrade on long runs. The returned angle is wrapped to (−π, π].

Behaviour worth knowing (``order`` decides the FREQ trade-off):

* ``order=2``: exact for a quadratic angle (constant ROCOF). A frequency
  *step* is not: the endpoint fit **overshoots by 50 % of the step**, peaking
  about :math:`0.59\,T_w` after it, and settles exactly :math:`T_w` after it,
  whatever the window.
* ``order=1``: a step is a **monotone** rise, no overshoot, settled exactly
  :math:`T_w` after it; under a constant ROCOF FREQ lags by :math:`T_w/2`
  (12.5 mHz at −0.5 Hz/s, 50 ms). Exact for a constant frequency.
* DFREQ (quadratic, any ``order``) spikes on a frequency step to about
  :math:`1.85\,\Delta f/T_{w,rocof}` (7 Hz/s for 0.2 Hz at 50 ms). Size ROCOF
  thresholds for that, or use a longer ``Tw_rocof``.
* Endpoint estimates amplify noise, the derivative ones most (DFREQ grows like
  :math:`T_w^{-5/2}`). A longer window is smoother and slower; typical choices
  are 20–100 ms for FREQ and 100–500 ms for ROCOF (two estimators on one bus
  are fine).
* Until N samples have arrived the buffer is padded with the first sample:
  ``ready`` is False and the estimates are biased toward :math:`f_0` and 0.

pydae frame
-----------
A pydae-bps bus angle ``theta_<bus>`` is measured in the frame rotating at
:math:`\omega_{coi}` (pu of :math:`f_n`). :class:`BusPmu` adds that frame's own
angle, integrated (trapezoidal) from ``omega_coi`` between samples,

.. math::

    \theta_{nom}(t) = \theta_{bus}(t) + 2\pi f_n \int (\omega_{coi} - 1)\,dt

so the estimator sees the angle relative to the nominal frame, as a PMU does,
and FREQ and DFREQ are absolute (they include the COI motion). Without an
``omega_coi`` variable the frame is taken as nominal.

Typical use in a discrete controller::

    from pydae.bps.measurements.pmu import bus_pmu

    class MyController:
        def __init__(self, ...):
            self.pmu = None

        def step(self, model, t):
            if self.pmu is None:
                self.pmu = bus_pmu(model, 'POI', dt=0.001, Tw=0.1)
            self.pmu.update(model, t)              # safe to call from many controllers
            f, rocof = self.pmu.freq, self.pmu.dfreq

Performance-class presets
-------------------------
:func:`pmu_class_settings` (or ``class: "P" | "M"`` in a ``freq: {type: "pmu"}``
block) sets the windows from the IEC/IEEE 60255-118-1 / IEEE C37.118.1a step
response-time limits, so the PMU is the **slowest one the class allows** — the
conservative choice for a controller study:

=====  ====================  ======================  =====
class  ``Tw`` (FREQ)         ``Tw_rocof`` (DFREQ)    order
=====  ====================  ======================  =====
P      4.5/f_n (90 ms @50)   6/f_n (120 ms @50)      2
M      14/F_s                14/F_s                  2
=====  ====================  ======================  =====

``F_s`` is the reporting rate (frames/s, default ``f_n``). A sliding window
forgets a disturbance completely after its length, so the step response time is
at most ``Tw`` (``Tw_rocof``) by construction. ``order`` 2 because the
estimator reports at the window end, with no timestamp compensation: order 1
would lag the standard's ±1 Hz/s ramp by ``Tw/2`` (45 mHz for class P),
whereas order 2 tracks it exactly. The standard does not limit the frequency
overshoot on a step (it limits the phasor's), so order 2's 50 % overshoot is
allowed. Explicit ``Tw``/``Tw_rocof``/``order`` override the preset.
The M-class FREQ limit (14/F_s) is the value commonly cited for the 2014
amendment; check it against the standard text before relying on it for
compliance.

Call ``update`` every solver step. If the solver step is longer than ``dt``,
the missing samples are interpolated linearly between the last sample and the
present value; keep ``dt`` a divisor of the solver step for real PMU behaviour.

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `pmu` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

### Parameters

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\Delta t$ | `-` | 0.001 | s | Sample time |
| $T_w$ | `-` | 0.1 | s | Window of the angle/FREQ fit; round(Tw/dt) + 1 samples |
| $-$ | `-` | 2 | - | Order of the angle/FREQ fit: 2 exact on a ramp, overshoots a step 50 %; 1 no overshoot, lags a ramp Tw/2 |
| $T_{w,rocof}$ | `-` | Tw | s | Window of the quadratic DFREQ fit |
| $f_n$ | `-` | 50.0 | Hz | Nominal frequency (frame of the PMU angle) |

### Outputs

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\hat\theta$ | `theta` | 0.0 | rad | Smoothed angle at the window end, wrapped (attribute) |
| $f$ | `freq` | 50.0 | Hz | Frequency FREQ, absolute (attribute; omega = freq/f_n in pu) |
| $\dot f$ | `dfreq` | 0.0 | Hz/s | Rate of change of frequency DFREQ / ROCOF (attribute) |


## Source

- Module: `pydae.bps.measurements.pmu`
- File: [`packages/pydae-bps/src/pydae/bps/measurements/pmu.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/measurements/pmu.py)
