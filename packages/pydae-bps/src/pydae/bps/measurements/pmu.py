r"""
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
"""
import math

import numpy as np

_TWO_PI = 2.0 * math.pi
_REBASE = 1.0e3            # rad: shift the buffer by whole turns past this angle


def descriptions():
    """Single source of truth for the PMU settings and results.

    No states or equations: settings are fixed when the PMU is built (they are
    not model parameters) and results are attributes of the Python object.
    """
    d = []
    d += [{"type": "Parameter", "tex": r"\Delta t", "data": "dt", "model": "-", "default": 0.001, "description": "Sample time", "units": "s"}]
    d += [{"type": "Parameter", "tex": "T_w", "data": "Tw", "model": "-", "default": 0.1, "description": "Window of the angle/FREQ fit; round(Tw/dt) + 1 samples", "units": "s"}]
    d += [{"type": "Parameter", "tex": "-", "data": "order", "model": "-", "default": 2, "description": "Order of the angle/FREQ fit: 2 exact on a ramp, overshoots a step 50 %; 1 no overshoot, lags a ramp Tw/2", "units": "-"}]
    d += [{"type": "Parameter", "tex": "T_{w,rocof}", "data": "Tw_rocof", "model": "-", "default": "Tw", "description": "Window of the quadratic DFREQ fit", "units": "s"}]
    d += [{"type": "Parameter", "tex": "f_n", "data": "f_n", "model": "-", "default": 50.0, "description": "Nominal frequency (frame of the PMU angle)", "units": "Hz"}]
    d += [{"type": "Output", "tex": r"\hat\theta", "data": "-", "model": "theta", "default": 0.0, "description": "Smoothed angle at the window end, wrapped (attribute)", "units": "rad"}]
    d += [{"type": "Output", "tex": "f", "data": "-", "model": "freq", "default": 50.0, "description": "Frequency FREQ, absolute (attribute; omega = freq/f_n in pu)", "units": "Hz"}]
    d += [{"type": "Output", "tex": r"\dot f", "data": "-", "model": "dfreq", "default": 0.0, "description": "Rate of change of frequency DFREQ / ROCOF (attribute)", "units": "Hz/s"}]
    return d


def fit_weights(n, dt, order=2):
    """The (order+1) × n matrix W with ``W @ theta_window = [a, b(, 2c)]`` at the window end.

    ``theta_window`` is ordered oldest first, ``dt`` apart, the newest at τ = 0.
    """
    if order not in (1, 2):
        raise ValueError(f"fit_weights: order must be 1 or 2, got {order!r}.")
    if n < order + 1:
        raise ValueError(f"fit_weights: an order-{order} fit needs at least {order + 1} samples, got {n}.")
    T = (n - 1) * dt
    s = (np.arange(n, dtype=float) - (n - 1)) / (n - 1)      # τ/T in [-1, 0]
    V = np.vander(s, order + 1, increasing=True)              # [1, s(, s²)]
    W = np.linalg.solve(V.T @ V, V.T)                         # normal equations, well conditioned
    scale = np.array([[1.0], [1.0 / T], [2.0 / T**2]])[:order + 1]
    return W * scale                                          # back to seconds; c -> 2c


def quadratic_weights(n, dt):
    """The 3 × n matrix of the quadratic fit, ``[a, b, 2c]`` (see :func:`fit_weights`)."""
    if n < 3:
        raise ValueError(f"quadratic_weights: the window needs at least 3 samples, got {n}.")
    return fit_weights(n, dt, 2)


class QuadraticPmu:
    """Sliding-window least-squares estimator of angle, FREQ and DFREQ.

    Parameters
    ----------
    dt : float
        Sample time (s), e.g. 0.001 or 0.01.
    Tw : float
        Window of the angle/FREQ fit (s): ``round(Tw/dt) + 1`` samples.
    f_0 : float
        Frequency of the frame the angle is measured in (Hz); the nominal
        frequency for a PMU angle.
    wrapped : bool
        True if the input angles are wrapped to (−π, π] (unwrap them).
    order : {1, 2}
        Order of the angle/FREQ fit: 2 is exact under constant ROCOF but
        overshoots a frequency step by 50 %; 1 rises without overshoot but lags
        a ramp by ``Tw/2``.
    Tw_rocof : float, optional
        Window of the quadratic DFREQ fit (s); default ``Tw``.
    """

    def __init__(self, dt, Tw, f_0=50.0, wrapped=True, order=2, Tw_rocof=None):
        Tw_rocof = Tw if Tw_rocof is None else Tw_rocof
        if dt <= 0.0 or Tw <= 0.0 or Tw_rocof <= 0.0:
            raise ValueError("QuadraticPmu: dt, Tw and Tw_rocof must be positive.")
        self.dt = float(dt)
        self.order = int(order)
        self.N_f = int(round(Tw / dt)) + 1            # angle/FREQ window, samples
        self.N_r = int(round(Tw_rocof / dt)) + 1      # DFREQ window, samples
        self.N = max(self.N_f, self.N_r)              # buffer
        self.Tw = (self.N_f - 1) * self.dt            # the windows actually used
        self.Tw_rocof = (self.N_r - 1) * self.dt
        self.f_0 = float(f_0)
        self.wrapped = wrapped

        self.W = fit_weights(self.N_f, self.dt, self.order)            # rows a, b(, 2c)
        self._shared = self.order == 2 and self.N_r == self.N_f        # one fit gives all three
        self.w_rocof = None if self._shared else quadratic_weights(self.N_r, self.dt)[2]
        N = self.N
        self._buf = np.zeros(2 * N)
        # each window ends at the newest sample, k + N - 1 when head = k
        self._views = [self._buf[k + N - self.N_f:k + N] for k in range(N)]
        self._views_r = [self._buf[k + N - self.N_r:k + N] for k in range(N)]
        self._est = np.zeros(self.order + 1)          # a, b(, 2c)
        self._head = 0                                # index of the oldest sample
        self._count = 0
        self._last_raw = 0.0
        self._acc = 0.0                               # unwrapped angle of the newest sample

        self.theta = 0.0                              # smoothed angle, wrapped (rad)
        self.freq = self.f_0                          # Hz
        self.dfreq = 0.0                              # Hz/s

    @property
    def ready(self):
        """True once the window is full of real samples."""
        return self._count >= self.N

    def reset(self):
        """Forget every sample (e.g. after a discontinuity)."""
        self._count = 0
        self._head = 0

    def update(self, theta):
        """Add one sample (rad); return ``(theta, freq, dfreq)`` at the window end."""
        if self.wrapped and self._count > 0:          # unwrap against the previous sample
            d = theta - self._last_raw
            self._acc += d - _TWO_PI * round(d / _TWO_PI)
        else:
            self._acc = theta
        self._last_raw = theta

        if self._count == 0:                          # pad the window with the first sample
            self._buf.fill(self._acc)
        else:
            k = self._head
            self._buf[k] = self._acc
            self._buf[k + self.N] = self._acc
            self._head = k + 1 if k + 1 < self.N else 0
        self._count += 1

        if abs(self._acc) > _REBASE:                  # keep the numbers small, in place
            shift = _TWO_PI * round(self._acc / _TWO_PI)
            self._buf -= shift
            self._acc -= shift

        np.dot(self.W, self._views[self._head], out=self._est)
        a, b = self._est[0], self._est[1]
        if self._shared:
            c2 = self._est[2]
        else:
            c2 = float(np.dot(self.w_rocof, self._views_r[self._head]))
        self.theta = a - _TWO_PI * math.floor((a + math.pi) / _TWO_PI)
        self.freq = self.f_0 + b / _TWO_PI
        self.dfreq = c2 / _TWO_PI
        return self.theta, self.freq, self.dfreq


def estimate_series(theta, dt, Tw, f_0=50.0, wrapped=True, order=2, Tw_rocof=None):
    """Run :class:`QuadraticPmu` over a whole angle series (offline / recorded PMU data).

    Returns ``(theta, freq, dfreq)`` arrays of the same length as *theta*; the
    first ``N − 1`` values come from the padded, not yet full, window.
    """
    pmu = QuadraticPmu(dt, Tw, f_0=f_0, wrapped=wrapped, order=order, Tw_rocof=Tw_rocof)
    out = np.empty((len(theta), 3))
    for i, x in enumerate(theta):
        out[i] = pmu.update(float(x))
    return out[:, 0], out[:, 1], out[:, 2]


# =============================================================================
# pydae-bps adapter
# =============================================================================
class BusPmu:
    """A :class:`QuadraticPmu` on ``theta_<bus>`` of a pydae-bps model.

    Samples on its own ``dt`` clock; :meth:`update` may be called any number of
    times per solver step (by several controllers): only new sample instants
    are processed. Results: ``theta``, ``freq`` (Hz), ``dfreq`` (Hz/s),
    ``omega`` (pu), ``ready``.
    """

    def __init__(self, bus, dt=0.001, Tw=0.1, f_n=50.0, order=2, Tw_rocof=None):
        self.bus = bus
        self.f_n = float(f_n)
        self.est = QuadraticPmu(dt, Tw, f_0=self.f_n, wrapped=False, order=order, Tw_rocof=Tw_rocof)
        self.dt = self.est.dt
        self._t_last = None             # time of the last sample
        self._theta_last = 0.0          # bus angle at the last sample (COI frame)
        self._w_last = 1.0              # omega_coi at the last sample
        self._phi = 0.0                 # COI frame angle relative to nominal (rad)
        self._has_coi = None

    # -------------------------------------------------------------------------
    def _read(self, model):
        theta = model.get_value(f'theta_{self.bus}')
        if self._has_coi is None:
            try:
                model.get_value('omega_coi')
                self._has_coi = True
            except Exception:
                self._has_coi = False
        omega_coi = model.get_value('omega_coi') if self._has_coi else 1.0
        return theta, omega_coi

    def _sample(self, theta, omega_coi, h):
        """One estimator sample, h seconds after the previous one."""
        self._phi += _TWO_PI * self.f_n * h * (0.5 * (self._w_last + omega_coi) - 1.0)
        self._w_last = omega_coi
        self.est.update(theta + self._phi)

    def update(self, model, t):
        """Take every sample due up to time *t*; return ``(theta, freq, dfreq)``."""
        theta, omega_coi = self._read(model)
        if self._t_last is None:
            self._w_last = omega_coi
            self.est.update(theta)
            self._t_last, self._theta_last = t, theta
        else:
            gap = t - self._t_last
            n = int(math.floor(gap / self.dt + 1e-9))      # sample instants due in (t_last, t]
            if n > 0:
                theta_0, w_0 = self._theta_last, self._w_last
                for k in range(1, n + 1):           # linear interpolation if the solver step > dt
                    r = k * self.dt / gap
                    self._theta_last = theta_0 + r * (theta - theta_0)
                    self._sample(self._theta_last, w_0 + r * (omega_coi - w_0), self.dt)
                self._t_last += n * self.dt
        return self.theta, self.freq, self.dfreq

    def reset(self):
        """Forget the window (e.g. after a fault apply/clear continuation)."""
        self.est.reset()
        self._t_last = None

    # -------------------------------------------------------------------------
    @property
    def theta(self):
        return self.est.theta

    @property
    def freq(self):
        return self.est.freq

    @property
    def dfreq(self):
        return self.est.dfreq

    @property
    def omega(self):
        """Frequency in pu of f_n."""
        return self.est.freq / self.f_n

    @property
    def ready(self):
        return self.est.ready


def bus_pmu(model, bus, dt=0.001, Tw=0.1, f_n=50.0, order=2, Tw_rocof=None):
    """The shared :class:`BusPmu` of *bus* on *model* with these settings.

    Controllers asking for the same measurement get the same object, so the
    window is filled once per bus however many controllers read it. The
    instances are kept on the model (``model._bus_pmus``) and go with it.
    """
    pmus = model.__dict__.setdefault('_bus_pmus', {})
    Tw_rocof = Tw if Tw_rocof is None else Tw_rocof
    key = (bus, float(dt), float(Tw), float(f_n), int(order), float(Tw_rocof))
    if key not in pmus:
        pmus[key] = BusPmu(bus, dt=dt, Tw=Tw, f_n=f_n, order=order, Tw_rocof=Tw_rocof)
    return pmus[key]


# =============================================================================
# The PMU as a model input: build time + the discrete writer
# =============================================================================
_INPUT_DEFAULTS = {'dt': 0.001, 'Tw': 0.1, 'f_n': 50.0, 'order': 1}

# step response-time limits, in nominal cycles (P) or reporting periods (M)
PMU_CLASSES = {
    'P': {'Tw': ('f_n', 4.5), 'Tw_rocof': ('f_n', 6.0), 'order': 2},
    'M': {'Tw': ('Fs', 14.0), 'Tw_rocof': ('Fs', 14.0), 'order': 2},
}


def pmu_class_settings(pmu_class, f_n=50.0, Fs=None):
    """``{Tw, Tw_rocof, order}`` of an IEC/IEEE 60255-118-1 class (see the module docstring).

    *Fs* is the reporting rate in frames/s (M class), default *f_n*.
    """
    spec = PMU_CLASSES.get(str(pmu_class).upper())
    if spec is None:
        raise ValueError(f"pmu_class_settings: unknown class {pmu_class!r} (P, M).")
    base = {'f_n': float(f_n), 'Fs': float(Fs if Fs is not None else f_n)}
    return {'Tw': spec['Tw'][1] / base[spec['Tw'][0]],
            'Tw_rocof': spec['Tw_rocof'][1] / base[spec['Tw_rocof'][0]],
            'order': spec['order']}


def bus_pmu_input(dae, backend, bus, data=None):
    """Declare the PMU of *bus* as model inputs; return the symbol ``omega_pmu_{bus}``.

    Build-time counterpart of :func:`bus_pmu`, for functions whose law is in
    the DAE (or sampled) and only needs the measured frequency. Adds the inputs
    ``omega_pmu_{bus}`` (pu, starts at 1) and ``rocof_pmu_{bus}`` (Hz/s, starts
    at 0), also as outputs, and declares a ``measurements`` discrete entry so
    :class:`pydae.bps.discrete.DiscreteOrchestrator` writes them every solver
    step (:class:`PmuInput`), before any other family reads them.

    One PMU per bus: a second call returns the same symbol; giving it different
    settings (``dt``, ``Tw``, ``order``, ``Tw_rocof``, ``f_n``) raises. Defaults
    are 1 ms, 100 ms, ``order`` 1 (no overshoot on a frequency step);
    ``class: "P" | "M"`` (with ``Fs`` for M) applies :func:`pmu_class_settings`.

    The inputs only move while something steps the orchestrator (an offline
    ``disc.step(model, t); model.run(t)`` loop, or the real-time API); a plain
    ``model.run(t_end)`` holds the last value.
    """
    data = dict(data or {})
    data.pop('type', None)
    if 'class' in data:                                   # preset; explicit keys override it
        preset = pmu_class_settings(data.pop('class'), data.get('f_n', _INPUT_DEFAULTS['f_n']),
                                    data.pop('Fs', None))
        data = {**preset, **data}
    cfg = {key: float(data.get(key, default)) for key, default in _INPUT_DEFAULTS.items()}
    cfg['order'] = int(cfg['order'])
    cfg['Tw_rocof'] = float(data.get('Tw_rocof', cfg['Tw']))
    if str(backend.symbols(f'V_{bus}')) not in [str(y) for y in dae['y_ini']]:
        raise ValueError(f"bus_pmu_input: '{bus}' is not a bus.")

    entries = dae.setdefault('discrete', {}).setdefault('measurements', [])
    existing = [e for e in entries if e['type'] == 'pmu' and e['bus'] == bus]
    if existing:
        old = {k: existing[0][k] for k in cfg}
        if data and old != cfg:
            raise ValueError(f"bus_pmu_input: the PMU of '{bus}' already exists with {old}; "
                             f"one PMU per bus, cannot rebuild it with {cfg}.")
        return backend.symbols(f'omega_pmu_{bus}')

    for u_name, u_value in ((f'omega_pmu_{bus}', 1.0), (f'rocof_pmu_{bus}', 0.0)):
        dae['u_ini_dict'][u_name] = u_value
        dae['u_run_dict'][u_name] = u_value
        dae['h_dict'][u_name] = backend.symbols(u_name)
    entries.append({'type': 'pmu', 'name': bus, 'bus': bus, **cfg})
    return backend.symbols(f'omega_pmu_{bus}')


class PmuInput:
    """Writes the shared :class:`BusPmu` of a bus into ``omega/rocof_pmu_{bus}``."""
    level = 'low'      # every solver step: the PMU keeps its own dt clock

    def __init__(self, entry):
        self.name = entry['name']
        self.cfg = {k: entry[k] for k in ('dt', 'Tw', 'f_n', 'order', 'Tw_rocof')}
        self.bus = entry['bus']
        self.pmu = None
        self.report = {}

    def step(self, model, t=None):
        if t is None:
            t = getattr(model, 't', None)
        if self.pmu is None:
            self.pmu = bus_pmu(model, self.bus, **self.cfg)
        self.pmu.update(model, t)
        model.set_value(f'omega_pmu_{self.bus}', self.pmu.omega)
        model.set_value(f'rocof_pmu_{self.bus}', self.pmu.dfreq)
        self.report = {'freq': self.pmu.freq, 'rocof': self.pmu.dfreq, 'ready': float(self.pmu.ready)}
        return self.report

    def sync(self, model):
        """Called after FaultManager apply()/clear(): nothing to re-seed."""
