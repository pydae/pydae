# -*- coding: utf-8 -*-
r"""
Discrete-domain orchestrator of the ``measurements`` family.

Sits between the general :class:`pydae.bps.discrete.DiscreteOrchestrator` and the
discrete measurements (today the PMU written into model inputs,
:func:`pydae.bps.measurements.pmu.bus_pmu_input`), following
:mod:`pydae.bps.pfrs.pfrs_discrete`. The family is stepped **first**
(:data:`pydae.bps.discrete.FAMILY_MODULES`), so every function or controller
reading a measurement in the same step sees the fresh value.

To add another discrete measurement: have its builder append an entry with its
``type`` to ``dae['discrete']['measurements']`` and register its class in
:data:`DEVICE_CLASSES`.
"""
from pydae.bps.measurements.pmu import PmuInput

# measurement type -> discrete class of ONE measurement (one per bus)
DEVICE_CLASSES = {
    "pmu": PmuInput,
}


class MeasurementsDiscrete:
    """Holds the discrete measurements and steps them every solver step."""
    level = "low"

    def __init__(self, devices):
        self.devices = list(devices)

    def sync(self, model):
        for dev in self.devices:
            dev.sync(model)

    def step(self, model, t=None):
        return {dev.name: dev.step(model, t) for dev in self.devices}


def make_discrete(model, entries, **_defaults):
    """Build the family orchestrator, or ``None`` if no entry has a discrete class."""
    devices = [DEVICE_CLASSES[e["type"]](e) for e in entries
               if e.get("type") in DEVICE_CLASSES]
    return MeasurementsDiscrete(devices) if devices else None
