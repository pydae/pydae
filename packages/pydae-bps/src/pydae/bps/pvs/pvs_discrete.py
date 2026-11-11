# -*- coding: utf-8 -*-
r"""
Discrete-domain orchestrator of the ``pvs`` family.

Sits between the general :class:`pydae.bps.discrete.DiscreteOrchestrator` and the
individual PV devices. The general orchestrator calls :func:`make_discrete`
with the family's entries from ``sys_dict['discrete']['pvs']`` (written by each
device builder); this module maps every entry's ``type`` to that model's
discrete class, and :meth:`PvsDiscrete.step` calls each device in turn and
returns their reports, keyed by device name, back up to the general level.

To give another PV model a discrete part: have its builder append an entry to
``grid.dae['discrete']['pvs']`` and register its class in :data:`DEVICE_CLASSES`.
"""
from pydae.bps.pvs.pv_pq_ss import PvPqSsDiscrete

# model type -> discrete class of ONE device
DEVICE_CLASSES = {
    "pv_pq_ss": PvPqSsDiscrete,
}


class PvsDiscrete:
    """Holds the pvs devices that have a discrete part and steps them."""
    level = "low"

    def __init__(self, devices):
        self.devices = list(devices)

    def sync(self, model):
        for dev in self.devices:
            dev.sync(model)

    def step(self, model, t=None):
        return {dev.name: dev.step(model, t) for dev in self.devices}

    def fault_response(self, gain=0.5):
        """One FaultManager callback relaxing every device with its own law."""
        from pydae.bps.utils.faults import combine_responses
        return combine_responses(dev.fault_response(gain=gain)
                                 for dev in self.devices)


def make_discrete(model, entries, **defaults):
    """Build the family orchestrator, or ``None`` if no entry has a discrete part.

    ``defaults`` are the orchestrator-wide options (e.g. ``law``) a device falls
    back to when its own ``frt`` block does not set them.
    """
    devices = []
    for e in entries:
        cls = DEVICE_CLASSES.get(e["type"])
        if cls is not None:
            devices.append(cls(e["name"], e["bus"], e.get("frt"), **defaults))
    return PvsDiscrete(devices) if devices else None
