# -*- coding: utf-8 -*-
r"""
Discrete-domain orchestrator of the ``ppcs`` family.

Sits between the general :class:`pydae.bps.discrete.DiscreteOrchestrator` and the
individual plant controllers, following :mod:`pydae.bps.pvs.pvs_discrete`. The
general orchestrator calls :func:`make_discrete` with the family's entries from
``sys_dict['discrete']['ppcs']`` (written by each discrete PPC builder); this
module maps every entry's ``type`` to that model's discrete class, and
:meth:`PpcsDiscrete.step` steps each controller and returns their reports, keyed
by controller name, back up to the general level.

To add another discrete PPC: have its builder append an entry with its ``type``
to ``dae['discrete']['ppcs']`` and register its class in :data:`DEVICE_CLASSES`.
"""
from pydae.bps.ppcs.ppc_pi_d import PpcPiD
from pydae.bps.ppcs.sppc_d import SppcD

# model type -> discrete class of ONE plant controller
DEVICE_CLASSES = {
    "sppc_d": SppcD,
    "ppc_pi_d": PpcPiD,
}


class PpcsDiscrete:
    """Holds the discrete plant controllers and steps them every solver step.

    Each controller gates its own sample time (``Ts``), so the family runs on
    the ``"low"`` tier.
    """
    level = "low"

    def __init__(self, devices):
        self.devices = list(devices)

    def sync(self, model):
        for dev in self.devices:
            dev.sync(model)

    def step(self, model, t=None):
        return {dev.name: dev.step(model, t) for dev in self.devices}

    def settle(self, model, **kwargs):
        """Bring ``model.ini()`` to every closed-loop PPC's equilibrium (see ``PpcPiD.settle``)."""
        return {dev.name: dev.settle(model, **kwargs) for dev in self.devices if hasattr(dev, 'settle')}


def make_discrete(model, entries, **_defaults):
    """Build the family orchestrator, or ``None`` if no entry has a discrete class."""
    devices = [DEVICE_CLASSES[e["type"]](e) for e in entries
               if e.get("type") in DEVICE_CLASSES]
    return PpcsDiscrete(devices) if devices else None
