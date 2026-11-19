# -*- coding: utf-8 -*-
r"""
Discrete-domain orchestrator of the ``pfrs`` family.

Sits between the general :class:`pydae.bps.discrete.DiscreteOrchestrator` and the
individual sampled primary frequency responses, following :mod:`pydae.bps.ppcs.ppcs_discrete`.
The general orchestrator calls :func:`make_discrete` with the family's entries
from ``sys_dict['discrete']['pfrs']`` (written by each discrete builder, from
inside its parent's ``add_pfr``); this module maps every entry's ``type`` to
that model's discrete class, and :meth:`PfrsDiscrete.step` steps each one and
returns their reports, keyed by parent name, back up to the general level.

To add another discrete type: have its builder append an entry with its
``type`` to ``dae['discrete']['pfrs']`` and register its class in
:data:`DEVICE_CLASSES`.
"""
from pydae.bps.pfrs.pfr_droop_d import PfrDroopD

# model type -> discrete class of ONE function (one per parent)
DEVICE_CLASSES = {
    "pfr_droop_d": PfrDroopD,
}


class PfrsDiscrete:
    """Holds the sampled functions and steps them every solver step.

    Each one gates its own sample time (``Ts``), so the family runs on the
    ``"low"`` tier.
    """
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
    return PfrsDiscrete(devices) if devices else None
