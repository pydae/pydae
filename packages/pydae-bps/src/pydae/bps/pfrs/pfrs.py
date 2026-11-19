"""Dispatcher for the ``pfrs`` (primary frequency response) family.

A PFR is not a top-level HJSON section: it is nested under ``pfr`` in the
entry of the device it acts on (a plant controller or a converter), like an
AVR inside a ``syns`` entry. The parent calls :func:`add_pfr` while it builds
itself and adds the returned :math:`\\Delta p_{pfr}` to its own P reference.

Every type here has the same contract: build ``p_pfr_{name}`` and return it
(an algebraic variable, or, for the sampled ``*_d`` types, an input written by
the discrete controller).
"""
from pydae.bps.pfrs.pfr_droop import pfr_droop
from pydae.bps.pfrs.pfr_droop_d import pfr_droop_d

PFR_TYPES = {
    'pfr_droop': pfr_droop,
    'pfr_droop_d': pfr_droop_d,
}


def add_pfr(dae, data, name, backend, default_bus=None):
    """Build the PFR described by *data* for parent *name*; return ``p_pfr_{name}``."""
    pfr_type = data.get('type', 'pfr_droop')
    model = PFR_TYPES.get(pfr_type)
    if model is None:
        raise ValueError(f"Unknown pfr type {pfr_type!r} in '{name}' (known: {sorted(PFR_TYPES)}).")
    return model(dae, data, name, backend, default_bus=default_bus)
