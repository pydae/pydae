"""Dispatcher for the ``sis`` (synthetic inertia) family.

A synthetic inertia function is not a top-level HJSON section: it is nested
under ``si`` in the entry of the device it acts on (a converter), like a
``pfr``. The parent calls :func:`add_si` while it builds itself and adds the
returned :math:`\\Delta p_h` to its own P reference.

Every type here has the same contract: build ``p_si_{name}`` and return it.
"""
from pydae.bps.sis.si_rocof import si_rocof

SI_TYPES = {
    'si_rocof': si_rocof,
}


def add_si(dae, data, name, backend, default_bus=None):
    """Build the synthetic inertia described by *data* for parent *name*; return ``p_si_{name}``."""
    si_type = data.get('type', 'si_rocof')
    model = SI_TYPES.get(si_type)
    if model is None:
        raise ValueError(f"Unknown si type {si_type!r} in '{name}' (known: {sorted(SI_TYPES)}).")
    return model(dae, data, name, backend, default_bus=default_bus)
