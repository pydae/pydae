"""Dispatcher for the ``qvs`` (reactive power–voltage) family.

A Q(V) function is not a top-level HJSON section: it is nested under ``qv`` in
the entry of the device it acts on (a plant controller), like an AVR inside a
``syns`` entry. The parent calls :func:`add_qv` while it builds itself and adds
the returned :math:`\\Delta q_{qv}` to its own Q reference.

Every type here has the same contract: build ``q_qv_{name}`` and return it
(an algebraic variable, or, for the sampled ``*_d`` types, an input written by
the discrete controller).
"""
from pydae.bps.qvs.qv_droop import qv_droop
from pydae.bps.qvs.qv_droop_d import qv_droop_d

QV_TYPES = {
    'qv_droop': qv_droop,
    'qv_droop_d': qv_droop_d,
}


def add_qv(dae, data, name, backend, default_bus=None):
    """Build the Q(V) function described by *data* for parent *name*; return ``q_qv_{name}``."""
    qv_type = data.get('type', 'qv_droop')
    model = QV_TYPES.get(qv_type)
    if model is None:
        raise ValueError(f"Unknown qv type {qv_type!r} in '{name}' (known: {sorted(QV_TYPES)}).")
    return model(dae, data, name, backend, default_bus=default_bus)
