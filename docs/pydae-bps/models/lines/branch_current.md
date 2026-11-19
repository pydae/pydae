# branch_current

*Lines — pydae-bps model.*

## Model description

Branch current from the branch admittance and the bus voltages.

One source of truth for the :math:`\pi`-section current, shared by the
monitoring block in :class:`~pydae.bps.bps_builder.BpsBuilder` and by the
dynamic-thermal-rating models, which need the current *inside* their heat
balance rather than merely as a reported quantity.

Why not :math:`|S|/V`
---------------------
The older form computed the branch current as the apparent power divided by
the terminal voltage. That needs ``p_line``/``q_line`` solved first, puts a
voltage that collapses during a fault in the **denominator**, and cannot
represent the line charging current at all -- it returns the same magnitude at
both ends of a :math:`\pi` section. Ohm's law on the branch admittance has the
voltage in the numerator and needs no power flow:

.. math::
    I_{jk} = y\,(V_j - V_k) + j\,\frac{b_s}{2}\,V_j

Why the primitive and not the Ybus
----------------------------------
The per-branch primitive (``g_``, ``b_``, ``bs_``) is used rather than the
Ybus off-diagonal ``Y[j,k]``. The latter is summed through the incidence
matrix, so two parallel circuits between the same pair of buses would report
their combined current as the current of *each* circuit.

Why per unit
------------
Everything here is per unit. Amperes are applied only at the point of use: a
current in amperes runs 3-5 orders above the per-unit voltages and powers
beside it, and as an algebraic variable it puts entries of ~1e5 into a ``Gy``
row whose own diagonal is 1. On a 14-branch PV plant that alone was
``cond(Gy) = 1.2e10`` against ``1.4e5`` without it.

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `branch_current` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

```{note}
This model does not yet define a `descriptions()` function. Add one to
`packages/pydae-bps/src/pydae/bps/lines/branch_current.py` and re-run `docs/pydae-bps/_scripts/generate_model_pages.py`
to populate this section automatically. See
`packages/pydae-bps/src/pydae/bps/syns/milano2ord.py` for a reference
implementation.
```


## Source

- Module: `pydae.bps.lines.branch_current`
- File: [`packages/pydae-bps/src/pydae/bps/lines/branch_current.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/lines/branch_current.py)
