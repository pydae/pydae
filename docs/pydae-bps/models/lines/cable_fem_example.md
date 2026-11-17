# cable_fem_example

*Lines — pydae-bps model.*

## Model description

Worked example: FEM thermal characterisation of a buried cable circuit, all the
way through to a dynamic-rating simulation in pydae-bps.

This is the narrated version of ``tests/bps/test_cable_fem_dtr.py``. The test
asserts; this script *shows*, and ends on the numbers an engineer actually asks
for — what the circuit can carry, and how hot it gets on a daily load cycle.

The steps::

    1. the circuit     geometry, materials and burial layout
    2. the FEM          2D steady thermal field, checked against closed forms
    3. the ladder       Cauer RC network reduced from the field
    4. the dtr blocks   BOTH forms line_dtr_cable accepts: two-node and n-stage
    5. ampacity         the steady rating, FEM vs the library's own defaults
    6. ini()            build both pydae-bps models, trim each to 200 A
    7. run()            24 h of daily cycling through both, conductor and cover
    8. plots            optional figures

Both thermal models of the same cable are simulated, because the cost of the
two-node truncation is invisible in a steady-state study and large in a cyclic
one. They agree on the steady state by construction — they carry the same DC
thermal resistance — but on a daily cycle the two-node form flattens the swing
by about 2x, and therefore the peak, which is the unsafe direction for a rating
study. The n-stage ladder is what :mod:`cable_fem` extracts from the FEM and
what ``line_dtr_cable`` now accepts directly.

Run it::

    python -m pydae.bps.lines.cable_fem_example
    python -m pydae.bps.lines.cable_fem_example --plot .
    python -m pydae.bps.lines.cable_fem_example --stages 5    # coarser ladder
    python -m pydae.bps.lines.cable_fem_example --dt 3600     # coarser steps
    python -m pydae.bps.lines.cable_fem_example --production  # fine mesh

Needs ``scikit-fem``, ``scipy`` and CasADi::

    pip install "pydae-bps[fem]" casadi

Roughly ten seconds, nearly all of it the finite-element solve: the 24 h
simulations themselves take about 0.04 s each. ``--production`` switches to the
mesh the module ships as its default (1.15e6 elements) and takes a couple of
minutes; the exported parameters move by well under a kelvin.

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `cable_fem_example` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

```{note}
This model does not yet define a `descriptions()` function. Add one to
`packages/pydae-bps/src/pydae/bps/lines/cable_fem_example.py` and re-run `docs/pydae-bps/_scripts/generate_model_pages.py`
to populate this section automatically. See
`packages/pydae-bps/src/pydae/bps/syns/milano2ord.py` for a reference
implementation.
```


## Source

- Module: `pydae.bps.lines.cable_fem_example`
- File: [`packages/pydae-bps/src/pydae/bps/lines/cable_fem_example.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/lines/cable_fem_example.py)
