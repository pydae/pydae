# cable_fem

*Lines — pydae-bps model.*

## Model description

Finite-element thermal characterisation of underground cables → pydae-bps DTR.

This module is the *identification* counterpart of
:mod:`pydae.bps.lines.line_dtr_cable`. That module integrates a two-node
IEC 60853 ladder at run time; this one works out **what its parameters should
be** for a real, geometrically-resolved cable circuit, by solving the 2D heat
equation over the cable cross-section and the surrounding soil and reducing the
result to a lumped RC ladder.

The four stages of the suite
----------------------------

1. **Geometry and materials** — :class:`Layer`, :class:`CableDesign`,
   :class:`Installation`, :class:`Backfill` and :class:`CableCase` describe a
   buried circuit as a concentric layer stack (conductor → screens →
   insulation → shield → bedding → jacket) laid flat or in trefoil in native
   soil or a backfilled trench. :data:`CABLE_LIBRARY` ships the CIGRE TB 575
   European-MV benchmark cable.

2. **FEM simulation** — :class:`ThermalFEM` meshes the cross-section (graded
   tensor grid + local adaptive refinement, no external mesher), assembles

   .. math:: -\nabla\!\cdot\!(k\,\nabla\theta) = q_v

   with a Robin (convective) ground surface and Dirichlet undisturbed-earth
   far field, and solves the steady field. The same assembly gives the
   transient descriptor system :math:`M\dot\theta + K\theta = b\,P` used by
   stage 3.

3. **Ladder model** — :func:`identify_ladder` reduces the driving-point /
   transfer thermal impedance :math:`Z(s) = c^{T}(K + sM)^{-1}b` by rational
   Krylov projection, diagonalises the reduced pencil to get the Foster form
   (positive residues ⇒ realisable), and converts it to a **Cauer ladder** by
   continued-fraction expansion. The result, :class:`LadderModel`, is an
   n-stage RC ladder whose step response matches the FEM over six decades and
   whose DC resistance is *exact*.

4. **pydae-bps parameters** — :func:`fit_two_node` collapses the ladder to the
   two-node form ``line_dtr_cable`` implements: ``T1`` analytically from the
   resolved layer stack, ``T4`` from the FEM conductor temperature (so it
   *embeds the mutual heating* of the neighbouring phases, which the library's
   isolated-cable formula cannot), and ``Q1``/``Q2`` by least squares against
   the FEM step response with the DC behaviour pinned.
   :meth:`TwoNodeFit.as_dtr` emits the ``dtr`` block to drop into a
   ``lines[]`` entry, and :func:`verify_with_pydae` builds the real pydae-bps
   model with it and checks the temperature against the FEM.

Why the single-phase equivalent is legitimate
---------------------------------------------
``pydae.bps`` is a balanced, positive-sequence simulator: one current magnitude
per line. Electrically that is exact under balance. *Thermally* the three
cables are coupled — mutual heating is ~30 % of the conductor rise — but under
balanced loading superposition collapses the 3×3 mutual matrix into one number,

.. math:: \Delta\theta_{\rm centre} = W\,(Z_{\rm self} + 2Z_{\rm mutual})
                                    = W\,Z_{\rm hot},

so a single ladder is still exact *provided* ``T4`` carries that sum. It is the
``T4`` that the analytic Kennelly formula gets wrong, not the model structure.
The self and mutual resistances are reported separately
(:attr:`LadderModel.z_self`, :attr:`LadderModel.z_mutual`) because the collapse
is invalid the moment the phases are unbalanced.

Requirements
------------
``scikit-fem >= 8`` and ``scipy`` for stages 2–4 — imported lazily, inside the
functions that need them, so importing this module (or the rest of
``pydae.bps``) never pays for them. ``matplotlib`` is needed only for the
optional plots, and a CasADi-capable ``pydae`` install only for
:func:`verify_with_pydae`. Stage 4 does import ``line_dtr_cable`` itself, to
compute the library's own geometry-derived network rather than re-implementing
its formulas here.

Quick start
-----------
.. code-block:: python

    from pydae.bps.lines.cable_fem import run_suite
    result = run_suite()                 # CIGRE TB 575 European MV, 200 A
    print(result['fit'].as_dtr())        # paste into a lines[] entry

or from a shell::

    python -m pydae.bps.lines.cable_fem --current 250 --verify
    python -m pydae.bps.lines.cable_fem --test

A different cable, layout or soil is a matter of building the case yourself:

.. code-block:: python

    from pydae.bps.lines.cable_fem import (CableCase, Installation,
                                           NA2XS2Y_120_AL, run_suite)

    case = CableCase(design=NA2XS2Y_120_AL,
                     installation=Installation(formation='trefoil', depth=1.2,
                                               k_soil=0.8, t_deep=18.0),
                     current=260.0)
    fit = run_suite(case)['fit']

For the whole workflow narrated end to end -- geometry, field, ladder, block,
ampacity, ``ini()`` and a daily load cycle through the real simulator -- see
:mod:`pydae.bps.lines.cable_fem_example`::

    python -m pydae.bps.lines.cable_fem_example --plot .

and for the same path expressed as assertions, ``tests/bps/test_cable_fem_dtr.py``.

Data provenance
---------------
Only the cable dimensions, resistances and burial layout of the default case
come from CIGRE TB 575 (Tables 6.9, 6.11, 6.12; Fig. 6.6). TB 575 is an
*electrical* benchmark: it specifies no thermal conductivity, no heat capacity,
no soil resistivity, no ambient temperature and no surface convection
coefficient. Every such value here is literature/typical data, carried on the
dataclasses so it is explicit at the call site rather than buried in the model.

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `cable_fem` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

```{note}
This model does not yet define a `descriptions()` function. Add one to
`packages/pydae-bps/src/pydae/bps/lines/cable_fem.py` and re-run `docs/pydae-bps/_scripts/generate_model_pages.py`
to populate this section automatically. See
`packages/pydae-bps/src/pydae/bps/syns/milano2ord.py` for a reference
implementation.
```


## Source

- Module: `pydae.bps.lines.cable_fem`
- File: [`packages/pydae-bps/src/pydae/bps/lines/cable_fem.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/lines/cable_fem.py)
