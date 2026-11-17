# dc_jrm

*Loads — pydae-bps model.*

## Model description

Data-centre load model for transient stability analysis.

A. Jiménez-Ruiz and F. Milano, "Data Center Model for Transient Stability
Analysis of Power Systems".

The facility is a UPS between the grid bus and an internal bus that feeds

* the IT load (servers), split into CPU and GPU (AI accelerator) power, each
  smoothed by a first-order lag that represents the CPU/GPU scaling driver
  (eqs. 1-9);
* the cooling load, a third-order squirrel-cage induction motor
  (Milano, *Power System Modelling and Scripting*, eqs. 15.60-15.66);
* the miscellaneous load, a ZIP load evaluated at the internal voltage (eq. 10).

The grid sees (eqs. 11-15)

.. math::

    p_{grid} = k_{conn}\,\left((1+\beta)\,p_{DC} + k_{chg}\,P_{chg}\right), \qquad
    q_{grid} = k_{conn}\,q_{DC}

where ``k_conn`` is the connected fraction of the facility (0 = emergency mode,
1 = normal mode, in between = some UPS segments reconnected) and ``k_chg``
switches the UPS charging mode. Both are inputs driven by the discrete
:class:`DcJrmController`, which implements the disconnection / delayed and
staggered reconnection / disturbance-counting logic of section III-F, and the
GPU pulse train, CPU bursts and Ornstein-Uhlenbeck IT noise.

Simplifications with respect to the paper: the motor is third order (no stator
flux dynamics), and when only part of the facility is connected a single
aggregated motor sees a weighted mix of grid and UPS voltage.

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `dc_jrm` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

```{note}
This model does not yet define a `descriptions()` function. Add one to
`packages/pydae-bps/src/pydae/bps/loads/dc_jrm.py` and re-run `docs/pydae-bps/_scripts/generate_model_pages.py`
to populate this section automatically. See
`packages/pydae-bps/src/pydae/bps/syns/milano2ord.py` for a reference
implementation.
```


## Source

- Module: `pydae.bps.loads.dc_jrm`
- File: [`packages/pydae-bps/src/pydae/bps/loads/dc_jrm.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/loads/dc_jrm.py)
