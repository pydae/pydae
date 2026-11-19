# dfim_pq_ss

*Wind energy conversion systems — pydae-bps model.*

## Model description

DFIG (doubly-fed induction generator) wind turbine — simplified p/q model.

Shares the **exact same mechanical part** as :func:`pmsm_pq_ss` (aerodynamics,
2-mass drivetrain, pitch control, MPPT) but models the particular **doubly-fed
induction machine and the converters feeding the rotor** instead of a full
converter.

In a DFIG the **stator is connected directly to the grid** and only the **slip
power flows through the rotor back-to-back converter** (rotor-side converter
RSC + grid-side converter GSC), so the converter is rated to the slip fraction
(~±30 %) and the machine must be magnetized (magnetizing reactance ``X_m``).

**Power split.** The command ``p_s_ppc`` sets the **total** grid active power
``p_g`` (subject to the available wind power); with slip ``s = 1 − ω_r``
(ω_s = 1 pu) the total splits into the stator power ``p_s`` and the converter
power ``P_rotor``:

$$p_g = \min(p_{s,ppc},\,\text{available}) = p_{w,mppt}, \qquad s = 1 - \omega_r$$
$$p_s = \frac{p_g}{\omega_r}\ \text{(stator)}, \qquad
  P_{rotor} = p_g - p_s = -s\,p_s\ \text{(converter, GSC)}$$

Sub-synchronous (``ω_r < 1``): the converter **absorbs** slip power
(``P_rotor < 0``); super-synchronous (``ω_r > 1``): it **delivers**
(``P_rotor > 0``). The stator (via the RSC) controls the **total** reactive to
``q_s_ppc``; the GSC runs at unity power factor.

**Rotor (RSC) current.** In stator-flux-oriented coordinates the rotor current
provides the machine torque and magnetization:

$$i_{ra} = \frac{X_s}{X_m}\frac{p_s}{V_s}, \qquad
  i_{rr} = \frac{V_s}{X_m} + \frac{X_s}{X_m}\frac{q_s}{V_s}, \qquad
  |i_r| = \sqrt{i_{ra}^2 + i_{rr}^2 + \epsilon}$$

``|i_r|`` is soft-limited to the converter rating ``I_max_r`` (only the slip
power flows through it); ``lvrt_ext`` blends to a reactive-priority current
injection. When unsaturated the terminals reduce to ``p_g = p_s_ppc``,
``q_g = q_s_ppc`` — the total equals the command, split into stator + rotor by
slip.

**Grid injection (total):** ``p_W = p_g·S_n``, ``q_var = q_g·S_n``.

## Usage

```python
from pydae.bps import BpsBuilder

grid = BpsBuilder("my_network.json")
grid.construct("my_system")
```

The `dfim_pq_ss` model is instantiated by including an entry in the relevant
section of the network JSON (see [Overview](../../overview.md)).

## Parameters, inputs, states, outputs

### Parameters

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $S_n$ | `S_n` | 3000000.0 | VA | Nominal power |
| $F_n$ | `F_n` | 50.0 | Hz | Nominal frequency |
| $H_t$ | `H_t` | 4.0 | s | Turbine inertia constant |
| $H_r$ | `H_r` | 0.8 | s | Rotor (generator) inertia constant |
| $w_{tr}$ | `w_tr` | 2.0 | Hz | Drivetrain torsional frequency |
| $d_{tr}$ | `d_tr` | 0.1 | Hz | Drivetrain torsional damping |
| $K_{mppt3}$ | `K_mppt3` | 0.4 | pu | MPPT cubic gain (p = K_mppt3·ω_t³) |
| $T_{mppt}$ | `T_mppt` | 5.0 | s | MPPT low-pass time constant |
| $X_m$ | `X_m` | 3.0 | pu | Magnetizing reactance |
| $X_s$ | `X_s` | 3.05 | pu | Stator reactance (X_ls + X_m) |
| $I_{max,r}$ | `I_max_r` | 1.2 | pu | Rotor converter current limit |
| $\epsilon$ | `Epsilon` | 1e-08 | - | Regularization for soft saturation |

### Inputs

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\nu_{w,0}$ | `nu_w_0` | 10.0 | m/s | Base wind speed |
| $p_{s,ppc}$ | `p_s_ppc` | 1.2 | pu | Total active-power command from PPC; p_g = min(p_s_ppc, available wind power) |
| $q_{s,ppc}$ | `q_s_ppc` | 0.0 | pu | Total reactive power reference from PPC (RSC control) |
| $\beta_{ext}$ | `beta_ext` | 0.0 | deg | External pitch-angle adder |
| $\text{lvrt}_{ext}$ | `lvrt_ext` | 0.0 | - | External LVRT trigger (0=PQ, 1=arbitrary) |
| $i_{ra,ref}$ | `i_sa_ref` | 0.0 | pu | Active rotor-current reference (arbitrary mode) |
| $i_{rr,ref}$ | `i_sr_ref` | 0.0 | pu | Reactive rotor-current reference (arbitrary mode) |

### Dynamic States

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $\nu_{w,ramp}$ | `nu_w_ramp` |  | m/s | Wind-speed ramp state |
| $\theta_{tr}$ | `theta_tr` |  | rad | Drivetrain torsion angle |
| $\omega_t$ | `omega_t` |  | pu | Turbine speed |
| $\omega_r$ | `omega_r` |  | pu | Rotor (generator) speed |
| $\xi_\beta$ | `xi_beta` |  | - | Pitch PI integrator |
| $\beta$ | `beta` |  | deg | Pitch angle |
| $p_{w,mppt}$ | `p_w_mppt_lpf` |  | pu | Filtered MPPT power reference (= total p_g) |

### Algebraic States

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $p_s$ | `p_s` |  | pu | Stator active power |
| $q_s$ | `q_s` |  | pu | Stator reactive power (= total q_g, GSC unity PF) |

### Outputs

| Symbol | Variable | Default | Units | Description |
|---|---|---|---|---|
| $s$ | `slip` |  | pu | Slip (1 − ω_r) |
| $P_{rotor}$ | `p_r` |  | pu | Rotor/converter (GSC) active power |
| $p_g$ | `p_g` |  | pu | Total grid active power (stator + rotor) |
| $q_g$ | `q_g` |  | pu | Total grid reactive power |
| $i_r$ | `i_r` |  | pu | Rotor converter current magnitude |
| $\nu_w$ | `nu_w` |  | m/s | Wind speed |
| $p_w$ | `p_w` |  | pu | Aerodynamic power |


## Source

- Module: `pydae.bps.wecs.dfim_pq_ss`
- File: [`packages/pydae-bps/src/pydae/bps/wecs/dfim_pq_ss.py`](https://github.com/pydae/pydae/tree/main/packages/pydae-bps/src/pydae/bps/wecs/dfim_pq_ss.py)
