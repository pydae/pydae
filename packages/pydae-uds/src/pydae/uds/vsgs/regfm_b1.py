r"""
Grid-forming control of the four-leg VSC with LCL filter: the virtual synchronous machine
(VSM) core of the WECC REGFM_B1 model (W. Du et al., *Virtual Synchronous Machine
Grid-Forming Inverter Model Specification (REGFM_B1)*, NREL/TP-5D00-90260, UNIFI, 2024:
swing equation with damping D_1 and washout transient damping D_2, P-f droop m_p, Q-V droop
m_q into a PI voltage regulator k_pv, k_iv, 20 ms measurement filters), in the phasor form
of pydae-uds. It is the controller of the paper_vsc4w_losses converter (its C code,
`code/plecs/c/vsg_*.c`), which is this structure; the defaults are that converter's tuning.

Against the full REGFM_B1 (pydae-bps `weccs/regfm_b1`): no coupling impedance R_e + jX_L
(the host's LCL filter couples the poles to the grid), no current limiting, no droop filter
(T_p = 0), and the PLL optional (`pll`, default off, as in the paper's converter).  Not the
older pydae-bps `vsgs/regfm_b1` (a power PI), whatever the shared name.

Hosts inside an `acdc_3ph_4w_pq_lcl` VSC entry (see HJSON below): it replaces the host's
per-phase p, q equations by six equations fixing the pole voltages, a balanced set with the
neutral leg at the DC midpoint:

$$e_k = E\,\angle\!\left(\delta - k\,\tfrac{2\pi}{3}\right),\quad k = 0, 1, 2,
\qquad E = e\,U_n/\sqrt3$$

**Measurements** (steady-state means of the controller's Park quantities, from the POI
voltages $V_k - V_n$ and the grid-side currents; `loss_model.VSC4W.park_measures`):

$$p_s + j q_s = 3\,(v_1\bar i_1 + \overline{v_2\bar i_2})/S_n,\qquad
v_s = \frac{\sqrt3|v_1|}{U_n}\left(1 + \frac{x}{4} + \frac{x^2}{64} + \frac{x^3}{256}\right) + v_{s,bias},
\quad x = |v_2|^2/|v_1|^2$$

($v_s$: mean magnitude of the Park vector, a series in the negative-sequence ratio;
$v_{s,bias}$: the carrier-synchronous sampling offset of the real controller, default 0.)

**Dynamic states** ($\omega$, the washout $x_{d2}$, the angle $\delta$, the voltage integrator
$\xi_v$, and the measurement filters):

$$2H\dot\omega = p_m^{ref} + (1 - \omega)/M_p - p_f - D_1(\omega - 1) - D_2\,(\omega - 1 - \Omega_d x_{d2})$$
$$\dot x_{d2} = \omega - 1 - \Omega_d x_{d2},\qquad
  \dot\delta = \Omega_b(\omega - \omega_{coi}) - K_\delta\,\delta$$
$$v_{cmd} = v_s^{ref} + M_q(q_s^{ref} - q_f),\qquad
  e = K_{pv}(v_{cmd} - v_f) + \xi_v + e_o,\qquad \dot\xi_v = K_{iv}(v_{cmd} - v_f)$$
$$T_{pf}\dot p_f = p_s - p_f,\quad T_{qf}\dot q_f = q_s - q_f,\quad T_{vf}\dot v_f = v_s - v_f$$

$K_\delta$ (default $10^{-3}$) fixes the angle reference when the converter is alone
(islanded, $\omega_{coi} = \omega$); grid-connected it is negligible. The host's filter
reactances follow $\omega$.

**PLL** (`pll: true`, REGFM_B1 Fig. 4): a PI on the q component of the positive-sequence POI
voltage in the PLL frame, $V_q = |v_1|\sin(\theta_{v1} - \delta_{PLL})$ (pu),

$$\Delta\omega_{PLL} = \mathrm{lim}(k_{pPLL} V_q + x_{PLL}),\qquad \dot x_{PLL} = k_{iPLL} V_q f_{frz},\qquad
  \dot\delta_{PLL} = \Omega_b(1 + \Delta\omega_{PLL} f_{frz} - \omega_{coi})$$

($f_{frz} = 0$ below $V_{PLL,frz}$).  The swing state is then the VSM speed relative to the
PLL, $\Delta\omega_m$: D_1 and the D_2 washout act on it, and the converter frequency
$\omega = 1 + \Delta\omega_{PLL} + \Delta\omega_m$ is algebraic.  The angle keeps
$\dot\delta = \Omega_b(\omega - \omega_{coi})$, i.e. $\delta = \delta_{IT} + \delta_{PLL}$ with
$\dot\delta_{IT} = \Omega_b\Delta\omega_m$ (the PLL frequency counted once).  The droop reads
$\omega$ (`omega_flag` 0) or $\omega_{PLL}$ (1).  Islanded, $\Delta\omega_m \to 0$ in steady
state: the frequency deviation is carried by the PLL and only the droop $1/M_p$ sets it
(D_1 no longer adds to it, unlike without the PLL).  With the paper's tuning (M_p = 1,
D_1 = 40) it is D_1 that holds the islanded frequency, so switching the PLL on alone leaves
the 20 kVA islanded example without a steady state (the PLL saturates at its limit); give
the droop what D_1 did, $M_p \to 1/(1/M_p + D_1)$ = 1/41: the islanded steady state is then
the same as without the PLL (checked: frequency, power, voltage and losses).  Grid-connected
the PLL locks to the grid and nothing changes.

**HJSON snippet**

```hjson
vscs: [{type: "acdc_3ph_4w_pq_lcl", bus_ac: "POI", bus_dc: "DC", ...,
        vsg: {type: "regfm_b1", S_n: 20e3, U_n: 400, H: 5.0, D_1: 40, D_2: 140, Omega_d: 2.0,
              M_p: 1.0, M_q: 0.0, K_pv: 1.0, K_iv: 100.0, T_pf: 0.02, T_qf: 0.02, T_vf: 0.02,
              pll: false}}]          // pll: true adds K_pPLL 0.265, K_iPLL 2.65 (REGFM_B1 Table 1)
```
"""

import numpy as np

# Sequence-transform constants (alpha = e^{j*2π/3})
_A = (-0.5, np.sin(2*np.pi/3))
_A2 = (-0.5, -np.sin(2*np.pi/3))

DEFAULTS = dict(H=5.0, D_1=40.0, D_2=140.0, Omega_d=2.0, M_p=1.0, M_q=0.0, K_pv=1.0, K_iv=100.0,
                T_pf=0.02, T_qf=0.02, T_vf=0.02, e_o=1.0, K_delta=1e-3, v_s_bias=0.0, F_n=50.0,
                # PLL (pll: true), REGFM_B1 Table 1 example values
                pll=False, omega_flag=0, K_pPLL=0.265, K_iPLL=2.65, Domega_PLL_max=0.2, V_PLLfrz=0.05)
PLL_PARAMS = ('K_pPLL', 'K_iPLL', 'Domega_PLL_max', 'V_PLLfrz')


def descriptions():
    par = [("S_n", "VA", "Rated power, base of p_s, q_s"), ("U_n", "V", "Rated line voltage, base of v_s and e"),
           ("H", "s", "Inertia constant"), ("D_1", "pu", "Damping"), ("D_2", "pu", "Transient damping (washout)"),
           ("Omega_d", "1/s", "Washout corner of D_2"), ("M_p", "pu", "Frequency droop"),
           ("M_q", "pu", "Reactive-power droop on the voltage setpoint"), ("K_pv", "pu", "Voltage PI, proportional"),
           ("K_iv", "1/s", "Voltage PI, integral"), ("T_pf", "s", "Active-power filter"),
           ("T_qf", "s", "Reactive-power filter"), ("T_vf", "s", "Voltage filter"), ("e_o", "pu", "EMF offset"),
           ("K_delta", "1/s", "Angle restoring term (islanded reference)"),
           ("v_s_bias", "pu", "Voltage measurement offset (carrier-synchronous sampling)"), ("F_n", "Hz", "Rated frequency"),
           ("pll", "-", "Add the PLL (REGFM_B1 Fig. 4); build time"), ("omega_flag", "-", "Droop input: 0 = VSM frequency, 1 = PLL frequency; build time"),
           ("K_pPLL", "pu", "PLL, proportional (pll)"), ("K_iPLL", "pu/s", "PLL, integral (pll)"),
           ("Domega_PLL_max", "pu", "PLL output limit, ± (pll)"), ("V_PLLfrz", "pu", "PLL frozen below this voltage (pll)")]
    out = [{"type": "Parameter", "tex": p, "data": p, "model": f"{p}_{{name}}", "default": DEFAULTS.get(p, ""),
            "units": u, "description": d} for p, u, d in par]
    out += [
        {"type": "Input", "tex": "p_m^{ref}", "data": "", "model": "p_m_ref_{name}", "default": 0.0, "units": "pu", "description": "Active-power setpoint"},
        {"type": "Input", "tex": "q_s^{ref}", "data": "", "model": "q_s_ref_{name}", "default": 0.0, "units": "pu", "description": "Reactive-power setpoint (through M_q)"},
        {"type": "Input", "tex": "v_s^{ref}", "data": "", "model": "v_s_ref_{name}", "default": 1.0, "units": "pu", "description": "Voltage setpoint"},
        {"type": "Dynamic State", "tex": r"\omega",  "data": "", "model": "omega_{name}",  "default": "", "units": "pu",  "description": "VSG frequency (algebraic with pll: 1 + Domega_PLL + Domega_m)"},
        {"type": "Dynamic State", "tex": r"\Delta\omega_m", "data": "", "model": "Domega_m_{name}", "default": "", "units": "pu", "description": "VSM speed relative to the PLL (pll)"},
        {"type": "Dynamic State", "tex": r"\delta_{PLL}, x_{PLL}", "data": "", "model": "delta_PLL_{name}, x_PLL_{name}", "default": "", "units": "rad, pu", "description": "PLL angle (COI frame) and integrator (pll)"},
        {"type": "Dynamic State", "tex": "x_{d2}",   "data": "", "model": "x_d2_{name}",   "default": "", "units": "pu",  "description": "Washout state of the transient damping"},
        {"type": "Dynamic State", "tex": r"\delta",  "data": "", "model": "delta_{name}",  "default": "", "units": "rad", "description": "VSG angle in the COI frame"},
        {"type": "Dynamic State", "tex": r"\xi_v",   "data": "", "model": "xi_v_{name}",   "default": "", "units": "pu",  "description": "Voltage PI integrator"},
        {"type": "Dynamic State", "tex": "p_f, q_f, v_f", "data": "", "model": "p_f_{name}, q_f_{name}, v_f_{name}", "default": "", "units": "pu", "description": "Filtered measurements"},
        {"type": "Output", "tex": "p_s, q_s, v_s", "data": "", "model": "p_s_{name}, q_s_{name}, v_s_{name}", "default": "", "units": "pu", "description": "Measured POI power and voltage"},
        {"type": "Output", "tex": "e", "data": "", "model": "e_{name}", "default": "", "units": "pu", "description": "Internal EMF magnitude"},
    ]
    return out


def _cmul(a, b_r, b_i):
    """complex constant a = (re, im) times (b_r + j b_i), real form."""
    return a[0]*b_r - a[1]*b_i, a[0]*b_i + a[1]*b_r


def _sequences(x):
    """(positive, negative) sequence components of three phasors, real form."""
    (a_r, a_i), (b_r, b_i), (c_r, c_i) = x
    ab, a2c = _cmul(_A, b_r, b_i), _cmul(_A2, c_r, c_i)
    a2b, ac = _cmul(_A2, b_r, b_i), _cmul(_A, c_r, c_i)
    pos = ((a_r + ab[0] + a2c[0])/3, (a_i + ab[1] + a2c[1])/3)
    neg = ((a_r + a2b[0] + ac[0])/3, (a_i + a2b[1] + ac[1])/3)
    return pos, neg


def regfm_b1(grid, data, name, bus_name):
    bk = grid.backend
    data = DEFAULTS | data
    p = {k: bk.symbols(f'{k}_{name}') for k in
         ('S_n', 'U_n', 'H', 'D_1', 'D_2', 'Omega_d', 'M_p', 'M_q', 'K_pv', 'K_iv',
          'T_pf', 'T_qf', 'T_vf', 'e_o', 'K_delta', 'v_s_bias', 'F_n')}
    omega_coi = bk.symbols('omega_coi')

    # inputs
    p_m_ref = bk.symbols(f'p_m_ref_{name}')
    q_s_ref = bk.symbols(f'q_s_ref_{name}')
    v_s_ref = bk.symbols(f'v_s_ref_{name}')

    # states
    omega = bk.symbols(f'omega_{name}')
    x_d2 = bk.symbols(f'x_d2_{name}')
    delta = bk.symbols(f'delta_{name}')
    xi_v = bk.symbols(f'xi_v_{name}')
    p_f = bk.symbols(f'p_f_{name}')
    q_f = bk.symbols(f'q_f_{name}')
    v_f = bk.symbols(f'v_f_{name}')

    # POI voltages (to the POI neutral) and grid-side currents of the host
    vn = (bk.symbols(f'V_{bus_name}_3_r'), bk.symbols(f'V_{bus_name}_3_i'))
    v = [(bk.symbols(f'V_{bus_name}_{k}_r') - vn[0], bk.symbols(f'V_{bus_name}_{k}_i') - vn[1]) for k in range(3)]
    i = [(bk.symbols(f'i_vsc_{name}_{ph}_r'), bk.symbols(f'i_vsc_{name}_{ph}_i')) for ph in 'abc']
    (v1, v2), (i1, i2) = _sequences(v), _sequences(i)

    # measurements: positive- plus negative-sequence power; mean Park-vector magnitude
    p_s = 3*(v1[0]*i1[0] + v1[1]*i1[1] + v2[0]*i2[0] + v2[1]*i2[1])/p['S_n']
    # the Park vector of a negative-sequence pair is the conjugate of its phasor: the mean
    # Park q is Q_1 - Q_2 (p: P_1 + P_2)
    q_s = 3*(v1[1]*i1[0] - v1[0]*i1[1] - (v2[1]*i2[0] - v2[0]*i2[1]))/p['S_n']
    v1_2 = v1[0]**2 + v1[1]**2 + 1e-6
    x = (v2[0]**2 + v2[1]**2)/v1_2
    v_s = np.sqrt(3)*bk.sqrt(v1_2)/p['U_n']*(1 + x/4 + x**2/64 + x**3/256) + p['v_s_bias']

    Omega_b = 2*np.pi*p['F_n']
    pll = bool(data['pll'])
    if pll:
        # PLL on the positive-sequence POI voltage (REGFM_B1 Fig. 4), angle in the COI frame
        P = {k: bk.symbols(f'{k}_{name}') for k in PLL_PARAMS}
        delta_pll = bk.symbols(f'delta_PLL_{name}')
        x_pll = bk.symbols(f'x_PLL_{name}')
        Domega_m = bk.symbols(f'Domega_m_{name}')          # VSM speed relative to the PLL (the swing state)
        V1 = p['U_n']/np.sqrt(3)
        V_q = (v1[1]*bk.cos(delta_pll) - v1[0]*bk.sin(delta_pll))/V1   # |v1| sin(theta_v1 - delta_PLL), pu
        if data['V_PLLfrz'] > 0:                                       # frozen below V_PLLfrz
            f_frz = bk.hard_limits((bk.sqrt(v1_2)/V1 - P['V_PLLfrz'])/(0.1*P['V_PLLfrz'] + 1e-6), 0.0, 1.0)
        else:
            f_frz = 1.0
        Domega_pll = bk.hard_limits(P['K_pPLL']*V_q + x_pll, -P['Domega_PLL_max'], P['Domega_PLL_max'])
        d_x_pll = P['K_iPLL']*V_q*f_frz
        d_delta_pll = Omega_b*(1 + Domega_pll*f_frz - omega_coi)
        Domega = Domega_m
        omega_in = 1 + Domega_pll if data['omega_flag'] else omega
        # the converter frequency, algebraic: omega = omega_PLL + Domega_m
        grid.dae['g'] += [1 + Domega_pll + Domega_m - omega]
        grid.dae['y_ini'] += [omega]
        grid.dae['y_run'] += [omega]
    else:
        Domega = omega - 1
        omega_in = omega

    # swing with damping, washout transient damping and frequency droop
    d_omega = (p_m_ref + (1 - omega_in)/p['M_p'] - p_f - p['D_1']*Domega
               - p['D_2']*(Domega - p['Omega_d']*x_d2))/(2*p['H'])
    d_x_d2 = Domega - p['Omega_d']*x_d2
    d_delta = Omega_b*(omega - omega_coi) - p['K_delta']*delta      # = delta_IT + delta_PLL with the PLL

    # voltage loop
    v_cmd = v_s_ref + p['M_q']*(q_s_ref - q_f)
    e = p['K_pv']*(v_cmd - v_f) + xi_v + p['e_o']
    d_xi_v = p['K_iv']*(v_cmd - v_f)

    # measurement filters
    d_p_f = (p_s - p_f)/p['T_pf']
    d_q_f = (q_s - q_f)/p['T_qf']
    d_v_f = (v_s - v_f)/p['T_vf']

    grid.dae['f'] += [d_omega, d_x_d2, d_delta, d_xi_v, d_p_f, d_q_f, d_v_f]
    grid.dae['x'] += [Domega_m if pll else omega, x_d2, delta, xi_v, p_f, q_f, v_f]
    grid.dae['xy_0_dict'].update({str(omega): 1.0, str(v_f): 1.0, str(xi_v): 0.0})
    if pll:
        grid.dae['f'] += [d_delta_pll, d_x_pll]
        grid.dae['x'] += [delta_pll, x_pll]
        grid.dae['xy_0_dict'].update({str(Domega_m): 0.0, str(delta_pll): 0.0, str(x_pll): 0.0})

    # the host's pole voltages: a balanced set, E at delta
    E = e*p['U_n']/np.sqrt(3)
    for k, ph in enumerate('abc'):
        ang = delta - 2*np.pi/3*k
        e_r, e_i = bk.symbols(f'e_vsc_{name}_{ph}_r'), bk.symbols(f'e_vsc_{name}_{ph}_i')
        grid.dae['g'] += [e_r - E*bk.cos(ang), e_i - E*bk.sin(ang)]

    u = {str(p_m_ref): 0.0, str(q_s_ref): 0.0, str(v_s_ref): 1.0}
    grid.dae['u_ini_dict'].update(u)
    grid.dae['u_run_dict'].update(u)
    grid.dae['params_dict'].update({f'{k}_{name}': data[k] for k in
                                    ('S_n', 'U_n', 'H', 'D_1', 'D_2', 'Omega_d', 'M_p', 'M_q', 'K_pv', 'K_iv',
                                     'T_pf', 'T_qf', 'T_vf', 'e_o', 'K_delta', 'v_s_bias', 'F_n')})
    if pll:
        grid.dae['params_dict'].update({f'{k}_{name}': data[k] for k in PLL_PARAMS})
        grid.dae['h_dict'].update({f'omega_PLL_{name}': 1 + Domega_pll, f'V_q_PLL_{name}': V_q})
    grid.dae['h_dict'].update({f'p_s_{name}': p_s, f'q_s_{name}': q_s, f'v_s_{name}': v_s, f'e_{name}': e})

    grid.omega_coi_numerator += data['S_n']*omega
    grid.omega_coi_denominator += data['S_n']
