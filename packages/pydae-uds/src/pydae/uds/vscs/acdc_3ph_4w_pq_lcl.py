r"""
Bidirectional AC-DC converter, 3 phase + neutral (four legs), two DC poles, coupled to its AC
bus through an **LCL filter**, controlled in **per-phase active and reactive power at the
bus** (the point of interconnection, POI), with the semiconductor losses and junction
temperatures of `acdc_3ph_4w_pq_loss` (four-leg VSC paper, paper_vsc4w_losses).

**Filter** (fundamental-frequency phasors at $\omega = 2\pi F_n$; its own dynamics, L/R of
milliseconds and a resonance in the kHz, are far below the model's time step, so it is
algebraic). Topology of the paper's converter:

- phase $k \in \{a, b, c\}$: pole $E_k$ —$Z_t$— filter node $X_k$ —$Z_s$— POI node $V_k$;
  capacitor branch $X_k$ —$(R_d + 1/(j\omega C_f))$— POI neutral $V_n$ (star point);
- neutral: pole $E_n$ —$Z_{tn}$— $X_n$ —$Z_{sn}$— $V_n$ (no capacitor);
- pole voltages relative to the floating DC midpoint $M$: $E_k = e_k + v_M$; the neutral
  leg's modulation reference is 0, so $E_n = v_M$; the four pole currents sum to zero (the
  DC side carries no fundamental current).

with $Z_t = R_t + j\omega L_t$, $Z_s = R_s + j\omega L_s$. Control: per phase
$\Re, \Im\left((V_k - V_n)\,\overline{i_{s,k}}\right) = p_k, q_k$ (grid-side current $i_{s,k}$).

**Losses** from the converter side: the surrogate of `acdc_3ph_4w_pq_loss` per leg with the
converter-side current $i_{t,k}$ and its pole power $\Re(e_k \overline{i_{t,k}})$
(`add_losses_thermal`, which also adds the Cauer or Foster thermal networks and the heat
sink). The surrogate was fitted with a given filter (its JSON records $L_t, R_t, C, R_d$);
a different filter here changes the ripple and is warned about.

**Grid-forming**: with a nested `vsg` (e.g. `vsgs/regfm_b1`), the six p, q equations and
their inputs are left out and the controller supplies six equations fixing $e_a, e_b, e_c$;
the filter reactances then follow the controller's frequency $\omega$ (`omega_{bus_ac}`).

**DC balance**: $p_{dc} = \sum_k \Re(e_k \overline{i_{t,k}}) + p_{loss}$ (the filter's resistive
losses are on the AC side, between the poles and the POI).

**HJSON snippet** (paths relative to the working directory; SI units)

```hjson
vscs: [
    {bus_ac: "AC", bus_dc: "DC", type: "acdc_3ph_4w_pq_lcl",
     L_t: 2.5e-3, R_t: 0.1, L_s: 2.5e-3, R_s: 0.1, C_f: 1e-6, R_d: 27,
     xml_igbt: "FS75R12KT4_switch.xml", xml_diode: "FS75R12KT4_diode.xml",
     loss_coefs: "acdc_3ph_4w_pq_loss_coefs.json",
     Rth_hs: 0.01, tau_hs: 180, RthCH_igbt: 0.195, RthCH_diode: 0.311, T_amb: 40}
]
```
"""

import json
import warnings

import numpy as np
from pydae.uds.vscs.acdc_3ph_4w_pq_loss import add_losses_thermal
from pydae.uds.vscs.acdc_3ph_4w_pq_loss import descriptions as _loss_descriptions

PHASES = ('a', 'b', 'c', 'n')


def descriptions():
    own = [
        {"type": "Parameter", "tex": "L_t",   "data": "L_t",  "model": "L_t_vsc_{bus_ac}",  "default": "",  "units": "H",        "description": "Converter-side filter inductance, per phase"},
        {"type": "Parameter", "tex": "R_t",   "data": "R_t",  "model": "R_t_vsc_{bus_ac}",  "default": "",  "units": r"\Omega",  "description": "Converter-side filter resistance, per phase"},
        {"type": "Parameter", "tex": "L_s",   "data": "L_s",  "model": "L_s_vsc_{bus_ac}",  "default": "",  "units": "H",        "description": "Grid-side filter inductance, per phase"},
        {"type": "Parameter", "tex": "R_s",   "data": "R_s",  "model": "R_s_vsc_{bus_ac}",  "default": "",  "units": r"\Omega",  "description": "Grid-side filter resistance, per phase"},
        {"type": "Parameter", "tex": "C_f",   "data": "C_f",  "model": "C_f_vsc_{bus_ac}",  "default": "",  "units": "F",        "description": "Filter capacitance, per phase (0: no capacitor)"},
        {"type": "Parameter", "tex": "R_d",   "data": "R_d",  "model": "R_d_vsc_{bus_ac}",  "default": "",  "units": r"\Omega",  "description": "Damping resistance in series with C_f"},
        {"type": "Parameter", "tex": "L_{tn}, R_{tn}, L_{sn}, R_{sn}", "data": "L_tn, R_tn, L_sn, R_sn", "model": "L_tn_vsc_{bus_ac}, ...", "default": "phase values", "units": "H, Ω", "description": "Neutral-branch filter"},
        {"type": "Parameter", "tex": "F_n",   "data": "F_n",  "model": "F_n_vsc_{bus_ac}",  "default": 50.0, "units": "Hz",      "description": "Frequency of the filter phasors"},
        {"type": "Algebraic State", "tex": "e_k",     "data": "", "model": "e_vsc_{bus_ac}_{ph}_{r,i}",   "default": "", "units": "V", "description": "Pole voltage relative to the DC midpoint (a/b/c; n is 0)"},
        {"type": "Algebraic State", "tex": "v_M",     "data": "", "model": "v_m_vsc_{bus_ac}_{r,i}",      "default": "", "units": "V", "description": "DC midpoint voltage (AC fundamental, to ground)"},
        {"type": "Algebraic State", "tex": "X_k",     "data": "", "model": "v_x_vsc_{bus_ac}_{ph}_{r,i}", "default": "", "units": "V", "description": "Filter node voltage (a/b/c/n)"},
        {"type": "Algebraic State", "tex": "i_{t,k}", "data": "", "model": "i_t_vsc_{bus_ac}_{ph}_{r,i}", "default": "", "units": "A", "description": "Converter-side current (a/b/c/n)"},
        {"type": "Algebraic State", "tex": "i_{s,k}", "data": "", "model": "i_vsc_{bus_ac}_{ph}_{r,i}",   "default": "", "units": "A", "description": "Grid-side current into the POI (a/b/c/n)"},
        {"type": "Output", "tex": "m_k",          "data": "", "model": "m_vsc_{ph}_{bus_ac}",        "default": "", "units": "",  "description": "Modulation index sqrt(2)|e_k|/(v_dc/2); > 1 is overmodulation (not limited)"},
        {"type": "Output", "tex": "p_{t}, q_{t}", "data": "", "model": "p_t_vsc_{bus_ac}, q_t_vsc_{bus_ac}", "default": "", "units": "W, var", "description": "Power at the poles"},
        {"type": "Output", "tex": "p_{filter}",   "data": "", "model": "p_filter_loss_{bus_ac}",     "default": "", "units": "W", "description": "Filter resistive loss"},
    ]
    keep = [d for d in _loss_descriptions() if not d["model"].startswith("i_vsc_")]
    return own + keep


def _zmul(R, X, ir, ii):
    """(R + jX)(ir + j ii) in real form."""
    return R*ir - X*ii, R*ii + X*ir


def acdc_3ph_4w_pq_lcl(grid, vsc_data):
    '''
    AC-DC converter, 3 phase 4 wire, LCL filter, per-phase p and q controlled at the bus,
    with the surrogate losses and thermal networks of acdc_3ph_4w_pq_loss.
    Dual-backend (SymPy / CasADi) via grid.backend; real-form nodal algebra.
    '''
    name = vsc_data['bus_ac']
    bus_dc_name = vsc_data['bus_dc']
    bk = grid.backend

    def sym(s):
        return bk.symbols(f'{s}_vsc_{name}')       # _vsc_: the bus's source has R_s_{name}, X_s_{name}

    # filter parameters (the neutral branch defaults to the phase values)
    L_t, R_t, L_s, R_s, C_f, R_d, F_n = (sym(p) for p in ('L_t', 'R_t', 'L_s', 'R_s', 'C_f', 'R_d', 'F_n'))
    L_tn, R_tn, L_sn, R_sn = (sym(p) for p in ('L_tn', 'R_tn', 'L_sn', 'R_sn'))
    has_c = vsc_data['C_f'] > 0
    gf = 'vsg' in vsc_data                                   # grid-forming: a nested vsg sets the poles
    w = 2*np.pi*F_n*(bk.symbols(f'omega_{name}') if gf else 1)   # the VSG's frequency, islanded too
    Zt = {ph: (R_t, w*L_t) for ph in 'abc'} | {'n': (R_tn, w*L_tn)}
    Zs = {ph: (R_s, w*L_s) for ph in 'abc'} | {'n': (R_sn, w*L_sn)}
    Zc = (R_d, -1/(w*C_f)) if has_c else None

    _check_filter(vsc_data)

    # per-phase p, q setpoints at the POI (may be replaced by a vsc_ctrl)
    p = {ph: bk.symbols(f'p_vsc_{ph}_{name}') for ph in 'abc'}
    q = {ph: bk.symbols(f'q_vsc_{ph}_{name}') for ph in 'abc'}
    p_dc = bk.symbols(f'p_vsc_{bus_dc_name}')

    # POI node voltages
    V = {ph: (bk.symbols(f'V_{name}_{k}_r'), bk.symbols(f'V_{name}_{k}_i')) for k, ph in enumerate(PHASES)}
    # unknowns
    e = {ph: (bk.symbols(f'e_vsc_{name}_{ph}_r'), bk.symbols(f'e_vsc_{name}_{ph}_i')) for ph in 'abc'}
    e['n'] = (0, 0)                                          # neutral leg: modulation reference 0
    v_m = (bk.symbols(f'v_m_vsc_{name}_r'), bk.symbols(f'v_m_vsc_{name}_i'))
    X = {ph: (bk.symbols(f'v_x_vsc_{name}_{ph}_r'), bk.symbols(f'v_x_vsc_{name}_{ph}_i')) for ph in PHASES}
    i_t = {ph: (bk.symbols(f'i_t_vsc_{name}_{ph}_r'), bk.symbols(f'i_t_vsc_{name}_{ph}_i')) for ph in PHASES}
    i_s = {ph: (bk.symbols(f'i_vsc_{name}_{ph}_r'), bk.symbols(f'i_vsc_{name}_{ph}_i')) for ph in PHASES}

    # DC node voltages
    v_pos = bk.symbols(f'V_{bus_dc_name}_0_r')
    v_neg = bk.symbols(f'V_{bus_dc_name}_1_r')
    v_dc = v_pos - v_neg

    eqs = []
    for ph in PHASES:
        E = (e[ph][0] + v_m[0], e[ph][1] + v_m[1])           # pole voltage to ground
        dt = _zmul(*Zt[ph], *i_t[ph])
        eqs += [E[0] - X[ph][0] - dt[0], E[1] - X[ph][1] - dt[1]]          # converter-side inductor
        to = V[ph] if ph != 'n' else V['n']
        ds = _zmul(*Zs[ph], *i_s[ph])
        eqs += [X[ph][0] - to[0] - ds[0], X[ph][1] - to[1] - ds[1]]        # grid-side inductor
        if ph == 'n' or not has_c:                                         # no capacitor branch
            eqs += [i_t[ph][0] - i_s[ph][0], i_t[ph][1] - i_s[ph][1]]
        else:                                                              # capacitor to the POI neutral
            dc_ = _zmul(*Zc, i_t[ph][0] - i_s[ph][0], i_t[ph][1] - i_s[ph][1])
            eqs += [X[ph][0] - V['n'][0] - dc_[0], X[ph][1] - V['n'][1] - dc_[1]]
    for ph in 'abc' if not gf else ():                                     # p, q at the POI (the vsg
        vr, vi = V[ph][0] - V['n'][0], V[ph][1] - V['n'][1]                # sets the poles instead)
        ir, ii = i_s[ph]
        eqs += [vr*ir + vi*ii - p[ph], vi*ir - vr*ii - q[ph]]
    eqs += [sum(i_t[ph][0] for ph in PHASES), sum(i_t[ph][1] for ph in PHASES)]   # no fundamental on the DC side

    # pole powers and losses
    p_pole = {ph: e[ph][0]*i_t[ph][0] + e[ph][1]*i_t[ph][1] for ph in 'abc'}
    q_pole = {ph: e[ph][1]*i_t[ph][0] - e[ph][0]*i_t[ph][1] for ph in 'abc'}
    legs = {ph: (i_t[ph][0], i_t[ph][1], p_pole[ph], e[ph]) for ph in 'abc'} | \
        {'n': (i_t['n'][0], i_t['n'][1], None, None)}
    p_loss_total = add_losses_thermal(grid, vsc_data, name, legs, v_dc)

    eq_p_dc = -p_dc + sum(p_pole.values()) + p_loss_total
    i_d = p_dc/v_dc

    ys = [x for ph in 'abc' for x in e[ph]] + list(v_m) + \
         [x for ph in PHASES for x in (*X[ph], *i_t[ph], *i_s[ph])] + [p_dc]
    grid.dae['g'] += eqs + [eq_p_dc]
    grid.dae['y_ini'] += ys
    grid.dae['y_run'] += ys

    # initial guesses: poles and filter nodes at the bus's nominal phase voltages
    U = next(b['U_kV'] for b in grid.data['buses'] if b['name'] == name)*1e3/np.sqrt(3)
    for k, ph in enumerate('abc'):
        ang = -2*np.pi/3*k
        for var in (e[ph], X[ph]):
            grid.dae['xy_0_dict'].update({str(var[0]): U*np.cos(ang), str(var[1]): U*np.sin(ang)})

    # AC-side injections into the POI: grid-side currents; the capacitors return to the neutral
    for ph in PHASES:
        idx_r, idx_i = grid.node2idx(name, ph)
        ir, ii = i_s[ph]
        if ph == 'n' and has_c:
            ir = ir + sum(i_t[k][0] - i_s[k][0] for k in 'abc')
            ii = ii + sum(i_t[k][1] - i_s[k][1] for k in 'abc')
        grid.dae['g'][idx_r] += -ir
        grid.dae['g'][idx_i] += -ii
        grid.dae['h_dict'][f'i_vsc_{name}_{ph}_m'] = (i_s[ph][0]**2 + i_s[ph][1]**2)**0.5
        grid.dae['h_dict'][f'i_t_vsc_{name}_{ph}_m'] = (i_t[ph][0]**2 + i_t[ph][1]**2)**0.5

    # DC-side current injections
    idx_r, _ = grid.node2idx(bus_dc_name, 'a')
    grid.dae['g'][idx_r] += i_d
    idx_r, _ = grid.node2idx(bus_dc_name, 'b')
    grid.dae['g'][idx_r] += -i_d

    u_dict = {f'v_dc_{bus_dc_name}_ref': 800.0}
    if not gf:
        u_dict.update({str(p[ph]): 0.0 for ph in 'abc'})
        u_dict.update({str(q[ph]): 0.0 for ph in 'abc'})
    grid.dae['u_ini_dict'].update(u_dict)
    grid.dae['u_run_dict'].update(u_dict)

    f = vsc_data
    grid.dae['params_dict'].update({
        f'L_t_vsc_{name}': f['L_t'], f'R_t_vsc_{name}': f['R_t'], f'L_s_vsc_{name}': f['L_s'], f'R_s_vsc_{name}': f['R_s'],
        f'L_tn_vsc_{name}': f.get('L_tn', f['L_t']), f'R_tn_vsc_{name}': f.get('R_tn', f['R_t']),
        f'L_sn_vsc_{name}': f.get('L_sn', f['L_s']), f'R_sn_vsc_{name}': f.get('R_sn', f['R_s']),
        f'R_d_vsc_{name}': f['R_d'], f'F_n_vsc_{name}': f.get('F_n', 50.0),
        f'R_dc_{bus_dc_name}': 1e-6,
        f'K_dc_{bus_dc_name}': 1e-6,
        f'R_gdc_{bus_dc_name}': 3.0,
    })
    if has_c:
        grid.dae['params_dict'][f'C_f_vsc_{name}'] = f['C_f']

    # outputs: POI and pole powers, filter loss, modulation indices, dc voltage
    p_poi = sum((V[ph][0] - V['n'][0])*i_s[ph][0] + (V[ph][1] - V['n'][1])*i_s[ph][1] for ph in 'abc')
    q_poi = sum((V[ph][1] - V['n'][1])*i_s[ph][0] - (V[ph][0] - V['n'][0])*i_s[ph][1] for ph in 'abc')
    p_t, q_t = sum(p_pole.values()), sum(q_pole.values())
    h = grid.dae['h_dict']
    h[f'p_vsc_{name}'] = p_poi
    h[f'q_vsc_{name}'] = q_poi
    h[f's_vsc_{name}'] = (p_poi**2 + q_poi**2)**0.5
    h[f'p_t_vsc_{name}'] = p_t
    h[f'q_t_vsc_{name}'] = q_t
    h[f'p_filter_loss_{name}'] = p_t - p_poi
    for ph in 'abc':
        h[f'm_vsc_{ph}_{name}'] = np.sqrt(2)*(e[ph][0]**2 + e[ph][1]**2)**0.5/(v_dc/2)
    h[f'v_dc_{bus_dc_name}'] = v_dc
    h[f'v_anm_{name}'] = ((V['a'][0] - V['n'][0])**2 + (V['a'][1] - V['n'][1])**2)**0.5


def _check_filter(vsc_data):
    """Warn when the filter differs from the one the loss table (or coefficients) was made for."""
    src = vsc_data['loss_table'].replace('.npz', '.json') if vsc_data.get('loss_table') else vsc_data['loss_coefs']
    with open(src, encoding='utf-8') as fobj:
        design = json.load(fobj).get('design', {})
    pairs = (('L_t', 'Lt'), ('R_t', 'Rt'), ('C_f', 'C'), ('R_d', 'Rd'))
    off = [f'{k} {vsc_data[k]:g} (fitted with {design[j]:g})' for k, j in pairs
           if j in design and not np.isclose(vsc_data[k], design[j], rtol=0.01)]
    if off:
        warnings.warn(f"acdc_3ph_4w_pq_lcl: the filter differs from the one the losses were "
                      f"tabulated or fitted with ({', '.join(off)}); the PWM ripple, and so the losses, change with it")
