r"""
Bidirectional AC-DC converter, 3 phase + neutral (four legs), two DC poles, controlled in
**per-phase active and reactive power**, with the semiconductor losses and junction
temperatures of the four-leg VSC paper (paper_vsc4w_losses).

The AC and DC equations are those of `acdc_3ph_4w_pq`. The losses are not a quadratic in the
RMS current: per leg $k \in \{a, b, c, n\}$ and device type (the leg's two IGBTs, its two
diodes) a surrogate of the paper's model (PWM ripple from a harmonic solve, losses commutation
by commutation from the vendor's PLECS XML tables), fitted by the paper's
`code/pydae_loss_surrogate.py` and read here from a JSON file:

$$P = \sum_j \left(c_{0,j} + c_{1,j}\,(T_j - 25)\right) b_j, \qquad
b = [\hat I,\ \hat I m_c,\ \hat I^2,\ \hat I^2 m_c,\ \sqrt{\hat I},\ 1,\ \delta \hat I,\ \delta]$$

with $\hat I = \sqrt2 |i_k|$, $m_c = m\cos\varphi = 2\sqrt2\,\Re(v_k \bar i_k)/(v_{dc}|i_k|)$ (0 for the
neutral leg, whose modulation reference is 0) and $\delta = v_{dc}/V_{dc0} - 1$ ($|i_k|$ smoothed,
$|i|^2 \to |i|^2 + 10^{-2}$). The fit holds for the
converter's filter, switching frequency and the training ranges recorded in the JSON.

**Thermal network** (each device carries half its pair's loss; top and bottom devices are
identical, so one network per leg and device type). The junction-case Foster terms of each
XML with $\tau <$ `tau_min` (default 10 ms) are algebraic, a series resistance $R_f$ at the
junction, so the model runs at large steps; the rest is one of two forms (`thermal`):

- `"cauer"` (default; the network PLECS simulates): the Cauer equivalent of the remaining
  Foster terms, nodes $T_1 \dots T_n$ from the junction outwards, the last joined to the heat
  sink through $R_n + R_{thCH}$; $T_j = T_1 + R_f P/2$. The heat sink receives what flows
  out of the chains, $C_{hs} T_{hs}' = \sum 2(T_n - T_{hs})/(R_n + R_{thCH}) - (T_{hs} - T_{amb})/R_{th,hs}$.
  The chain's modes are exactly the kept Foster time constants.
- `"foster"` (the datasheet form): $\theta' = (R\,P/2 - \theta)/\tau$,
  $T_j = T_{hs} + (R_{thCH} + R_f) P/2 + \sum\theta$, and the heat sink sees the losses directly,
  $T_{hs}' = (T_{amb} + R_{th,hs} P_{tot} - T_{hs})/\tau_{hs}$.

Both have the same steady state; the Foster form's junctions rise faster after a step
(case-side thermal mass is on the heat sink side of $R_{thCH}$ only in the Cauer form).

**HJSON snippet** (paths relative to the working directory)

```hjson
vscs: [
    {bus_ac: "AC", bus_dc: "DC", type: "acdc_3ph_4w_pq_loss",
     xml_igbt: "FS75R12KT4_switch.xml", xml_diode: "FS75R12KT4_diode.xml",
     loss_coefs: "acdc_3ph_4w_pq_loss_coefs.json",
     Rth_hs: 0.01, tau_hs: 180, RthCH_igbt: 0.195, RthCH_diode: 0.311, T_amb: 40, tau_min: 0.01,
     thermal: "cauer"}
]
```
"""

import hashlib
import json
import re
import warnings

import numpy as np

PHASES = ('a', 'b', 'c', 'n')
BASIS = ["I", "I*mc", "I**2", "I**2*mc", "sqrt(I)", "1", "d*I", "d"]


def descriptions():
    return [
        {"type": "Parameter", "tex": "R_{th,hs}",   "data": "Rth_hs",      "model": "Rth_hs_{bus_ac}",      "default": "",   "units": "K/W", "description": "Heat sink to ambient thermal resistance"},
        {"type": "Parameter", "tex": r"\tau_{hs}",  "data": "tau_hs",      "model": "tau_hs_{bus_ac}",      "default": "",   "units": "s",   "description": "Heat sink time constant"},
        {"type": "Parameter", "tex": "R_{thCH,T}",  "data": "RthCH_igbt",  "model": "RthCH_igbt_{bus_ac}",  "default": "",   "units": "K/W", "description": "IGBT case to heat sink thermal resistance"},
        {"type": "Parameter", "tex": "R_{thCH,D}",  "data": "RthCH_diode", "model": "RthCH_diode_{bus_ac}", "default": "",   "units": "K/W", "description": "Diode case to heat sink thermal resistance"},
        {"type": "Parameter", "tex": "V_{dc0}",     "data": "",            "model": "V_dc0_{bus_ac}",       "default": "loss_coefs", "units": "V", "description": "DC voltage the surrogate is normalised to"},
        {"type": "Parameter", "tex": r"\tau_{min}", "data": "tau_min",     "model": "",                     "default": 0.01, "units": "s",   "description": "Foster terms faster than this are algebraic (build time)"},
        {"type": "Parameter", "tex": "",            "data": "thermal",     "model": "",                     "default": "cauer", "units": "", "description": "Thermal network form: cauer (as PLECS) or foster (datasheet)"},
        {"type": "Parameter", "tex": "R_{dc}",      "data": "",            "model": "R_dc_{bus_dc}",        "default": 1e-6, "units": r"\Omega", "description": "DC series resistance"},
        {"type": "Parameter", "tex": "R_{gdc}",     "data": "",            "model": "R_gdc_{bus_dc}",       "default": 3.0,  "units": r"\Omega", "description": "DC neutral-to-ground resistance"},
        {"type": "Input",     "tex": "T_{amb}",     "data": "T_amb",       "model": "T_amb_{bus_ac}",       "default": 40.0, "units": "°C",  "description": "Ambient temperature"},
        {"type": "Input",     "tex": "p_\\varphi^{ref}", "data": "", "model": "p_vsc_{ph}_{bus_ac}", "default": 0.0, "units": "W",   "description": "Per-phase active-power setpoint (replaced when a vsc_ctrl is attached)"},
        {"type": "Input",     "tex": "q_\\varphi^{ref}", "data": "", "model": "q_vsc_{ph}_{bus_ac}", "default": 0.0, "units": "var", "description": "Per-phase reactive-power setpoint"},
        {"type": "Dynamic State",   "tex": "T_{hs}",  "data": "", "model": "T_hs_{bus_ac}", "default": "", "units": "°C", "description": "Heat sink temperature"},
        {"type": "Dynamic State",   "tex": "T_m",      "data": "", "model": "T_node_{igbt,diode}_{ph}_{m}_{bus_ac}", "default": "", "units": "°C", "description": "Cauer node m, from the junction outwards (thermal: cauer)"},
        {"type": "Dynamic State",   "tex": r"\theta",  "data": "", "model": "theta_{igbt,diode}_{ph}_{m}_{bus_ac}", "default": "", "units": "K", "description": "Foster term m of the junction-case network, tau >= tau_min (thermal: foster)"},
        {"type": "Algebraic State", "tex": r"i_\varphi^{r,i}", "data": "", "model": "i_vsc_{bus_ac}_{ph}_{r,i}", "default": "", "units": "A", "description": "Per-phase converter current (a/b/c/n)"},
        {"type": "Algebraic State", "tex": "P_{T,D}", "data": "", "model": "p_loss_{igbt,diode}_{ph}_{bus_ac}", "default": "", "units": "W", "description": "Loss of the leg's IGBT pair / diode pair"},
        {"type": "Algebraic State", "tex": "p_{dc}", "data": "", "model": "p_vsc_{bus_dc}", "default": "", "units": "W", "description": "DC-side active power"},
        {"type": "Output", "tex": "p_{vsc}",       "data": "", "model": "p_vsc_{bus_ac}",      "default": "", "units": "W",   "description": "Total AC active power"},
        {"type": "Output", "tex": "q_{vsc}",       "data": "", "model": "q_vsc_{bus_ac}",      "default": "", "units": "var", "description": "Total AC reactive power"},
        {"type": "Output", "tex": "|s_{vsc}|",     "data": "", "model": "s_vsc_{bus_ac}",      "default": "", "units": "VA",  "description": "Total AC apparent power magnitude"},
        {"type": "Output", "tex": "p_{loss}",      "data": "", "model": "p_vsc_loss_{bus_ac}", "default": "", "units": "W",   "description": "Total semiconductor loss"},
        {"type": "Output", "tex": "T_j",           "data": "", "model": "T_j_{igbt,diode}_{ph}_{bus_ac}", "default": "", "units": "°C", "description": "Junction temperature of the leg's IGBTs / diodes"},
        {"type": "Output", "tex": "v_{dc}",        "data": "", "model": "v_dc_{bus_dc}",       "default": "", "units": "V",   "description": "DC pole-to-pole voltage"},
        {"type": "Output", "tex": "|v_{an}|",      "data": "", "model": "v_anm_{bus_ac}",      "default": "", "units": "V",   "description": "Phase-a to neutral voltage magnitude"},
    ]


def foster(path):
    """Junction-case Foster terms (R K/W, tau s) of a PLECS thermal description."""
    with open(path, encoding='utf-8') as fobj:
        text = fobj.read()
    return [(float(r), float(t)) for r, t in re.findall(r'<RTauElement R="([^"]+)" Tau="([^"]+)"', text)]


def cauer(R, tau):
    """The Cauer equivalent (C_k, R_k from the junction outwards) of a Foster network
    (R, tau): Z(s) = sum R_i / (1 + s tau_i), expanded as the continued fraction
    Y = s C_1 + 1 / (R_1 + 1 / (s C_2 + ...)), as PLECS does (PLECS User Manual 5.0,
    "Editing the Thermal Equivalent Circuit"). From paper_vsc4w_losses, thermal_dynamics.cauer."""
    P = np.polynomial.polynomial

    def trim(p, ref):                                    # drop round-off "leading" coefficients
        p = np.array(p, float)
        while len(p) > 1 and abs(p[-1]) < 1e-12 * np.abs(ref).max():
            p = p[:-1]
        return p
    num, den = np.zeros(1), np.ones(1)                  # Z = num / den
    for r, t in zip(R, tau):
        num = P.polyadd(P.polymul(num, [1.0, t]), [r * c for c in den])
        den = P.polymul(den, [1.0, t])
    Cs, Rs = [], []
    y_num, y_den = den, num                             # Y = 1 / Z
    for _ in range(len(R)):
        C = y_num[-1] / y_den[-1]                       # Y ~ s C as s -> inf
        Cs.append(C)
        rem = trim(P.polysub(y_num, P.polymul([0.0, C], y_den)), y_num)
        z_num, z_den = y_den, rem                       # Z' = 1 / (Y - s C)
        Rk = z_num[-1] / z_den[-1]
        Rs.append(Rk)
        rest = trim(P.polysub(z_num, P.polymul([Rk], z_den)), z_num)
        if np.abs(rest).max() < 1e-12 * np.abs(z_num).max():
            break
        y_num, y_den = z_den, rest
    assert abs(sum(Rs) - sum(R)) < 1e-9 * sum(R), (Rs, R)
    return np.array(Cs), np.array(Rs)


def _check_xml(path, expected, which):
    with open(path, 'rb') as fobj:
        digest = hashlib.sha256(fobj.read()).hexdigest()
    if digest != expected:
        warnings.warn(f'acdc_3ph_4w_pq_loss: {which} XML {path} differs from the one the loss '
                      f'coefficients were fitted to; re-run pydae_loss_surrogate.py')


def acdc_3ph_4w_pq_loss(grid, vsc_data):
    '''
    AC-DC converter, 3 phase 4 wire, per-phase p_ac and q_ac controlled, with the
    surrogate losses and Foster thermal networks of the four-leg VSC paper.
    Dual-backend (SymPy / CasADi) via grid.backend; real-form nodal algebra.
    '''
    bus_ac_name = vsc_data['bus_ac']
    bus_dc_name = vsc_data['bus_dc']
    bk = grid.backend

    with open(vsc_data['loss_coefs'], encoding='utf-8') as fobj:
        coefs = json.load(fobj)
    if coefs['basis'] != BASIS:
        raise ValueError(f"acdc_3ph_4w_pq_loss: {vsc_data['loss_coefs']} has basis {coefs['basis']}, "
                         f"this model implements {BASIS}; re-run pydae_loss_surrogate.py")
    _check_xml(vsc_data['xml_igbt'], coefs['xml']['igbt']['sha256'], 'IGBT')
    _check_xml(vsc_data['xml_diode'], coefs['xml']['diode']['sha256'], 'diode')
    tau_min = vsc_data.get('tau_min', 0.01)
    thermal = vsc_data.get('thermal', 'cauer')
    if thermal not in ('cauer', 'foster'):
        raise ValueError(f"acdc_3ph_4w_pq_loss: thermal must be 'cauer' or 'foster', not {thermal!r}")
    networks = {'igbt': foster(vsc_data['xml_igbt']), 'diode': foster(vsc_data['xml_diode'])}

    # per-phase p, q setpoints (may be replaced by a vsc_ctrl)
    p_a = bk.symbols(f'p_vsc_a_{bus_ac_name}')
    p_b = bk.symbols(f'p_vsc_b_{bus_ac_name}')
    p_c = bk.symbols(f'p_vsc_c_{bus_ac_name}')
    q_a = bk.symbols(f'q_vsc_a_{bus_ac_name}')
    q_b = bk.symbols(f'q_vsc_b_{bus_ac_name}')
    q_c = bk.symbols(f'q_vsc_c_{bus_ac_name}')

    p_dc = bk.symbols(f'p_vsc_{bus_dc_name}')

    # AC node voltages (rectangular)
    v_a_r = bk.symbols(f'V_{bus_ac_name}_0_r'); v_a_i = bk.symbols(f'V_{bus_ac_name}_0_i')
    v_b_r = bk.symbols(f'V_{bus_ac_name}_1_r'); v_b_i = bk.symbols(f'V_{bus_ac_name}_1_i')
    v_c_r = bk.symbols(f'V_{bus_ac_name}_2_r'); v_c_i = bk.symbols(f'V_{bus_ac_name}_2_i')
    v_n_r = bk.symbols(f'V_{bus_ac_name}_3_r'); v_n_i = bk.symbols(f'V_{bus_ac_name}_3_i')

    # AC algebraic currents (rectangular)
    i_a_r = bk.symbols(f'i_vsc_{bus_ac_name}_a_r'); i_a_i = bk.symbols(f'i_vsc_{bus_ac_name}_a_i')
    i_b_r = bk.symbols(f'i_vsc_{bus_ac_name}_b_r'); i_b_i = bk.symbols(f'i_vsc_{bus_ac_name}_b_i')
    i_c_r = bk.symbols(f'i_vsc_{bus_ac_name}_c_r'); i_c_i = bk.symbols(f'i_vsc_{bus_ac_name}_c_i')
    i_n_r = bk.symbols(f'i_vsc_{bus_ac_name}_n_r'); i_n_i = bk.symbols(f'i_vsc_{bus_ac_name}_n_i')

    # DC node voltages
    v_pos = bk.symbols(f'V_{bus_dc_name}_0_r')
    v_neg = bk.symbols(f'V_{bus_dc_name}_1_r')
    v_dc = v_pos - v_neg

    # thermal parameters and states
    Rth_hs = bk.symbols(f'Rth_hs_{bus_ac_name}')
    tau_hs = bk.symbols(f'tau_hs_{bus_ac_name}')
    RthCH = {'igbt': bk.symbols(f'RthCH_igbt_{bus_ac_name}'), 'diode': bk.symbols(f'RthCH_diode_{bus_ac_name}')}
    V_dc0 = bk.symbols(f'V_dc0_{bus_ac_name}')
    T_amb = bk.symbols(f'T_amb_{bus_ac_name}')
    T_hs = bk.symbols(f'T_hs_{bus_ac_name}')

    # phase apparent powers in real form: s = (v - v_n) * conj(i)
    def _pq(v_r, v_i, vn_r, vn_i, ir, ii):
        re = (v_r - vn_r)*ir + (v_i - vn_i)*ii
        im = (v_i - vn_i)*ir - (v_r - vn_r)*ii
        return re, im

    re_s_a, im_s_a = _pq(v_a_r, v_a_i, v_n_r, v_n_i, i_a_r, i_a_i)
    re_s_b, im_s_b = _pq(v_b_r, v_b_i, v_n_r, v_n_i, i_b_r, i_b_i)
    re_s_c, im_s_c = _pq(v_c_r, v_c_i, v_n_r, v_n_i, i_c_r, i_c_i)
    re_s_n = v_n_r*i_n_r + v_n_i*i_n_i
    im_s_n = v_n_i*i_n_r - v_n_r*i_n_i

    eq_i_a_r = re_s_a - p_a
    eq_i_b_r = re_s_b - p_b
    eq_i_c_r = re_s_c - p_c
    eq_i_a_i = im_s_a - q_a
    eq_i_b_i = im_s_b - q_b
    eq_i_c_i = im_s_c - q_c

    eq_i_n_r = i_n_r + i_a_r + i_b_r + i_c_r
    eq_i_n_i = i_n_i + i_a_i + i_b_i + i_c_i

    # losses per leg and device type: the surrogate, junction temperatures from the network
    legs = {'a': (v_a_r, v_a_i, i_a_r, i_a_i), 'b': (v_b_r, v_b_i, i_b_r, i_b_i),
            'c': (v_c_r, v_c_i, i_c_r, i_c_i), 'n': (v_n_r, v_n_i, i_n_r, i_n_i)}
    d = v_dc/V_dc0 - 1
    eq_loss, y_loss, f_th, x_th, p_loss_total, T_j = [], [], [], [], 0, {}
    q_hs, x_foster, x_cauer = 0, [], []                  # heat into the heat sink (cauer), states by form
    for ph in PHASES:
        v_r, v_i, ir, ii = legs[ph]
        i_abs = bk.sqrt(ir**2 + ii**2 + 0.01)
        i_pk = np.sqrt(2)*i_abs                                   # fundamental amplitude
        # m cos(phi), from the leg's real power; the neutral leg's modulation reference is 0
        # (as the surrogate was fitted), whatever the neutral node's voltage to ground
        mc = 0 if ph == 'n' else 2*np.sqrt(2)*(v_r*ir + v_i*ii)/(v_dc*i_abs)
        b = [i_pk, i_pk*mc, i_pk**2, i_pk**2*mc, bk.sqrt(i_pk), 1, d*i_pk, d]
        for dev in ('igbt', 'diode'):
            P = bk.symbols(f'p_loss_{dev}_{ph}_{bus_ac_name}')   # both devices of the type in the leg
            fast = [(R, tau) for R, tau in networks[dev] if tau < tau_min]   # too fast for the step
            slow = [(R, tau) for R, tau in networks[dev] if tau >= tau_min]
            R_f = sum(R for R, _ in fast)                         # algebraic, in series at the junction
            if thermal == 'foster':
                theta_sum = 0
                for m, (R, tau) in enumerate(slow):
                    theta = bk.symbols(f'theta_{dev}_{ph}_{m}_{bus_ac_name}')
                    f_th += [(R*P/2 - theta)/tau]
                    x_th += [theta]
                    x_foster += [theta]
                    theta_sum += theta
                T_j[(dev, ph)] = T_hs + (RthCH[dev] + R_f)*P/2 + theta_sum
            elif not slow:                                        # nothing slow enough: all algebraic
                T_j[(dev, ph)] = T_hs + (RthCH[dev] + R_f)*P/2
                q_hs += P
            else:
                Cs, Rs = cauer(*zip(*slow))
                nodes = [bk.symbols(f'T_node_{dev}_{ph}_{m}_{bus_ac_name}') for m in range(len(Cs))]
                n = len(nodes)
                flow = [(nodes[m] - nodes[m + 1])/Rs[m] for m in range(n - 1)]   # node m -> m+1, per device
                flow += [(nodes[-1] - T_hs)/(Rs[-1] + RthCH[dev])]                # last node -> heat sink
                for m in range(n):
                    inflow = P/2 if m == 0 else flow[m - 1]
                    f_th += [(inflow - flow[m])/Cs[m]]
                x_th += nodes
                x_cauer += nodes
                T_j[(dev, ph)] = nodes[0] + R_f*P/2
                q_hs += 2*flow[-1]                                 # both devices of the pair
            th = T_j[(dev, ph)] - coefs['T_ref']
            c0, c1 = coefs[dev]['c0'], coefs[dev]['c1']
            eq_loss += [P - sum((c0[j] + c1[j]*th)*b[j] for j in range(len(b)))]
            y_loss += [P]
            p_loss_total += P

    # heat sink, C_hs = tau_hs/Rth_hs: the Cauer chains deliver their outflow, the Foster form the losses
    f_th += [(T_amb + Rth_hs*(q_hs if thermal == 'cauer' else p_loss_total) - T_hs)/tau_hs]
    x_th += [T_hs]

    p_ac_total = p_a + p_b + p_c
    eq_p_dc = -p_dc + p_ac_total + p_loss_total
    i_d = p_dc/v_dc

    grid.dae['f'] += f_th
    grid.dae['x'] += x_th
    grid.dae['g'] += [eq_i_a_r, eq_i_a_i, eq_i_b_r, eq_i_b_i,
                      eq_i_c_r, eq_i_c_i, eq_i_n_r, eq_i_n_i,
                      eq_p_dc] + eq_loss
    ys = [i_a_r, i_a_i, i_b_r, i_b_i, i_c_r, i_c_i, i_n_r, i_n_i, p_dc] + y_loss
    grid.dae['y_ini'] += ys
    grid.dae['y_run'] += ys
    grid.dae['xy_0_dict'].update({str(x): 0.0 for x in x_foster})
    grid.dae['xy_0_dict'].update({str(x): vsc_data.get('T_amb', 40.0) for x in x_cauer + [T_hs]})
    grid.dae['xy_0_dict'].update({str(y): 10.0 for y in y_loss})

    # AC-side current injections + magnitudes
    for ph, ir, ii in [('a', i_a_r, i_a_i), ('b', i_b_r, i_b_i),
                       ('c', i_c_r, i_c_i), ('n', i_n_r, i_n_i)]:
        idx_r, idx_i = grid.node2idx(bus_ac_name, ph)
        grid.dae['g'][idx_r] += -ir
        grid.dae['g'][idx_i] += -ii
        grid.dae['h_dict'][f'i_vsc_{bus_ac_name}_{ph}_m'] = (ir**2 + ii**2)**0.5

    # DC-side current injections
    idx_r, _ = grid.node2idx(bus_dc_name, 'a')
    grid.dae['g'][idx_r] += i_d
    idx_r, _ = grid.node2idx(bus_dc_name, 'b')
    grid.dae['g'][idx_r] += -i_d

    u_dict = {
        f'v_dc_{bus_dc_name}_ref': 800.0,
        str(p_a): 0.0, str(p_b): 0.0, str(p_c): 0.0,
        str(q_a): 0.0, str(q_b): 0.0, str(q_c): 0.0,
        str(T_amb): vsc_data.get('T_amb', 40.0),
    }
    grid.dae['u_ini_dict'].update(u_dict)
    grid.dae['u_run_dict'].update(u_dict)

    grid.dae['params_dict'].update({
        f'Rth_hs_{bus_ac_name}': vsc_data['Rth_hs'],
        f'tau_hs_{bus_ac_name}': vsc_data['tau_hs'],
        f'RthCH_igbt_{bus_ac_name}': vsc_data['RthCH_igbt'],
        f'RthCH_diode_{bus_ac_name}': vsc_data['RthCH_diode'],
        f'V_dc0_{bus_ac_name}': coefs['V_dc0'],
        f'R_dc_{bus_dc_name}': 1e-6,
        f'K_dc_{bus_dc_name}': 1e-6,
        f'R_gdc_{bus_dc_name}': 3.0,
    })

    # outputs: total apparent power, losses, junction temperatures, dc voltage
    p_vsc = re_s_a + re_s_b + re_s_c + re_s_n
    q_vsc = im_s_a + im_s_b + im_s_c + im_s_n
    grid.dae['h_dict'][f'p_vsc_{bus_ac_name}'] = p_vsc
    grid.dae['h_dict'][f'q_vsc_{bus_ac_name}'] = q_vsc
    grid.dae['h_dict'][f's_vsc_{bus_ac_name}'] = (p_vsc**2 + q_vsc**2)**0.5
    grid.dae['h_dict'][f'p_vsc_loss_{bus_ac_name}'] = p_loss_total
    for (dev, ph), tj in T_j.items():
        grid.dae['h_dict'][f'T_j_{dev}_{ph}_{bus_ac_name}'] = tj
    grid.dae['h_dict'][f'v_dc_{bus_dc_name}'] = v_dc
    grid.dae['h_dict'][f'v_anm_{bus_ac_name}'] = ((v_a_r - v_n_r)**2 + (v_a_i - v_n_i)**2)**0.5
