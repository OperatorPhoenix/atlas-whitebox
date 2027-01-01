"""recovered/reverse_llama.py -- THE REVERSE BOUND AT DEPTH ON THE LLAMA FORM (2026-11-01, track X lane SD).

WHAT IT COMPUTES. RV2's decision-direction reverse bound (`reverse.py`) with the Llama form's own factors, so a 30-block
RMSNorm / SwiGLU / RoPE / GQA net (SmolLM2-135M) can be certified at a point, or its stop located.
`certify_reverse_llama` is `reverse.certify_reverse(rx=LL_FACTORS)` with one block account swapped: after RV's
`block_account` (RX on), `block_account_llama` takes minima with the LL bounds of the same quantities where RV's chain
consumes them -- the block output's injection psi_l (LL6's attention carriage; the SwiGLU half's own part by LL1-LL3)
and the remainder data RV's adjoint pairing reads -- on `reverse.NetLean` with a 256-tangent JVP chunk. RV's Gram
recursion, readout tiers and adjoint run unchanged, so an LL certificate is never wider than RX's on the same object.
`--recovered-reverse-llama-check` gates it (`_check_recovered_reverse_llama.py`).

THE THEOREM: `mechanics/developments/RECOVERED_COMPUTATION_CORE_PROOFS.md` T6. The names the code carries
(`RECOVERED_COMPUTATION_X_REVERSE_DEPTH_LLAMA.md` §2): LL1 the norm's exact remainder (in `reverse.py`); LL2 the SwiGLU
product's exact cross term; LL3 SiLU's Lagrange remainder; LL4-LL5 RoPE and GQA, exact linear maps; LL6 the attention
half's fresh injections carried by realized maps. `rv3=` adds RV3's factors (kinds `*-reverse-decision-bound-llama-iii`).

PREMISES AND BLIND CLASS: RV's (`reverse.py`), with (Z0) for the realized-map products. A verdict is about the weights
this process loaded at the declared point; the reference trajectory, the multipliers and the realized maps are tightness
inputs. No hooks; no ablation; no per-unit statement: "head", "key" and "the MLP half" name groupings of the bound's
arithmetic.
"""
from __future__ import annotations
import math
import numpy as np
from . import composer as CP
from . import reverse as RV
_up, _dn = (CP._up, CP._dn)
_DROP = set()
JVP_CHUNK = 256
LL_FACTORS = RV.RX_FACTORS | {'swiglu'}

def _rown(a):
    """Per-row l2 over the last axis, rounded up (n <= 2^20 terms: relative error far below 1e-12)."""
    a = np.asarray(a, np.float64)
    return np.sqrt(np.sum(a * a, axis=-1)) * (1 + 1e-12)

def own_swiglu(net, l, r, q, acc, sw, facs, psin, Rh2, gelu_C):
    """LL1-LL3: the SwiGLU half's own injections and remainders driven to the block output (per position in `sw`), and
    the tightened pairing data. facs[t]: the factored Grams of the MLP input's realized deviation, each (factor, S, dglob,
    E); psin [T] the attention half's injections at the MLP input (a ball). Returns (own [T], Qg, Qu, Qsg, S2max, trace)."""
    from .archs import silu_second
    b = net.blocks[l]
    T, D = r['x'].shape
    F = net.F
    own = np.full(T, np.inf)
    Qg, Qu, Qsg, S2m = (np.full(T, np.inf) for _ in range(4))
    tr = {'prod_mo': 0.0, 'silu_mo': 0.0, 'inj_mo': 0.0, 'rem_mo': 0.0}
    spre, ssg, sact, smo = (acc['s']['pre'], acc['s']['sg'], acc['s']['act'], acc['s']['mo'])
    gs, us = (slice(0, F), slice(F, 2 * F))
    g2 = float(np.max(np.abs(b['ln2g'])))
    Rg = _up(net.wnorm_slice(l, gs, 'fcW', J=6) * g2 * Rh2)
    Ru = _up(net.wnorm_slice(l, us, 'fcW', J=6) * g2 * Rh2)
    dlo, dhi = q['dact']
    wrow = sw['wrow']
    Wpn = net.wnorm(l, 'pjW')
    for t in sw['K']:
        K, eK = (sw['K'][t], sw['eK'][t])
        Kg, Ku = (K[gs], K[us])
        gp = r['dact_mid'][t]
        rad = _up(0.5 * _up(dhi[t] - dlo[t]))

        def quad(Kx, w, box, Rb):
            return min((RV.rx_mlp_quad(Kx, eK, w, fa, S_, dg, E_, float(psin[t]), box, float(Rb)) for fa, S_, dg, E_ in facs[t]))
        ones = np.ones(F)
        qg = min(quad(Kg, ones, spre[t, gs], Rg[t]), float(acc['d']['pre'][t]))
        qu = min(quad(Ku, ones, spre[t, us], Ru[t]), float(acc['d']['pre'][t]))
        gt = r['pre'][t, gs]
        s2 = silu_second(_dn(gt - qg), _up(gt + qg), gelu_C)
        S2 = np.maximum(np.abs(s2[0]), np.abs(s2[1]))
        up = r['pre'][t, us]
        lin = quad(Kg, gp * gp, spre[t, gs], Rg[t])
        rem_u = float(_up(_up(0.5 * float(np.max(S2)) * qg * qg) + _up(float(np.sqrt(np.sum(rad * rad))) * qg)))
        qsg = float(_up(_up(lin + rem_u) + float(_rown(ssg[t]))))
        linw = quad(Kg, wrow * gp * gp, spre[t, gs], Rg[t])
        remw = float(_up(_up(0.5 * math.sqrt(float(np.max(wrow * S2 * S2))) * qg * qg) + _up(math.sqrt(float(np.max(wrow * rad * rad))) * qg)))
        injw = math.sqrt(float(np.sum(_up(wrow * ssg[t] * ssg[t])))) * (1 + 1e-12)
        qsg_w = float(_up(_up(linw + remw) + injw))
        qu_w = quad(Ku, wrow, spre[t, us], Ru[t])
        prod = 0.0 if 'swiglu-cross' in _DROP else float(_up(qsg_w * qu_w))
        ws = _up(0.5 * S2 * np.abs(up) * wrow)
        silu = float(_up(_up(quad(Kg, ws, spre[t, gs], Rg[t]) ** 2) + _up(math.sqrt(float(np.sum(_up(rad * np.abs(up) * wrow) ** 2))) * (1 + 1e-12) * qg)))
        ipre = min(float(_up(sw['Pn'][t] * float(_rown(spre[t])))), float(_up(np.sum(sw['prow'][t] * spre[t]) * (1 + 1e-12))))
        isg = min(float(_up(sw['Sn'][t] * float(_rown(ssg[t])))), float(_up(np.sum(sw['srow'][t] * ssg[t]) * (1 + 1e-12))))
        iact = min(float(_up(Wpn * float(_rown(sact[t])))), float(_up(np.sum(wrow * sact[t]) * (1 + 1e-12))))
        remn = float(_up(sw['Nn'][t] * float(Rh2[t])))
        own[t] = float(_up(_up(_up(ipre + isg) + _up(iact + remn)) + _up(_up(silu + prod) + float(_rown(smo[t])))))
        Qg[t], Qu[t], Qsg[t], S2m[t] = (qg, qu, qsg, float(np.max(S2)))
        tr['prod_mo'] = max(tr['prod_mo'], prod)
        tr['silu_mo'] = max(tr['silu_mo'], silu)
        tr['inj_mo'] = max(tr['inj_mo'], ipre + isg + iact)
        tr['rem_mo'] = max(tr['rem_mo'], remn)
    return (own, Qg, Qu, Qsg, S2m, tr)

def attn_realized(net, l, r, q, acc, tabs, mk, nIM, Rh1, positions):
    """LL6 at the attention residual xm (Lambda = I) and the block output y (Lambda_t): per position in `positions` the
    attention half's injections and remainders (less the softmax remainder, RX3's) carried by the realized maps, summed
    over heads, plus RX3's softmax remainder at that level and the write's and residual add's injections. Returns
    (at_xm [T], at_y [T], the per-source maxima)."""
    b = net.blocks[l]
    T, D = r['x'].shape
    NH, NKV, DH = (net.NH, net.NKV, net.DH)
    c = abs(net.scale)
    g1 = float(np.max(np.abs(b['ln1g'])))
    qs = [slice(h * DH, (h + 1) * DH) for h in range(NH)]
    ks = [slice(net.nq + g * DH, net.nq + (g + 1) * DH) for g in range(NKV)]
    vs = [slice(net.nq + net.nkv + g * DH, net.nq + net.nkv + (g + 1) * DH) for g in range(NKV)]
    s_q = acc['s']['qkv'] + (acc['s']['qkvr'] if tabs else 0.0)
    rotn = RV._rot_pair_norm(tabs)
    pS = []
    nr = acc['rem'].get('nr')
    for j, sl in enumerate(qs + ks + vs):
        rs = rotn if j < NH + NKV else 1.0
        w = net.wnorm_slice(l, sl) * g1
        if nr is not None:
            w = min(w, net.gnorm(l, 'W', 'ln1g', sl))
        pS.append(_up(rs * _up(_up(w * Rh1) + _rown(s_q[:, sl]))))
    pS = np.stack(pS, 1)
    pq, pk, pv = (pS[:, :NH], pS[:, NH:NH + NKV], pS[:, NH + NKV:])
    if nr is not None:
        pq, pk = (nr['pq'], nr['pk'])
    dq_h, dkh, sc_hi, sc_rad, qn, knh = acc['rem']['s']
    Qm = acc['rem'].get('qk')
    dp2, dvsq = acc['rem']['z']
    s_s, s_p, s_z = (acc['s']['s'], acc['s']['p'], acc['s']['z'])
    SM = acc['rx']['SM']
    Qr = r['qkvr']
    at_x, at_y = (np.full(T, np.inf), np.full(T, np.inf))
    src = {k: 0.0 for k in ('val', 'key', 'qry', 'scores', 'rows', 'blend', 'Rz', 'write')}
    for t in positions:
        Mt = None if net.parallel else mk.get('M', {}).get(t)
        if not net.parallel and Mt is None:
            continue
        eMt = 0.0 if Mt is None else float(mk['eM'][t])
        Lam = None if Mt is None else np.eye(D) + Mt
        if 'll6-lambda' in _DROP:
            Lam, eMt = (None, 0.0)
        aL = None if Lam is None else np.abs(Lam)
        fL = 0.0 if Lam is None else RV.fro_up(aL)
        tot_x, tot_y = (0.0, 0.0)
        for h in range(NH):
            g = net.gidx[h]
            pr, rpr = (r['p'][h, t, :t + 1], q['p'][h, t, :t + 1])
            lv = RV._rx_levels(net, l, r, q, h, t, pr, rpr, None if Lam is None else Mt, eMt, float(nIM[t]) if Lam is not None else 1.0)
            Wo = b['apW'][qs[h], :]
            nW = float(net.wnorm_slice_rows(l, h))
            if Lam is None:
                nLW = nW
                LW = Wo
                eLW = 0.0
            else:
                LW = Wo @ Lam.T
                eLW = float(_up(_up(RV._gam(D + 2) * RV.fro_up(np.abs(Wo)) * fL) + _up(eMt * RV.fro_up(Wo))))
                nLW = float(_up(RV.norm_upper(LW, J=6) + eLW))
            ez = float(_rown(q['z'][t, qs[h]]))
            Kt = Qr[:t + 1, ks[g]]
            Vt = Qr[:t + 1, vs[g]]
            zt = r['z'][t, qs[h]]
            qt = Qr[t, qs[h]]
            qnorm = float(RV._row_up(qt))
            CVK = (Kt * pr[:, None]).T @ (Vt - zt[None, :])
            aC = (np.abs(Kt) * np.abs(pr)[:, None]).T @ np.abs(Vt - zt[None, :])
            eC = float(_up(_up(RV._gam(t + 4) * RV.fro_up(aC)) + _up(float(_rown(np.abs(Kt).T @ np.abs(pr))) * ez)))
            for lvl, (cn, _, sn), nL, Lm, eL in (('xm', lv['xm'], nW, Wo, 0.0), ('y', lv['y'], nLW, LW, eLW)):
                cnc = _up(cn + ez * nL)
                cvn = _up(cnc + sn + ez * nL)
                CL = CVK @ Lm
                nCL = float(_up(_up(RV.norm_upper(CL, J=6) + _up(RV._gam(DH + D + 4) * RV.fro_up(aC) * RV.fro_up(np.abs(Lm)))) + _up(eC * nL + RV.fro_up(aC) * eL)))
                a_val = float(_up(nL * float(np.sum(_up(np.abs(pr) * pv[:t + 1, g])))))
                a_key = float(_up(c * qnorm * float(np.sum(_up(_up(np.abs(pr) * pk[:t + 1, g]) * cnc)))))
                a_q = float(_up(c * nCL * float(pq[t, h])))
                bil = _up(sc_hi * dq_h[t, h] * dkh[:t + 1, h]) if Qm is None else _up(sc_hi * Qm[h, t, :t + 1])
                sc = _up(_up(s_s[h, t, :t + 1] + bil) + _up(sc_rad * _up(qn[t, h] * dkh[:t + 1, h] + dq_h[t, h] * knh[:t + 1, h])))
                if nr is not None:
                    sc = _up(sc + _up(sc_hi * nr['IR'][h, t, :t + 1]))
                a_s = float(_up(np.sum(_up(_up(np.abs(pr) * sc) * cnc))))
                a_p = float(_up(np.sum(_up(s_p[h, t, :t + 1] * cvn))))
                a_z = float(_up(nL * float(_rown(s_z[t, qs[h]]))))
                a_r = float(_up(nL * float(_up(dp2[h, t] * dvsq[h, t]))))
                tot = float(_up(_up(_up(a_val + a_key) + _up(a_q + a_s)) + _up(_up(a_p + a_z) + a_r)))
                if lvl == 'xm':
                    tot_x = float(_up(tot_x + tot))
                else:
                    tot_y = float(_up(tot_y + tot))
                    for k, v in (('val', a_val), ('key', a_key), ('qry', a_q), ('scores', a_s), ('rows', a_p), ('blend', a_z), ('Rz', a_r)):
                        src[k] = max(src[k], v)
        sw = _up(acc['s']['a'][t] + acc['s']['xm'][t])
        w_x = float(_rown(sw))
        if Lam is None:
            w_y = w_x
        else:
            w_y = min(float(_up(nIM[t] * w_x)), float(_up(_up(float(_rown(aL @ sw)) * (1 + RV._gam(D + 2))) + _up(eMt * w_x))))
        src['write'] = max(src['write'], w_y)
        at_x[t] = float(_up(_up(tot_x + float(np.sum(SM['xm'][:, t]))) + w_x))
        smy = float(np.sum(SM['y'][:, t])) if Lam is not None or net.parallel else math.inf
        if 'll6-lambda' in _DROP:
            smy = float(np.sum(SM['xm'][:, t]))
        at_y[t] = float(_up(_up(tot_y + smy) + w_y))
    return (at_x, at_y, src)

def block_account_llama(net, l, r, q, tabs, dx, sem_native, beN, gelu_C, planted=0.0, real=None, mlp=None, rx=None):
    """RV's `block_account` (RX on), then LL1-LL6 as minima at the points RV's chain consumes them: psi_l (the block
    output's injection), the norm-reads' remainders and the SwiGLU half's joint norms in the pairing data. The signature
    is `reverse.block_account`'s (lane RV3), so `reverse.deviation` calls it: rx["mlp"] is the SwiGLU half's keep
    (`reverse.mlp_realized(..., swiglu=True)`), rx["grams"] the Gram keeps, rx["positions"] the positions read."""
    rxd = rx
    sw = rxd['mlp'] if net.act == 'swiglu' else None
    grams, positions = (rxd['grams'], rxd['positions'])
    acc = RV.block_account(net, l, r, q, tabs, dx, sem_native, beN, gelu_C, planted, real=real, mlp=mlp, rx=rxd)
    T, D = r['x'].shape
    nK, nIM = mlp
    Rh1_rv = acc['rem']['qkv']
    Rh1 = np.minimum(Rh1_rv, RV._norm_rem(net, q['rho1'], r['rho1'], r['z1'], r['x'], dx))
    acc['rem']['qkv'] = Rh1
    in2 = r['x'] if net.parallel else r['xm']
    din = acc['d']['x'] if net.parallel else acc['d']['xm']
    Rh2 = np.minimum(acc['rem']['pre'], RV._norm_rem(net, q['rho2'], r['rho2'], r['z2'], in2, din))
    acc['rem']['pre'] = Rh2
    at_x, at_y, src = attn_realized(net, l, r, q, acc, tabs, rxd.get('mlp') or {}, nIM, Rh1, positions)
    psixm_rx = _up(acc['rx']['psixm0'] + acc['rx']['SM']['xm'].sum(0))
    psin = np.zeros(T) if net.parallel else np.minimum(psixm_rx, at_x)
    sy = _rown(acc['s']['y'])
    tr = {'ll_attn_y': float(np.max(np.where(np.isfinite(at_y), at_y, -np.inf))) if np.any(np.isfinite(at_y)) else math.inf, 'll_src': src}
    if net.act == 'swiglu' and sw is not None and sw['K']:
        facs = {}
        for t in sw['K']:
            facs[t] = []
            for gk in grams:
                if net.parallel:
                    facs[t].append((RV.gram_factor(gk['Ctt'][t], 0.0), gk['S'], 0.0, 0.0))
                else:
                    facs[t].append((RV.gram_factor(gk['Gxm'][t], gk['eGxm'][t]), gk['S'], gk['dglob'], gk['Exm'][t]))
        own, Qg, Qu, Qsg, S2m, otr = own_swiglu(net, l, r, q, acc, sw, facs, psin, Rh2, gelu_C)
        tr.update({f'll_{k}': v for k, v in otr.items()})
        S2, rad_d, dpre = acc['rem']['sg']
        fin = np.isfinite(Qg)
        acc['rem']['sg'] = (np.where(fin, np.minimum(S2, S2m), S2), rad_d, np.where(fin, np.minimum(dpre, Qg), dpre))
        dsg, dpre2 = acc['rem']['act']
        if 'swiglu-cross' in _DROP:
            acc['rem']['act'] = (np.zeros_like(dsg), np.zeros_like(dpre2))
        else:
            acc['rem']['act'] = (np.where(fin, np.minimum(dsg, Qsg), dsg), np.where(fin, np.minimum(dpre2, Qu), dpre2))
        acc['d']['pre'] = np.where(fin, np.minimum(acc['d']['pre'], _up(np.sqrt(_up(Qg * Qg + Qu * Qu)))), acc['d']['pre'])
    else:
        own = acc['rx']['own_y']
    psiy = _up(_up(at_y + own) + sy)
    if 'swiglu-cross' in _DROP:
        acc['psi'] = np.where(np.isfinite(psiy), psiy, acc['psi'])
    else:
        acc['psi'] = np.minimum(acc['psi'], psiy)
    fin = lambda v: float(np.max(np.where(np.isfinite(v), v, -np.inf))) if np.any(np.isfinite(v)) else math.inf
    tr.update({'ll_own_y': fin(own), 'll_psi_y': fin(psiy), 'rx_psi_y': fin(acc['rx']['psi_y_rx']), 'rv_psi_y': fin(acc['rx']['psi_y_rv']), 'rx_attn_y_': fin(acc['rx']['attn_y']), 'rx_own_y_': fin(acc['rx']['own_y']), 'psi_final': fin(acc['psi']), 'R_norm1_rv': fin(Rh1_rv), 'R_norm1_ll': fin(Rh1), 'd_in': float(np.max(dx))})
    acc['trace'].update(tr)
    return acc

def _kind(native, rv3=frozenset()):
    k = 'reverse-decision-bound-llama' + ('-iii' if rv3 else '')
    return k if native is None else 'native-' + k

def certify_reverse_llama(P, ids=None, X0=None, read_pos=None, native=None, top=None, report: int=8, ball=0.0, log=None, max_tier2: int=64, planted: float=0.0, rv3=frozenset()):
    """THE REVERSE BOUND WITH THE LL FACTORS at the point `ids` (or the declared residual X0), read at `read_pos`: F_R
    (`native=None`) or every member of N. RV's `certify_reverse(rx=LL_FACTORS)` with `block_account_llama`,
    `reverse.NetLean` and SD's JVP chunk; the readout tiers (RV6) and the adjoint (RV2) are RV's, unchanged. Returns RV's
    result dict. `rv3` (lane RV3): a subset of `reverse.RV3_FACTORS` added (kinds `*-llama-iii`). Any d_h: the score
    scale's ingredient term is carried by `reverse.block_account` (RV3-1)."""
    rv3 = frozenset(rv3)
    if not rv3 <= RV.RV3_FACTORS:
        raise ValueError(f'RV3 factors: a subset of {sorted(RV.RV3_FACTORS)}, not {sorted(rv3)}')
    notes = "; LL1-LL6 (`recovered/reverse_llama.py`): the norm-reads' exact remainder, the SwiGLU half's product and SiLU remainders joined over the deviation set and carried by realized maps, the attention half's injections carried by realized maps; each the minimum with RX's bound of the same quantity; PREMISE (Z0) ASSUMED, NOT CHECKED for the realized-map products"
    return RV.certify_reverse(P, ids=ids, X0=X0, read_pos=read_pos, native=native, top=top, report=report, ball=ball, log=log, max_tier2=max_tier2, planted=planted, rx=LL_FACTORS | rv3, block_account=block_account_llama, net_cls=RV.NetLean, chunk=JVP_CHUNK, kind=_kind(native, rv3), notes_extra=notes)
