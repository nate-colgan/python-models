"""
RTE trim of a min_capex optimum (objective.mode 'min_capex', thermal/optimize.py).

The optimizer searches at screening settings, and stops on a capex stall, so its best design can land a
few tenths of a point above the RTE target, and screening and detailed settings differ by ~0.1 point
of RTE (2026-11-25 fidelity study). This step brings the optimum to RTE in [rte_target, rte_target +
rte_tol] at DETAILED settings:

  1. the optimizer's best, at detailed settings (the verify step's result when given)
  2. is the target limiting the design? Yes if the run logged cheaper designs whose only violation was
     the RTE floor. If not, the cheapest design already beats the target: kept as it is (status
     'not limiting'; the flat part of a capex vs RTE curve).
  3. if the target is limiting and the detailed RTE is outside the band: a line search at detailed
     settings between the best and a partner design, the nearest (searched variables, normalized) of
       - the cheaper designs that missed only the RTE target, when the best is above the band;
       - the designs at least 2 x rte_tol above the target, when the best is below it at detailed settings.
     Round 1: n_line points along the line in parallel; round 2: n_line points between the two adjacent
     points that bracket the target. Integer variables are rounded; the layout pattern is the evaluation's.
  4. the result is the cheapest design feasible at detailed settings (RTE >= target) of everything
     evaluated: status 'in band' if its RTE is within the band; 'cheaper above band' if a design above
     the band was cheaper than every design in it (the target is not limiting there); 'not reached'
     if no design in the band was found (the RTE steps with the stick count, e.g.).

Every detailed evaluation is written to <log_dir>/trim.jsonl.
"""
import json
import os
import time

import numpy as np


def _eval_one(args):
    """One detailed evaluation (module level: runs in a worker process)."""
    import warnings
    warnings.simplefilter('ignore')
    from . import optimize as O
    design, base_cfg, opt, fidelity = args
    try:
        return O.evaluate(design, base_cfg, opt, fidelity=fidelity)
    except Exception as e:                                       # noqa: BLE001
        return dict(design=design, error=f"{type(e).__name__}: {e}", feasible=False)


def _eval_many(designs, base_cfg, opt, fidelity, workers):
    """Detailed evaluations of several designs in parallel (one thread per worker process)."""
    import multiprocessing as mp
    if not designs:
        return []
    env = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    for k in env:
        os.environ[k] = '1'
    try:
        n = max(1, min(int(workers or 1), len(designs)))
        if n == 1:
            return [_eval_one((d, base_cfg, opt, fidelity)) for d in designs]
        with mp.get_context('spawn').Pool(n) as pool:
            return pool.map(_eval_one, [(d, base_cfg, opt, fidelity) for d in designs])
    finally:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _ok(r, target):
    return bool(r.get('feasible')) and r.get('RTE') is not None and r['RTE'] >= target


def _nearest(x0, rows, opt):
    """The row nearest to x0 (searched variables, normalized to the bounds)."""
    from . import optimize as O
    u0 = O._unit(x0, opt)
    best, dmin = None, np.inf
    for r in rows:
        try:
            d = float(np.linalg.norm(O._unit(O.encode(r['design'], opt), opt) - u0))
        except (KeyError, TypeError, ValueError):
            continue
        if 0 < d < dmin:
            best, dmin = r, d
    return best, dmin


def _line(x0, x1, ts, opt):
    """Designs along x0 -> x1 at fractions ts (integer variables rounded)."""
    from . import optimize as O
    integ = O.var_integrality(opt)
    out = []
    for t in ts:
        x = x0 + t * (x1 - x0)
        x[integ] = np.round(x[integ])
        out.append(O.decode(x, opt))
    return out


def trim(rows, best_row, base_cfg, opt, log_dir=None, fidelity=None, workers=8, n_line=10, best_det=None, say=print):
    """RTE trim (module docstring). rows: the run's log; best_row: its best design (screening); best_det:
    best_row already evaluated at detailed settings (else evaluated here). -> dict(status, target, tol,
    row (the chosen design's detailed result, with x / x_names / trim fields), best_det, partner,
    points [dict(t, round, RTE, capex_total, feasible)], n_evals, wall_min)."""
    from . import optimize as O
    t0 = time.perf_counter()
    fidelity = fidelity or O.DETAILED
    target = O.rte_floor(opt)
    tol = float((opt.get('objective') or {}).get('rte_tol') or 0.001)
    hi_band = target + tol
    log_path = os.path.join(log_dir, 'trim.jsonl') if log_dir else None

    def keep(res, tag):
        if log_path:
            with open(log_path, 'a') as fh:
                fh.write(json.dumps(O._jsonable(dict(res, trim_tag=tag))) + '\n')

    if best_det is None:
        best_det = _eval_many([best_row['design']], base_cfg, opt, fidelity, 1)[0]
    keep(best_det, 'best')
    evaluated = [best_det]
    x_best = O.encode(best_row['design'], opt)
    rte_b = best_det.get('RTE')
    say(f"RTE trim: target {target * 100:.2f}% (+{tol * 100:.2f}), the optimizer's best at detailed settings "
        f"RTE {rte_b * 100 if rte_b is not None else float('nan'):.2f}%, capex "
        f"${(best_det.get('capex_total') or float('nan')) / 1e6:,.2f}M" + ('' if best_det.get('feasible') else
                                                                        f" (infeasible: {best_det.get('violations')})"))
    cheaper_rte_only = [r for r in rows if 'capex_total' in r and set(r.get('violations') or {}) == {'rte'}
                        and r['capex_total'] < best_row['capex_total']]
    limiting = bool(cheaper_rte_only)
    out = dict(target=target, tol=tol, limiting=limiting, best_det=best_det, partner=None, points=[])

    def finish(status, row):
        row = dict(row, x=[float(v) for v in O.encode(row['design'], opt)],
                   x_names=[v[0] for v in O.design_vars(opt)], trim_status=status, trim_target=target, trim_tol=tol,
                   fidelity='detailed')
        out.update(status=status, row=row, n_evals=len(evaluated), wall_min=(time.perf_counter() - t0) / 60)
        say(f"RTE trim: {status}: RTE {row['RTE'] * 100:.2f}%, capex + O&M opex ${row['capex_total'] / 1e6:,.2f}M "
            f"({len(evaluated)} detailed evaluations, {out['wall_min']:.1f} min)")
        return out

    in_band = _ok(best_det, target) and best_det['RTE'] <= hi_band
    if in_band:
        return finish('in band', best_det)
    if _ok(best_det, target) and not limiting:
        return finish('not limiting', best_det)
    # partner for the line search
    if rte_b is not None and rte_b > hi_band:
        partner, dist = _nearest(x_best, cheaper_rte_only, opt)
    else:
        above = [r for r in rows if r.get('feasible') and r.get('RTE') is not None and r['RTE'] >= target + 2 * tol]
        partner, dist = _nearest(x_best, above, opt)
    if partner is None:
        if _ok(best_det, target):
            return finish('not reached', best_det)
        out.update(status='failed', row=None, n_evals=len(evaluated), wall_min=(time.perf_counter() - t0) / 60)
        say("RTE trim: failed: the best is below the target at detailed settings and no design to search towards")
        return out
    out['partner'] = dict(RTE=partner.get('RTE'), capex_total=partner.get('capex_total'), dist=dist)
    x_p = O.encode(partner['design'], opt)
    say(f"RTE trim: line search towards a design at RTE {partner['RTE'] * 100:.2f}% (screening), capex "
        f"${partner['capex_total'] / 1e6:,.2f}M, distance {dist:.3f}")

    def run_round(ts, rnd):
        res = _eval_many(_line(x_best, x_p, ts, opt), base_cfg, opt, fidelity, workers)
        for t, r in zip(ts, res):
            r['trim_t'] = float(t)
            keep(r, f"round {rnd}")
            evaluated.append(r)
            out['points'].append(dict(t=float(t), round=rnd, RTE=r.get('RTE'), capex_total=r.get('capex_total'),
                                      feasible=bool(r.get('feasible')), violations=r.get('violations')))
        return res

    ts1 = np.linspace(0.0, 1.0, n_line + 1)[1:]
    r1 = run_round(ts1, 1)
    if not any(_ok(r, target) and r['RTE'] <= hi_band for r in r1):
        # the adjacent pair (incl. t = 0) that brackets the target
        pts = [(0.0, best_det)] + list(zip(ts1, r1))
        pair = None
        for (ta, ra), (tb, rb) in zip(pts[:-1], pts[1:]):
            a, b = ra.get('RTE'), rb.get('RTE')
            if a is not None and b is not None and (a - target) * (b - target) <= 0:
                pair = (ta, tb)
                break
        if pair:
            run_round(np.linspace(pair[0], pair[1], n_line + 2)[1:-1], 2)
    ok = [r for r in evaluated if _ok(r, target)]
    if not ok:
        out.update(status='failed', row=None, n_evals=len(evaluated), wall_min=(time.perf_counter() - t0) / 60)
        say("RTE trim: failed: no design at or above the target at detailed settings")
        return out
    band = [r for r in ok if r['RTE'] <= hi_band]
    cheapest = min(ok, key=lambda r: r['capex_total'])
    if band and cheapest in band:
        return finish('in band', cheapest)
    if band:
        b = min(band, key=lambda r: r['capex_total'])
        out['in_band_alternative'] = dict(RTE=b['RTE'], capex_total=b['capex_total'])
        return finish('cheaper above band', cheapest)
    return finish('not reached', cheapest)
