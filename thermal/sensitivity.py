"""Sensitivity study runner driven by the assumptions workbook (Nate, 2026-12-25; spec:
sensitivity study/SENSITIVITY_RUNNER_SPEC.md).

The workbook (Tinless_model_assumptions v6.xlsx) is the single source of the study:
  sheet 'Sensitivity targets'  the tests table (one row per parameter; rows with the same ID change together:
                               Bear / Medium (baseline) / Bull values, Method, Include, Model key, To model units,
                               Lead table), the design-variable table and the budget block
  sheet 'Runner settings'      the baseline case, optimizer settings, quick pass, budget and output folder
Columns are found by their header text, so columns can be added. The input workbook is never written; results go
into a copy in the study's output folder.

What it does, in this order of priority (each optimizer run is one batch case, thermal/batch.py):
  1. baseline     the Medium inputs optimized unseeded (or a finished run given as baseline_run / found by reuse)
  2. quick pass   every included test at Bear and Bull re-evaluated on the baseline optimum and its best saved
                  alternatives (no optimizer), design-variable slices, and the binding check of the limits
  3. null         the Medium inputs re-optimized seeded from the baseline (the reference of every re-optimized change)
  4. reopt        'Re-optimize' and 'Re-price + confirm' tests at Bear and Bull, 'Pinned re-optimize' design tests,
                  largest quick-pass change first
  5. binding      'Check if binding' values that matter (a tighter limit the optimum breaks, a looser one that is active)
  6. all-bear / all-bull, 7. interaction corners, 8. confirm runs of the largest quick-only changes,
  9. second seed (the baseline unseeded with seed 1: optimizer noise), 10. fill (spare hours)
An item that would end past budget_h x (1 - margin) is skipped. State in the output folder: plan.json,
results.json (written after every item), sensitivity.log, medium_vs_code.txt, the results workbook, summary.md.

Model keys (column 'Model key'):
  opt:<dotted path>       optimizer input (case overrides, after the cost scenario)
  yaml:<dotted path>      input-file setting (opt['yaml_overrides']); integer list indices and * allowed
  prop:<name>             material property override (opt['properties']: storage_rho, storage_cp, storage_k,
                          thermax_k_mult)
  lead:<dotted path>      lead-table input (heater_leads.LEAD_DEFAULTS; e.g. materials.tungsten.cost_per_m3)
  table:ss_R_sub          the 2J_SS cell table's back-reflector R_sub (a regenerated table, cached in data/)
  scale:<key>;<key>;...   one multiplier x on each listed key's effective baseline value
  design:<name>           design variable (design table)
'To model units' is an expression in x (the sheet value), e.g. x*1e6, x+273.15, 35/x (numbers, x, + - * / ** and
parentheses only).

CLI:
  python -m thermal.sensitivity "docs/Tinless_model_assumptions v6.xlsx" --dry-run
  python -m thermal.sensitivity "docs/Tinless_model_assumptions v6.xlsx" --yes
  python -m thermal.sensitivity --resume opt_runs/sensitivity_20261226_0900
  options: --inputs <file or run folder> (in place of the sheet's inputs_file), --out <folder>, --tiny (a short
  end-to-end check: maxiter 3, popsize 3, quick_designs 1, tests 2 and 7 only, no corners or controls)
From a notebook: launch(workbook) starts it as a separate process; status(out_dir), stop(out_dir).
"""
import ast
import copy
import json
import operator
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

TESTS_SHEET = 'Sensitivity targets'
SETTINGS_SHEET = 'Runner settings'
REL_TOL = 1e-4                       # Medium vs code: relative tolerance (2973.15 K vs 2973 K counts as equal)
QUICK_METHODS = ('Re-price', 'Quick re-run')
REOPT_METHODS = ('Re-optimize', 'Re-price + confirm')
BINDING_METHOD = 'Check if binding'
NO_TEST_METHODS = ('Not in this study', 'From the run log', 'Not varied')
PROP_DEFAULTS = {'storage_rho': 1450.0, 'storage_cp': 2000.0, 'storage_k': 20.0, 'thermax_k_mult': 1.0}

# Runner settings defaults (the sheet's values win)
SETTINGS_DEFAULTS = dict(
    scenario='NOAK', elec_price=25.0, P_rated_MW=25.0, duration_hr=50.0, charge_hr=50.0, cycle_hr=168.0,
    deposition='all', storage='carbon_block', layout='all', inputs_file='opt_runs/sensitivity_inputs.json',
    baseline_run=None, workers=32, popsize=10, maxiter=40, stall_gens=12, stall_tol=0.0025, min_gen=20,
    seed_frac=0.3, quick_designs=10, quick_fidelity='screening', binding_tol=0.01, budget_h=168.0, margin=0.1,
    hours_seeded_run=1.75, hours_baseline=4.0, hours_lead_table=0.6, hours_cell_table=0.3, interaction_pairs=2,
    confirm_rows=4, null_case=True, second_seed=True, fill_spare=True, out_dir='opt_runs/sensitivity_<date>',
)
# batch settings of the test cases (the baseline keeps the batch's full set)
LIGHT_STEPS = dict(run_cycle=False, run_lead_detail=False, run_2D_thermal_distribution=False, n_verify=1,
                   batch_report=False, seed_previous=False, reuse_runs=True)
# the limits of 'Check if binding' rows: model key -> (record field, 'max' | 'min' limit, record units -> model units)
BINDING = {
    'opt:geometry.T_cap_C': ('T_max_C', 'max', 1.0),
    'opt:geometry.T_min_floor_C': ('T_min_C', 'min', 1.0),
    'opt:geometry.min_wall': ('min_wall', 'min', 1.0),
    'yaml:tank.soil_allowable': ('foundation_kPa', 'max', 1e3),
    'opt:limits.H_tank_max': ('H_tank', 'max', 1.0),
    'opt:limits.D_tank_max': ('D_tank', 'max', 1.0),
}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _norm(s):
    return re.sub(r'\s+', ' ', str('' if s is None else s)).strip().lower()


def _num(v):
    """v as a float, or None (text, blank)."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).strip())
    except ValueError:
        return None


def _yes(v, default=False):
    if v is None or str(v).strip() == '':
        return default
    return str(v).strip().lower() in ('y', 'yes', 'true', '1')


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def unit_expr(expr, x):
    """Value of the 'To model units' expression at x: numbers, x, + - * / ** and parentheses only (blank = x)."""
    if expr is None or str(expr).strip() == '':
        return x
    tree = ast.parse(str(expr).strip(), mode='eval')

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id == 'x':
            return float(x)
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        raise ValueError(f"unit expression {expr!r}: only numbers, x, + - * / ** and parentheses are allowed")
    return ev(tree)


def _close(a, b, tol=REL_TOL):
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-12)


def _fmt(v):
    if isinstance(v, (list, tuple)):
        return '[' + ', '.join(_fmt(x) for x in v) + ']'
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def _atomic_json(path, data):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(data, fh, indent=1, default=str)
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# workbook
# --------------------------------------------------------------------------
def _find_col(header, *tests):
    """Column index (1-based) of the first header cell for which every test (a lower-case text that must
    appear, or a callable) holds; None if none."""
    for c, h in header.items():
        n = _norm(h)
        if n and all((t(n) if callable(t) else t in n) for t in tests):
            return c
    return None


TEST_COLS = {
    'id': (lambda n: n == 'id',), 'test': (lambda n: n == 'test',), 'parameter': ('parameter',),
    'sheet': (lambda n: n == 'sheet',), 'current': ('current',), 'bear': (lambda n: n == 'bear',),
    'medium': (lambda n: n.startswith('medium'),), 'bull': (lambda n: n == 'bull',), 'units': (lambda n: n == 'units',),
    'method': (lambda n: n == 'method',), 'include': (lambda n: n.startswith('include'),),
    'range_basis': ('range basis',), 'notes': (lambda n: n == 'notes',),
    'dcost_bear': ('cost', 'bear'), 'dcost_bull': ('cost', 'bull'), 'drte_bear': ('rte', 'bear'),
    'drte_bull': ('rte', 'bull'), 'key': ('model key',), 'to_units': ('to model units',),
    'lead_table': (lambda n: n == 'lead table',),
}
DESIGN_COLS = {
    'id': (lambda n: n == 'id',), 'variable': (lambda n: n == 'variable',), 'code': ('code name',),
    'lower': ('lower bound',), 'upper': ('upper bound',), 'low': ('low test',), 'optimum': ('optimum',),
    'high': ('high test',), 'units': (lambda n: n == 'units',), 'method': (lambda n: n == 'method',),
    'include': (lambda n: n.startswith('include'),), 'step': ('step',), 'notes': (lambda n: n == 'notes',),
    'dcost_low': ('cost', 'low'), 'dcost_high': ('cost', 'high'), 'drte_low': ('rte', 'low'),
    'drte_high': ('rte', 'high'), 'key': ('model key',),
}


def _header(ws, r):
    return {c: ws.cell(r, c).value for c in range(1, ws.max_column + 1) if ws.cell(r, c).value is not None}


def _cols(header, spec):
    return {k: _find_col(header, *t) for k, t in spec.items()}


def read_workbook(path):
    """The study as the workbook gives it: dict(path, tests (list of row dicts, in sheet order), not_in_study (rows
    without an ID), design (rows), budget {label: value}, settings (Runner settings on SETTINGS_DEFAULTS),
    cols / design_cols (column indices), header_row / design_header_row)."""
    import openpyxl
    wbv = openpyxl.load_workbook(path, data_only=True)
    wbf = openpyxl.load_workbook(path, data_only=False)
    ws, wf = wbv[TESTS_SHEET], wbf[TESTS_SHEET]
    hr = dr = None
    for r in range(1, ws.max_row + 1):
        h = _header(ws, r)
        norms = [_norm(v) for v in h.values()]
        if norms and _norm(ws.cell(r, 1).value) == 'id':
            if any('code name' in n for n in norms):
                dr = dr or r
            elif any('model key' in n for n in norms) and hr is None:
                hr = r
    if hr is None:
        raise ValueError(f"{path}: no tests header row (ID ... Model key) on sheet {TESTS_SHEET!r}")
    cols = _cols(_header(ws, hr), TEST_COLS)
    for k in ('id', 'bear', 'medium', 'bull', 'method', 'include', 'key'):
        if cols[k] is None:
            raise ValueError(f"{path}: tests table has no column for {k!r}")

    def val(r, k, sheet=ws):
        c = cols[k]
        return sheet.cell(r, c).value if c else None

    tests, nis, section, in_nis = [], [], None, False
    last_id = None
    for r in range(hr + 1, (dr or ws.max_row + 1)):
        a = ws.cell(r, 1).value
        if a is not None and _norm(a).startswith('design variables'):
            break
        others = [ws.cell(r, c).value for c in range(2, ws.max_column + 1)]
        if a is not None and not isinstance(a, (int, float)) and all(v is None for v in others):
            section = str(a).strip()                 # a section row: text in A only
            in_nis = _norm(a).startswith('not in this study')
            continue
        if all(v is None for v in [a] + others):
            continue
        row = dict(row=r, section=section, **{k: val(r, k) for k in cols if cols[k]})
        row['method'] = str(row.get('method') or '').strip()
        row['include'] = _yes(row.get('include'))
        row['key'] = str(row['key']).strip() if row.get('key') else None
        row['lead_table'] = str(row.get('lead_table') or 'baseline').strip().lower()
        if in_nis or row.get('id') is None:
            nis.append(row)
            continue
        row['id'] = int(row['id']) if _num(row['id']) is not None else str(row['id'])
        row['first'] = row['id'] != last_id
        last_id = row['id']
        tests.append(row)

    design, dcols = [], {}
    if dr:
        dcols = _cols(_header(ws, dr), DESIGN_COLS)
        for r in range(dr + 1, ws.max_row + 1):
            a = ws.cell(r, 1).value
            if a is None or not str(a).strip().upper().startswith('D'):
                if a is None and ws.cell(r, 2).value is not None:
                    break                            # the budget block
                continue
            row = dict(row=r)
            for k, c in dcols.items():
                if c:
                    row[k] = ws.cell(r, c).value
                    if k in ('low', 'high'):          # typed numbers win over the sheet's formulas
                        fv = wf.cell(r, c).value
                        row[k + '_typed'] = not (isinstance(fv, str) and fv.startswith('='))
            row['method'] = str(row.get('method') or '').strip()
            row['include'] = _yes(row.get('include'))
            row['key'] = str(row['key']).strip() if row.get('key') else None
            design.append(row)

    budget = {}
    for r in range((dr or hr) + 1, ws.max_row + 1):
        b, c = ws.cell(r, 2).value, ws.cell(r, 3).value
        if isinstance(b, str) and _num(c) is not None and ws.cell(r, 1).value is None:
            budget[b.strip()] = _num(c)

    settings = dict(SETTINGS_DEFAULTS)
    if SETTINGS_SHEET in wbv.sheetnames:
        ss = wbv[SETTINGS_SHEET]
        hdr = None
        for r in range(1, ss.max_row + 1):
            if _norm(ss.cell(r, 1).value) == 'setting':
                hdr = r
                break
        hdr_cols = _cols(_header(ss, hdr or 1), {'setting': (lambda n: n == 'setting',), 'value': (lambda n: n == 'value',)})
        cs, cv = hdr_cols['setting'] or 1, hdr_cols['value'] or 2
        for r in range((hdr or 1) + 1, ss.max_row + 1):
            k, v = ss.cell(r, cs).value, ss.cell(r, cv).value
            if not isinstance(k, str) or not k.strip():
                continue
            k = k.strip()
            if k not in SETTINGS_DEFAULTS:
                continue                             # a section row or an unknown setting
            d = SETTINGS_DEFAULTS[k]
            if isinstance(d, bool):
                settings[k] = _yes(v, d)
            elif isinstance(d, (int, float)) and not isinstance(d, bool):
                settings[k] = d if _num(v) is None else (int(_num(v)) if isinstance(d, int) else _num(v))
            else:
                settings[k] = None if v is None or str(v).strip() == '' else str(v).strip()
    return dict(path=path, tests=tests, not_in_study=nis, design=design, budget=budget, settings=settings,
                cols=cols, design_cols=dcols, header_row=hr, design_header_row=dr)


def tests_by_id(wb, included_only=True):
    """{ID: [rows]} in sheet order."""
    out = {}
    for r in wb['tests']:
        out.setdefault(r['id'], []).append(r)
    if included_only:
        out = {k: v for k, v in out.items() if v[0]['include']}
    return out


def budget_value(wb, *words, default=None):
    """A budget-block value by the words in its label (lower case), e.g. budget_value(wb, 'binding')."""
    for lab, v in wb['budget'].items():
        n = _norm(lab)
        if all(w in n for w in words):
            return v
    return default


# --------------------------------------------------------------------------
# inputs and model keys
# --------------------------------------------------------------------------
def load_inputs(path):
    """dict(base_cfg, opt_inputs, lead_inputs, lead_table) from the runner's inputs file (written by the optimizer
    notebook's [opt_batch] cell), a batch_*_inputs.json, or a run folder (its report_inputs.json: base_yaml and
    opt_inputs; lead inputs and table settings left at the code defaults)."""
    if os.path.isdir(path):
        with open(os.path.join(path, 'report_inputs.json')) as fh:
            ri = json.load(fh)
        cfg = ri.get('base_yaml')
        if not isinstance(cfg, dict):
            import yaml
            with open(cfg or 'tinless_optim_input.yaml') as fh:
                cfg = yaml.safe_load(fh)
        return dict(base_cfg=cfg, opt_inputs=ri['opt_inputs'], lead_inputs=ri.get('lead_inputs') or {},
                    lead_table=ri.get('lead_table_settings') or {}, source=f"run folder {path}")
    with open(path) as fh:
        d = json.load(fh)
    return dict(base_cfg=d['base_cfg'], opt_inputs=d['opt_inputs'], lead_inputs=d.get('lead_inputs') or {},
                lead_table=d.get('lead_table') or {}, source=path)


def parse_key(key):
    """'scale:a;b' -> ('scale', ['a', 'b']); 'opt:x.y' -> ('opt', 'x.y')."""
    pre, _, rest = str(key).partition(':')
    pre = pre.strip().lower()
    if pre == 'scale':
        return 'scale', [k.strip() for k in rest.split(';') if k.strip()]
    if pre not in ('opt', 'yaml', 'prop', 'lead', 'table', 'design'):
        raise ValueError(f"model key {key!r}: unknown prefix {pre!r}")
    return pre, rest.strip()


def _parts(path):
    return [int(p) if re.fullmatch(r'-?\d+', p) else p for p in str(path).split('.')]


def get_path(d, path):
    """Value at a dotted path (integer list indices; '*' = every item -> a list); None if absent."""
    parts = _parts(path) if isinstance(path, str) else list(path)

    def walk(x, ps):
        if not ps:
            return x
        p, rest = ps[0], ps[1:]
        if p == '*':
            return [walk(v, rest) for v in (x or [])]
        if isinstance(x, list) and isinstance(p, int):
            return walk(x[p], rest) if -len(x) <= p < len(x) else None
        if isinstance(x, dict):
            return walk(x.get(p), rest) if p in x else None
        return None
    return walk(d, parts)


def set_path(d, path, value):
    """Set a dotted path in place (dicts made as needed; '*' = every list item)."""
    parts = _parts(path) if isinstance(path, str) else list(path)

    def walk(x, ps):
        p, rest = ps[0], ps[1:]
        if p == '*':
            for i in range(len(x)):
                if rest:
                    walk(x[i], rest)
                else:
                    x[i] = copy.deepcopy(value)
            return
        if not rest:
            x[p] = copy.deepcopy(value)
            return
        if isinstance(x, dict) and (p not in x or x[p] is None):
            x[p] = {}
        walk(x[p], rest)
    walk(d, parts)


def _nest(path, value):
    out = {}
    cur = out
    ps = str(path).split('.')
    for p in ps[:-1]:
        cur = cur.setdefault(p, {})
    cur[ps[-1]] = value
    return out


def yaml_overrides(base_cfg, changes):
    """opt['yaml_overrides'] for {dotted path: value} on base_cfg: a dict path as a nested dict; a path through a
    list as the whole list (from base_cfg, with the items set), since lists replace on merge."""
    from . import optimize as O
    cfg = copy.deepcopy(base_cfg)
    for p, v in changes.items():
        set_path(cfg, p, v)
    out = {}
    for p in changes:
        ps = _parts(p)
        cut = next((i for i, q in enumerate(ps) if isinstance(q, int) or q == '*'), None)
        top = ps if cut is None else ps[:cut]           # the dict path down to the first list
        if cut is not None and cut == 0:
            raise ValueError(f"yaml path {p!r} starts with a list index")
        out = O.merge(out, _nest('.'.join(str(q) for q in top), copy.deepcopy(get_path(cfg, top))))
    return out


class Context:
    """The baseline case as the code gives it (before the Medium values): effective values of every key."""

    def __init__(self, inputs, settings):
        from . import optimize as O
        from . import batch as B
        self.inputs, self.st = inputs, settings
        self.base_cfg, self.opt_inputs = inputs['base_cfg'], inputs['opt_inputs']
        self.lead_inputs, self.lead_table = inputs.get('lead_inputs') or {}, inputs.get('lead_table') or {}
        self.P = float(settings['P_rated_MW']) * 1e6
        self.opt0 = O.build_opt(B.case_inputs(self.opt_inputs, settings['scenario'], settings['elec_price'], self.P,
                                              None, self.setup({})))

    def setup(self, overrides, fix=None, tag=None):
        """The batch setup keys of a case."""
        s = {k: self.st[k] for k in ('cycle_hr', 'charge_hr', 'duration_hr', 'deposition', 'storage')}
        ov = dict(overrides or {})
        if self.st.get('layout'):
            ov = dict(ov, layout=dict(ov.get('layout') or {}, pattern=self.st['layout']))
        s['overrides'] = ov
        if fix:
            s['fix'] = fix
        if tag:
            s['tag'] = tag
        return s

    def effective(self, key):
        """The code's value of a (non-scale) model key for the baseline case."""
        from . import optimize as O
        from . import heater_leads as HL
        from . import tank as T
        pre, path = parse_key(key)
        if pre == 'opt':
            if path == 'heater.type':
                return O.heater_type(self.opt0, self.base_cfg)
            v = get_path(self.opt0, path)
            if v is None and path.startswith('tank_costs.'):
                k = path.split('.', 1)[1]
                v = O._central((self.base_cfg.get('tank', {}).get('costs') or {}).get(k, T.TANK_DEFAULTS['costs'].get(k)))
            return v
        if pre == 'yaml':
            return get_path(self.base_cfg, path)
        if pre == 'prop':
            return PROP_DEFAULTS[path]
        if pre == 'lead':
            li = O.merge(HL.LEAD_DEFAULTS, self.lead_inputs)
            v = get_path(li, path)
            if v is None and path.startswith('materials.'):
                _, m, k = path.split('.', 2)
                v = HL.MATERIALS.get(m, {}).get(k)
            return v
        if pre == 'table':
            return cell_params(self.cell_case())['R_sub']
        raise ValueError(f"no effective value for {key!r}")

    def cell_case(self, opt=None):
        return ((opt or self.opt0).get('cells') or {}).get('case')


def row_value(row, which):
    """The model value of a row at 'bear' / 'medium' / 'bull': the sheet value through 'To model units' (text
    values as they are; None for a blank)."""
    v = row.get(which)
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    x = _num(v)
    if x is None:
        return str(v).strip()
    return unit_expr(row.get('to_units'), x)


def row_changes(ctx, row, which):
    """{model key: model value} of one row at bear / medium / bull ('scale:' expanded to its keys)."""
    if not row.get('key'):
        return {}
    v = row_value(row, which)
    if v is None:
        return {}
    pre, path = parse_key(row['key'])
    if pre == 'design':
        return {}
    if pre == 'scale':
        out = {}
        for k in path:
            e = ctx.effective(k)
            if e is None:
                raise ValueError(f"row {row['row']}: scale key {k} has no baseline value")
            out[k] = float(v) * float(e)
        return out
    return {row['key']: v}


def medium_vs_code(ctx, wb):
    """[dict(row, key, code, medium, changed)] for every keyed row (tests and Not in this study) and the Medium
    changes {key: value} the runner applies."""
    lines, changes = [], {}
    for row in wb['tests'] + wb['not_in_study']:
        if not row.get('key'):
            continue
        pre, path = parse_key(row['key'])
        if pre == 'design':
            continue
        mv = row_value(row, 'medium')
        if mv is None:
            continue
        if pre == 'scale':
            changed = not _close(float(mv), 1.0)
            lines.append(dict(row=row['row'], key=row['key'], code='x1', medium=f"x{_fmt(mv)}", changed=changed))
            if changed:
                changes.update(row_changes(ctx, row, 'medium'))
            continue
        try:
            code = ctx.effective(row['key'])
        except (KeyError, ValueError) as e:
            lines.append(dict(row=row['row'], key=row['key'], code=f"n/a ({e})", medium=mv, changed=False))
            continue
        if isinstance(code, list):
            same = all(_close(c, mv) for c in code)
        else:
            same = _close(code, mv)
        lines.append(dict(row=row['row'], key=row['key'], code=code, medium=mv, changed=not same))
        if not same:
            changes[row['key']] = mv
    return lines, changes


def medium_text(lines):
    out = ["Medium (baseline) values against the code's current inputs (relative tolerance "
           f"{REL_TOL:g}); 'CHANGED' = the runner applies the Medium value in every case:"]
    for ln in lines:
        out.append(f"  row {ln['row']:>3}  {ln['key']:<45s} code {_fmt(ln['code']):<22s} -> Medium "
                   f"{_fmt(ln['medium']):<22s}{'  CHANGED' if ln['changed'] else ''}")
    n = sum(ln['changed'] for ln in lines)
    out.append(f"{n} Medium value(s) differ from the code." if n else "Every Medium value matches the code.")
    return '\n'.join(out)


# --------------------------------------------------------------------------
# a case from model changes
# --------------------------------------------------------------------------
def cell_params(case):
    """The 2J_SS parameter file of a cell case: dict (with '_file')."""
    from . import ss_tandem as SS
    f = SS.PARAMS_FILE_BEAR if str(case or '').lower() == '2j_ss_bear' else SS.PARAMS_FILE
    with open(f) as fh:
        d = json.load(fh)
    d['_file'] = f
    return d


def cell_table(case, R_sub, say=print, dry=False):
    """A 2J_SS table with R_sub changed (tools/generate_ss_tandem_table.py), cached in data/ by (case, R_sub):
    data/ss_tandem_2J[_bear]_Rsub<R_sub>.npz (+ its _design.csv). -> path"""
    from . import ss_tandem as SS
    bear = str(case or '').lower() == '2j_ss_bear'
    out = os.path.join(os.path.dirname(SS.TABLE_FILE), f"ss_tandem_2J{'_bear' if bear else ''}_Rsub{float(R_sub):g}.npz")
    if dry or (os.path.exists(out) and os.path.exists(os.path.splitext(out)[0] + '_design.csv')):
        return out
    p = cell_params(case)
    src = p.pop('_file')
    p['R_sub'] = float(R_sub)
    p['note'] = (str(p.get('note') or '') + f" [sensitivity runner: {os.path.basename(src)} with R_sub {R_sub:g}]").strip()
    tmp = os.path.splitext(out)[0] + '_params.json'
    with open(tmp, 'w') as fh:
        json.dump(p, fh, indent=1)
    say(f"cell table: generating {out} (R_sub {R_sub:g}, from {os.path.basename(src)}) ...")
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join('tools', 'generate_ss_tandem_table.py'), '--params', tmp, '--out', out],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f"generate_ss_tandem_table failed ({r.returncode}): {(r.stdout + r.stderr)[-2000:]}")
    say(f"cell table: done in {(time.time() - t0) / 60:.1f} min")
    return out


def build_case(ctx, changes, dry=False, say=print):
    """{model key: value} -> dict(overrides (case overrides: opt paths, yaml_overrides, properties, cells.table),
    lead_inputs (the case's), rebuild_lead (a lead: key changed))."""
    from . import optimize as O
    ov, yml, props, lead = {}, {}, {}, {}
    for key, v in changes.items():
        pre, path = parse_key(key)
        if pre == 'opt':
            ov = O.merge(ov, _nest(path, v))
        elif pre == 'yaml':
            yml[path] = v
        elif pre == 'prop':
            if path not in PROP_DEFAULTS:
                raise ValueError(f"{key}: properties are {sorted(PROP_DEFAULTS)}")
            props[path] = float(v)
        elif pre == 'lead':
            lead = O.merge(lead, _nest(path, v))
        elif pre == 'table':
            if path != 'ss_R_sub':
                raise ValueError(f"{key}: only table:ss_R_sub is known")
            case = ((ov.get('cells') or {}).get('case')) or ctx.cell_case()
            ov = O.merge(ov, {'cells': {'table': cell_table(case, float(v), say=say, dry=dry)}})
        else:
            raise ValueError(f"{key}: not a case change")
    if yml:
        ov['yaml_overrides'] = yaml_overrides(ctx.base_cfg, yml)
    if props:
        ov['properties'] = props
    return dict(overrides=ov, lead_inputs=O.merge(ctx.lead_inputs, lead), rebuild_lead=bool(lead))


def case_opt(ctx, case, pattern=None, lead_table=None):
    """The optimizer inputs of a case as the batch builds them (+ a lead table file and a layout pattern)."""
    from . import optimize as O
    from . import batch as B
    opt = O.build_opt(B.case_inputs(ctx.opt_inputs, ctx.st['scenario'], ctx.st['elec_price'], ctx.P, None,
                                    ctx.setup(case['overrides'])))
    if lead_table:
        opt = O.merge(opt, {'leads': {'table': lead_table, 'n_per_heater': case['lead_inputs'].get('n_leads', 2)}})
    else:
        opt = O.merge(opt, {'leads': {'table': None}})
    if pattern:
        opt = O.merge(opt, {'layout': {'pattern': pattern}})
    return opt


# --------------------------------------------------------------------------
# baseline run: candidates, design rows, binding
# --------------------------------------------------------------------------
def baseline_optimum(run):
    from . import rte_curve as RC
    return RC.load_optimum(run)[2]


def candidates(run, opt, n):
    """The baseline optimum + the n best distinct feasible designs of its log (normalized design vectors equal to 3
    decimals = the same design) -> [record]."""
    from . import optimize as O
    best = baseline_optimum(run)
    rows = sorted((r for r in O.load_log(run) if r.get('feasible') and r.get('design')), key=O.obj_rank)
    out, seen = [best], set()

    def sig(r):
        try:
            return tuple(np.round(np.asarray(O.encode(r['design'], opt), float), 3))
        except Exception:                            # noqa: BLE001
            return tuple(sorted((k, round(float(v), 3)) for k, v in r['design'].items() if isinstance(v, (int, float))))
    seen.add(sig(best))
    for r in rows:
        if len(out) > n:
            break
        s = sig(r)
        if s in seen:
            continue
        seen.add(s)
        out.append(r)
    return out


def design_tests(ctx, wb, best, opt):
    """Design-table rows with their Low / High test values from the baseline optimum (x-space, as design_vars):
    [dict(row..., optimum, low, high)]."""
    from . import optimize as O
    names = [v[0] for v in O.design_vars(opt)]
    try:
        x = dict(zip(names, O.encode(best['design'], opt)))
    except Exception:                                # noqa: BLE001
        x = {}
    out = []
    for r in wb['design']:
        r = dict(r)
        code = str(r.get('code') or '').strip()
        r['code'] = code
        if code == 'layout':
            r['optimum'] = best.get('layout')
        elif code in x:
            r['optimum'] = float(x[code])
        lo_b, hi_b, step = _num(r.get('lower')), _num(r.get('upper')), _num(r.get('step'))
        for k, sgn in (('low', -1), ('high', 1)):
            typed = r.get(k + '_typed') and _num(r.get(k)) is not None
            if typed:
                r[k] = _num(r[k])
            elif step is not None and isinstance(r.get('optimum'), float):
                v = r['optimum'] + sgn * step
                if lo_b is not None:
                    v = max(lo_b, v)
                if hi_b is not None:
                    v = min(hi_b, v)
                r[k] = v
            else:
                r[k] = None
        out.append(r)
    return out


def sliced_design(design, opt, code, value):
    """The physical design with one design variable (x-space name) moved to value."""
    from . import optimize as O
    names = [v[0] for v in O.design_vars(opt)]
    x = list(O.encode(design, opt))
    x[names.index(code)] = float(value)
    d = O.decode(np.asarray(x, float), opt)
    if design.get('layout'):
        d['layout'] = design['layout']
    return d


def binding_status(ctx, wb, best, opt_med, tol, groups=None):
    """{ID: dict(per value: dict(matters, why))} of the 'Check if binding' tests against the medium optimum
    (groups: the study's tests, default every test in the sheet)."""
    out = {}
    for tid, rows in (groups if groups is not None else tests_by_id(wb)).items():
        if rows[0]['method'] != BINDING_METHOD:
            continue
        res = {}
        for which in ('bear', 'bull'):
            st = []
            for row in rows:
                key = row.get('key')
                if key not in BINDING:
                    st.append((True, f"{key}: no binding rule, re-optimized"))
                    continue
                field, kind, conv = BINDING[key]
                rec = best.get(field) if field != 'T_max_C' else best['design'].get('T_max_C')
                if rec is None:
                    st.append((True, f"{field} not in the optimum record"))
                    continue
                rec = float(rec) * conv
                pre, path = parse_key(key)
                med = get_path(opt_med, path) if pre == 'opt' else get_path(O_merge_yaml(ctx, opt_med), path)
                v = row_value(row, which)
                if med is None or v is None:
                    st.append((True, 'no limit value'))
                    continue
                med, v = float(med), float(v)
                tighter = v < med if kind == 'max' else v > med
                if tighter:
                    breaks = rec > v if kind == 'max' else rec < v
                    st.append((breaks, f"tighter limit {v:g}: the optimum's {field} {rec / conv:g} "
                                       f"{'breaks it' if breaks else 'meets it (not binding)'}"))
                else:
                    active = abs(rec - med) <= tol * max(abs(med), 1e-12)
                    st.append((active, f"looser limit {v:g}: the medium limit {med / conv:g} is "
                                       f"{'active' if active else 'not active'} (optimum {rec / conv:g})"))
            res[which] = dict(matters=any(m for m, _ in st), why='; '.join(w for _, w in st))
        out[tid] = res
    return out


def O_merge_yaml(ctx, opt):
    """The input file as a case runs it (yaml_overrides applied)."""
    from . import optimize as O
    yo = opt.get('yaml_overrides')
    return O.merge(ctx.base_cfg, yo) if yo else ctx.base_cfg


# --------------------------------------------------------------------------
# quick pass
# --------------------------------------------------------------------------
def _quick_eval(task):
    """Pool worker: one design at one test value. -> (key, result dict)"""
    key, design, base_cfg, opt, fid = task
    import warnings
    warnings.simplefilter('ignore')
    from . import optimize as O
    t0 = time.time()
    try:
        r = O.evaluate(design, base_cfg, opt, fidelity=fid)
        ok = bool(r.get('feasible'))
        return key, dict(f=O.obj_cost(r) / 1e6 if ok else None, RTE=r.get('RTE'), capex=(r.get('capex0') or 0) / 1e6,
                         feasible=ok, violations=r.get('violations') or {}, s=time.time() - t0,
                         **{k: r.get(k) for k in ('T_min_C', 'min_wall', 'foundation_kPa', 'H_tank', 'D_tank')})
    except Exception as e:                           # noqa: BLE001
        return key, dict(error=f"{type(e).__name__}: {e}", feasible=False, f=None, s=time.time() - t0)


def _props_probe(args):
    """Pool worker for the tests: case_cfg with opt -> the carbon block's k, rho, cp and the Thermax k at 1000 C in
    this (spawned) process."""
    base_cfg, opt = args
    from . import optimize as O
    from . import properties as P
    O.case_cfg(base_cfg, opt)
    return (float(P.storage_tcx(1500.0)), float(P.storage_rho(1500.0)), float(P.storage_cp(1500.0)),
            float(P.thermax_tcx(1273.15)))


def _local_axes(axis, lo, hi):
    """The nodes of a sorted grid axis that bracket [lo, hi] (clamped to the axis)."""
    a = sorted(float(v) for v in axis)
    i = max([k for k, v in enumerate(a) if v <= lo] or [0])
    j = min([k for k, v in enumerate(a) if v >= hi] or [len(a) - 1])
    return a[i:max(j, i) + 1]


def local_lead_table(ctx, case, cands, say=print, workers=None):
    """A lead table on only the grid nodes that bracket the candidates' heater currents, t_top and T_max (quick
    pass; ~1/10 of a full table). -> its file path"""
    from . import heater_leads as HL
    from . import batch as B
    from . import optimize as O
    tab = O.merge(HL.TABLE_DEFAULTS, B._lead_settings(ctx.lead_table, False))
    I = [float(c['heater']['P_heater']) / float(c['design'].get('heater_V') or O.supply_voltage(ctx.base_cfg, ctx.opt0)) / 1e3
         for c in cands]
    tt = [float(c['design']['t_top']) for c in cands]
    TT = [float(c['design']['T_max_C']) for c in cands]
    sub = dict(B._lead_settings(ctx.lead_table, False), I_kA=_local_axes(tab['I_kA'], min(I), max(I)),
               t_top=_local_axes(tab['t_top'], min(tt), max(tt)), T_max_C=_local_axes(tab['T_max_C'], min(TT), max(TT)))
    inputs = B.case_inputs(
        ctx.opt_inputs, ctx.st['scenario'], ctx.st['elec_price'], ctx.P, None, ctx.setup(case['overrides']))
    lt = HL.build_lead_table(ctx.base_cfg, inputs, case['lead_inputs'], sub, workers=workers, verbose=False)
    say(f"  local lead table {lt.path} ({len(sub['I_kA'])} x {len(sub['t_top'])} x {len(sub['T_max_C'])} points)")
    return lt.path


# --------------------------------------------------------------------------
# the study
# --------------------------------------------------------------------------
class Study:
    def __init__(self, workbook, inputs=None, out_dir=None, tiny=False, say=None, lead_table=None):
        self.wb = read_workbook(workbook)
        self.st = dict(self.wb['settings'])
        self.tiny = tiny
        if tiny:
            self.st.update(maxiter=3, popsize=3, quick_designs=1, interaction_pairs=0, confirm_rows=0,
                           null_case=False, second_seed=False, fill_spare=False, min_gen=1,
                           layout=self.st.get('layout') or 'hex6',
                           hours_baseline=0.2, hours_seeded_run=0.1, hours_lead_table=0.1, hours_cell_table=0.05,
                           hours_quick=0.1,                 # rough tiny-run estimates (the sheet's are full size)
                           workers=min(int(self.st['workers']), max(1, (os.cpu_count() or 4) - 2)))
        if lead_table:
            if not os.path.exists(lead_table):
                raise FileNotFoundError(f"lead table {lead_table} not found")
            self.st['lead_table_file'] = lead_table   # the baseline (and tests that keep the baseline table) reuse it
        self.inputs_path = inputs or self.st['inputs_file']
        if not os.path.exists(self.inputs_path):
            raise FileNotFoundError(f"inputs file {self.inputs_path} not found: run the optimizer notebook's [opt_batch] "
                                    "cell once (it writes opt_runs/sensitivity_inputs.json), or give --inputs <file or "
                                    "run folder>")
        self.inputs = load_inputs(self.inputs_path)
        self.ctx = Context(self.inputs, self.st)
        stamp = time.strftime('%Y%m%d_%H%M')
        self.out = out_dir or str(self.st['out_dir'] or 'opt_runs/sensitivity_<date>').replace('<date>', stamp)
        self.log_path = os.path.join(self.out, 'sensitivity.log')
        self._say = say
        self.med_lines, self.med_changes = medium_vs_code(self.ctx, self.wb)
        self.groups = tests_by_id(self.wb)
        if tiny:
            self.groups = {k: v for k, v in self.groups.items() if k in (2, 7)}
        self.results = dict(items={}, quick=None, baseline=None)
        self.plan = None
        self.t_start = time.time()
        self.elapsed0 = 0.0

    # ---------------------------------------------------------------- logging / state
    def say(self, *a):
        msg = ' '.join(str(x) for x in a)
        print(msg, flush=True)
        if self._say:
            self._say(msg)
        if os.path.isdir(self.out):
            with open(self.log_path, 'a', encoding='utf-8') as fh:
                fh.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')

    def elapsed_h(self):
        return self.elapsed0 + (time.time() - self.t_start) / 3600

    def save(self):
        self.results['elapsed_h'] = self.elapsed_h()
        _atomic_json(os.path.join(self.out, 'results.json'), self.results)
        if self.plan is not None:
            _atomic_json(os.path.join(self.out, 'plan.json'), self.plan)

    # ---------------------------------------------------------------- changes
    def changes(self, picks):
        """Medium changes + {ID: 'bear' | 'bull'} test values -> {key: value}."""
        ch = dict(self.med_changes)
        for tid, which in picks.items():
            for row in self.groups.get(tid) or tests_by_id(self.wb, False)[tid]:
                ch.update(row_changes(self.ctx, row, which))
        return ch

    def lead_mode(self, picks):
        """'rebuild' if any picked row asks for its own lead table."""
        rows = [r for tid in picks for r in (self.groups.get(tid) or [])]
        return 'rebuild' if any(r.get('lead_table') == 'rebuild' for r in rows) else 'baseline'

    # ---------------------------------------------------------------- plan
    def hours(self, kind, rebuild=False, cell=False):
        h = float(self.st['hours_seeded_run'])
        if kind == 'baseline':
            h = float(self.st['hours_baseline'])
        elif kind == 'second_seed':
            h = 2 * float(self.st['hours_seeded_run'])
        elif kind == 'quick':
            h = float(self.st.get('hours_quick') or budget_value(self.wb, 'quick pass', default=2.0) or 2.0)
        return h + (float(self.st['hours_lead_table']) if rebuild else 0.0) + (float(self.st['hours_cell_table']) if cell else 0.0)

    def make_plan(self):
        """Every item in priority order (corners and confirm runs filled in when they are reached)."""
        items = []

        def add(key, kind, **kw):
            items.append(dict(key=key, kind=kind, status='pending', **kw))
        add('baseline', 'baseline', label='baseline (Medium inputs, unseeded)', est_h=self.hours('baseline'))
        add('quick', 'quick', label='quick pass', est_h=self.hours('quick'))
        if self.st['null_case']:
            add('null', 'null', label='null case (Medium inputs, seeded)', est_h=self.hours('null'))
        for tid, rows in self.groups.items():
            if rows[0]['method'] in REOPT_METHODS and any(r.get('key') for r in rows):
                cell = any(str(r.get('key') or '').startswith('table:') for r in rows)
                for which in ('bear', 'bull'):
                    add(f"reopt-{tid}-{which}", 'reopt', ids=[tid], picks={str(tid): which},
                        label=f"ID {tid} {rows[0].get('test') or rows[0].get('parameter')} at {which}",
                        est_h=self.hours('reopt', self.lead_mode({tid: which}) == 'rebuild', cell))
        if not self.tiny:
            for r in self.wb['design']:
                if r['include'] and r['method'] == 'Pinned re-optimize':
                    for k in ('low', 'high'):
                        if _num(r.get(k)) is None and _num(r.get('step')) is None:
                            continue                 # no test value on this side (e.g. D10: low only)
                        add(f"pinned-{r['id']}-{k}", 'pinned', design=r['id'], which=k,
                            label=f"{r['id']} {r.get('variable')} pinned at {k}", est_h=self.hours('pinned'))
        n_bind = int(budget_value(self.wb, 'binding', default=4) or 4)
        for k in range(n_bind):
            add(f"binding-{k + 1}", 'binding', label=f"binding allowance {k + 1}", est_h=self.hours('binding'),
                slot=True)
        if not self.tiny:
            any_rebuild = any(r.get('lead_table') == 'rebuild' for rows in self.groups.values() for r in rows)
            for which in ('bear', 'bull'):
                add(f"all-{which}", 'all', which=which, label=f"all tests at {which}",
                    est_h=self.hours('all', any_rebuild))
        for p in range(int(self.st['interaction_pairs'] or 0)):
            for corner in ('bear-bear', 'bear-bull', 'bull-bear', 'bull-bull'):
                add(f"corner-{p + 1}-{corner}", 'corner', pair=p, corner=corner,
                    label=f"interaction pair {p + 1}, {corner}", est_h=self.hours('corner'), slot=True)
        for k in range(int(self.st['confirm_rows'] or 0)):
            for which in ('bear', 'bull'):
                add(f"confirm-{k + 1}-{which}", 'confirm', rank=k, which=which,
                    label=f"confirm row {k + 1} at {which}", est_h=self.hours('confirm'), slot=True)
        if self.st['second_seed']:
            add('seed2', 'second_seed', label='second seed (baseline unseeded, seed 1)', est_h=self.hours('second_seed'))
        self.plan = dict(workbook=self.wb['path'], inputs=self.inputs_path, settings=self.st, tiny=self.tiny,
                         created=time.strftime('%Y-%m-%d %H:%M'), items=items,
                         medium_changes={k: v for k, v in self.med_changes.items()})
        return self.plan

    def n_quick(self):
        n_val = sum(2 for tid, rows in self.groups.items() if rows[0]['method'] not in NO_TEST_METHODS)
        n_slice = 0 if self.tiny else sum(
            2 for r in self.wb['design'] if r['include'] and r['method'] == 'Slice')
        return n_val * (int(self.st['quick_designs']) + 1) + n_slice + int(self.st['quick_designs']) + 1

    def plan_text(self):
        cap = float(self.st['budget_h']) * (1 - float(self.st['margin']))
        lines, tot = [], 0.0
        for it in self.plan['items']:
            fits = tot + it['est_h'] <= cap
            tot += it['est_h'] if fits else 0.0
            lines.append(f"  {it['key']:<26s} {it['est_h']:5.2f} h  {it['label']}{'' if fits else '  (over budget: skipped)'}")
        n_reb = sum(2 for rows in self.groups.values() if rows[0]['method'] not in NO_TEST_METHODS
                    and any(r.get('lead_table') == 'rebuild' for r in rows))
        n_cell = sum(2 for rows in self.groups.values() if any(str(r.get('key') or '').startswith('table:') for r in rows))
        return '\n'.join([f"plan ({len(self.plan['items'])} items; budget {self.st['budget_h']:g} h less "
                          f"{float(self.st['margin']) * 100:.0f} % margin = {cap:.1f} h):"] + lines +
                         [f"projected total {tot:.1f} h",
                          f"quick pass: ~{self.n_quick()} evaluations ({int(self.st['quick_designs']) + 1} designs per "
                          f"test value), {n_reb} local lead tables, {n_cell} cell tables"])

    # ---------------------------------------------------------------- running one batch case
    def batch_settings(self, light=True, seed_runs=True, lead_file=None, seed=0, reuse=True):
        s = dict(workers=int(self.st['workers']), popsize=int(self.st['popsize']), maxiter=int(self.st['maxiter']),
                 stall_gens=int(self.st['stall_gens']), stall_tol=float(self.st['stall_tol']),
                 min_gen=int(self.st['min_gen']), seed=seed, seed_frac=float(self.st['seed_frac']),
                 seed_runs=[self.baseline_run] if seed_runs else [], lead_table_file=lead_file,
                 cycle_hr=float(self.st['cycle_hr']), batch_report=False)
        if light:
            s.update(LIGHT_STEPS)
        s['reuse_runs'] = bool(reuse)
        return s

    def run_case(self, changes, tag, fix=None, light=True, seeded=True, seed=0, reuse=True, lead_mode='baseline'):
        """One batch case -> result record (run folder, f, RTE, capex, feasible, hours)."""
        from . import batch as B
        from . import optimize as O
        case = build_case(self.ctx, changes, say=self.say)
        c = dict(scenario=self.st['scenario'], price=float(self.st['elec_price']), P_rated_MW=float(self.st['P_rated_MW']),
                 tag=tag, **self.ctx.setup(case['overrides'], fix=fix))
        lead_file = None
        if lead_mode == 'baseline' and not case['rebuild_lead'] and getattr(self, 'baseline_run', None):
            p = os.path.join(self.baseline_run, 'lead_table.json')
            lead_file = p if os.path.exists(p) else None
        if lead_file is None and not case['rebuild_lead'] and self.st.get('lead_table_file'):
            lead_file = self.st['lead_table_file']
        st = self.batch_settings(light=light, seed_runs=seeded, lead_file=lead_file, seed=seed, reuse=reuse)
        t0 = time.time()
        res = B.run_cases([c], self.ctx.base_cfg, self.ctx.opt_inputs, case['lead_inputs'], self.ctx.lead_table, st,
                          log=os.path.join(self.out, 'batch.log'))
        h = (time.time() - t0) / 3600
        r = res[0] if res else {}
        run = r.get('log_dir')
        out = dict(run=run, hours=h, reused=bool(r.get('reused')), errors=r.get('errors') or {},
                   lead_table='reused from ' + lead_file if lead_file else lead_mode)
        if run and os.path.isdir(run):
            try:
                b = baseline_optimum(run)
                out.update(f=O.obj_cost(b) / 1e6, RTE=b.get('RTE'), capex=(b.get('capex0') or 0) / 1e6,
                           feasible=bool(b.get('feasible')), layout=b.get('layout'))
            except Exception as e:                   # noqa: BLE001
                out['errors']['optimum'] = f"{type(e).__name__}: {e}"
        return out

    # ---------------------------------------------------------------- items
    def do_baseline(self, it):
        if self.st.get('baseline_run'):
            self.baseline_run = self.st['baseline_run']
            self.say(f"baseline: the given run {self.baseline_run}")
            b = baseline_optimum(self.baseline_run)
            from . import optimize as O
            return dict(run=self.baseline_run, hours=0.0, reused=True, f=O.obj_cost(b) / 1e6, RTE=b.get('RTE'),
                        capex=(b.get('capex0') or 0) / 1e6, feasible=True, layout=b.get('layout'))
        self.baseline_run = None
        r = self.run_case(self.med_changes, 'sens-base', light=self.tiny, seeded=False, lead_mode='rebuild')
        if not r.get('run') or r.get('f') is None:
            raise RuntimeError(f"baseline run failed: {r.get('errors')}")
        self.baseline_run = r['run']
        return r

    def do_quick(self, it):
        """Every included test at bear and bull on the baseline optimum and its best alternatives; slices; the
        binding check."""
        from . import optimize as O
        from concurrent.futures import ProcessPoolExecutor
        fid = O.DETAILED if str(self.st['quick_fidelity']).lower() == 'detailed' else None
        base_case = build_case(self.ctx, self.med_changes, say=self.say)
        lt_base = os.path.join(self.baseline_run, 'lead_table.json')
        opt_med = case_opt(self.ctx, base_case, lead_table=lt_base if os.path.exists(lt_base) else None)
        cands = candidates(self.baseline_run, opt_med, int(self.st['quick_designs']))
        self.say(f"quick pass: {len(cands)} designs (the baseline optimum + {len(cands) - 1} alternatives)")
        tasks, meta = [], {}

        def queue(tkey, case, lt):
            for i, c in enumerate(cands):
                opt = case_opt(self.ctx, case, pattern=c.get('layout'), lead_table=lt)
                tasks.append(((tkey, i), c['design'], self.ctx.base_cfg, opt, fid))
        queue('medium', base_case, opt_med['leads']['table'])
        workers = int(self.st['workers'])
        for tid, rows in self.groups.items():
            if rows[0]['method'] in NO_TEST_METHODS or not any(r.get('key') for r in rows):
                continue
            for which in ('bear', 'bull'):
                tkey = f"{tid}-{which}"
                try:
                    case = build_case(self.ctx, self.changes({tid: which}), say=self.say)
                    lt = opt_med['leads']['table']
                    if case['rebuild_lead'] or self.lead_mode({tid: which}) == 'rebuild':
                        lt = local_lead_table(self.ctx, case, cands, say=self.say, workers=workers)
                    queue(tkey, case, lt)
                    meta[tkey] = dict(id=tid, which=which)
                except Exception as e:               # noqa: BLE001
                    self.say(f"quick pass: ID {tid} {which} not set up: {type(e).__name__}: {e}")
                    meta[tkey] = dict(id=tid, which=which, error=f"{type(e).__name__}: {e}")
        best = cands[0]
        dts = [] if self.tiny else design_tests(self.ctx, self.wb, best, opt_med)
        for r in dts:
            if r['include'] and r['method'] == 'Slice':
                for k in ('low', 'high'):
                    if r.get(k) is None or r['code'] not in [v[0] for v in O.design_vars(opt_med)]:
                        continue
                    d = sliced_design(best['design'], opt_med, r['code'], r[k])
                    opt = O.merge(opt_med, {'layout': {'pattern': best.get('layout')}})
                    tasks.append(((f"{r['id']}-{k}", 0), d, self.ctx.base_cfg, opt, fid))
                    meta[f"{r['id']}-{k}"] = dict(id=r['id'], which=k, slice=True, value=r[k])
        self.say(f"quick pass: {len(tasks)} evaluations on {workers} workers ...")
        t0 = time.time()
        got = {}
        with ProcessPoolExecutor(min(workers, max(1, len(tasks)))) as ex:
            for n, (k, v) in enumerate(ex.map(_quick_eval, tasks), 1):
                got[k] = v
                if n % 50 == 0:
                    self.say(f"  {n}/{len(tasks)} done ({(time.time() - t0) / 60:.1f} min)")
        ref = got[('medium', 0)]
        if ref.get('f') is None:
            raise RuntimeError(f"quick pass: the baseline optimum is not feasible at the Medium inputs: {ref}")
        q = dict(ref=ref, designs=[dict(layout=c.get('layout'), f_logged=O.obj_cost(c) / 1e6) for c in cands],
                 medium=[got.get(('medium', i)) for i in range(len(cands))], tests={})
        for tkey, m in meta.items():
            if m.get('error'):
                q['tests'][tkey] = m
                continue
            n = 1 if m.get('slice') else len(cands)
            res = [got.get((tkey, i)) or {} for i in range(n)]
            held = res[0]
            feas = [(i, r) for i, r in enumerate(res) if r.get('f') is not None]
            bi, br = min(feas, key=lambda t: t[1]['f']) if feas else (None, {})
            q['tests'][tkey] = dict(m, held=held, best=br, best_idx=bi, n_feasible=len(feas),
                                    held_infeasible=held.get('f') is None,
                                    d_cost_held=None if held.get('f') is None else (held['f'] / ref['f'] - 1) * 100,
                                    d_cost=None if br.get('f') is None else (br['f'] / ref['f'] - 1) * 100,
                                    d_rte=None if br.get('RTE') is None else (br['RTE'] - ref['RTE']) * 100,
                                    d_rte_held=None if held.get('RTE') is None else (held['RTE'] - ref['RTE']) * 100)
        q['hours'] = (time.time() - t0) / 3600
        q['binding'] = binding_status(self.ctx, self.wb, best, opt_med, float(self.st['binding_tol']), self.groups)
        q['log_curves'] = {} if self.tiny else self.log_curves(dts, opt_med)
        q['design_tests'] = [{k: v for k, v in r.items() if k in ('id', 'variable', 'code', 'method', 'include',
                                                                    'optimum', 'low', 'high', 'row')} for r in dts]
        self.results['quick'] = q
        for tid, b in q['binding'].items():
            for which in ('bear', 'bull'):
                self.say(f"binding ID {tid} {which}: {'re-optimize' if b[which]['matters'] else 'not binding'} "
                         f"({b[which]['why']})")
        return dict(hours=q['hours'], n=len(tasks))

    def log_curves(self, dts, opt):
        """'From the run log' rows: the lowest f per bin of the variable (20 bins) over the baseline's designs; for
        the layout, per pattern."""
        from . import optimize as O
        rows = [r for r in O.load_log(self.baseline_run) if r.get('feasible') and r.get('design')]
        names = [v[0] for v in O.design_vars(opt)]
        out = {}
        for d in dts:
            if not (d['include'] and d['method'] == 'From the run log'):
                continue
            if d['code'] == 'layout':
                by = {}
                for r in rows:
                    for lay, v in (r.get('by_layout') or {r.get('layout'): {'f': O.obj_cost(r)}}).items():
                        f = (v.get('f') if isinstance(v, dict) else None)
                        f = f if f is not None else (O.obj_cost(r) if lay == r.get('layout') else None)
                        if f is not None and (lay not in by or f < by[lay]):
                            by[lay] = f
                out[d['id']] = {k: v / 1e6 if v > 1e4 else v for k, v in by.items()}
            elif d['code'] in names:
                i = names.index(d['code'])
                xs = np.array([O.encode(r['design'], opt)[i] for r in rows])
                fs = np.array([O.obj_cost(r) / 1e6 for r in rows])
                edges = np.linspace(xs.min(), xs.max(), 21)
                cur = []
                for a, b in zip(edges[:-1], edges[1:]):
                    m = (xs >= a) & (xs <= b)
                    if m.any():
                        cur.append([float((a + b) / 2), float(fs[m].min())])
                out[d['id']] = cur
        return out

    def quick_delta(self, tid, which):
        t = ((self.results.get('quick') or {}).get('tests') or {}).get(f"{tid}-{which}") or {}
        return t.get('d_cost'), t.get('d_rte')

    def reopt_delta(self, rec, ref_kind='null'):
        ref = self.results['items'].get('null') if ref_kind == 'null' else None
        if not ref or ref.get('f') is None:
            ref = self.results['items'].get('baseline')
        if rec.get('f') is None or not ref or ref.get('f') is None:
            return None, None, None
        return ((rec['f'] / ref['f'] - 1) * 100, None if rec.get('RTE') is None else (rec['RTE'] - ref['RTE']) * 100,
                'null' if ref is self.results['items'].get('null') else 'baseline')

    def ranked_tests(self, prefer_reopt=True):
        """[(max |d cost|, ID)] of every tested ID, largest first."""
        out = []
        for tid in self.groups:
            ds = []
            for which in ('bear', 'bull'):
                rec = self.results['items'].get(f"reopt-{tid}-{which}")
                d = self.reopt_delta(rec)[0] if (prefer_reopt and rec) else None
                if d is None:
                    d = self.quick_delta(tid, which)[0]
                if d is not None:
                    ds.append(abs(d))
            if ds:
                out.append((max(ds), tid))
        return sorted(out, reverse=True, key=lambda t: t[0])

    def fill_slot(self, it):
        """Corner / confirm / binding slots: what they run, decided when reached -> (picks, fix, tag) or None."""
        if it['kind'] == 'binding':
            q = (self.results.get('quick') or {}).get('binding') or {}
            todo = [(tid, w) for tid, b in q.items() for w in ('bear', 'bull') if b[w]['matters']
                    and f"binding-{tid}-{w}" not in self.results['items'].get('_bind_done', [])]
            if not todo:
                return None
            tid, w = todo[0]
            self.results['items'].setdefault('_bind_done', []).append(f"binding-{tid}-{w}")
            return {tid: w}, None, f"sens{tid}-{w}"
        if it['kind'] == 'corner':
            top = [tid for _, tid in self.ranked_tests()[:3]]
            pairs = [(0, 1), (0, 2), (1, 2)]
            p = it['pair']
            if p >= len(pairs) or max(pairs[p]) >= len(top):
                return None
            a, b = top[pairs[p][0]], top[pairs[p][1]]
            wa, wb_ = it['corner'].split('-')
            it['ids'] = [a, b]
            return {a: wa, b: wb_}, None, f"sens{a}{wa[:2]}-{b}{wb_[:2]}"
        if it['kind'] == 'confirm':
            done = {tid for tid in self.groups if f"reopt-{tid}-bear" in self.results['items']}
            quick_only = [(d, tid) for d, tid in self.ranked_tests(prefer_reopt=False)
                          if self.groups[tid][0]['method'] in QUICK_METHODS and tid not in done]
            if it['rank'] >= len(quick_only):
                return None
            tid = quick_only[it['rank']][1]
            it['ids'] = [tid]
            return {tid: it['which']}, None, f"sens{tid}-{it['which']}-confirm"
        return None

    def run_item(self, it):
        kind = it['kind']
        if kind == 'baseline':
            return self.do_baseline(it)
        if kind == 'quick':
            return self.do_quick(it)
        if kind == 'null':
            return self.run_case(self.med_changes, 'sens-null', reuse=False)
        if kind == 'second_seed':
            return self.run_case(self.med_changes, 'sens-seed1', light=True, seeded=False, seed=1, reuse=False)
        if kind == 'reopt':
            picks = {int(k) if str(k).isdigit() else k: v for k, v in it['picks'].items()}
            return self.run_case(self.changes(picks), f"sens{list(picks)[0]}-{list(picks.values())[0]}",
                                 lead_mode=self.lead_mode(picks))
        if kind == 'pinned':
            q = (self.results.get('quick') or {}).get('design_tests') or []
            d = next((r for r in q if r['id'] == it['design']), None)
            if d is None or d.get(it['which']) is None:
                return dict(skipped='no test value')
            return self.run_case(self.med_changes, f"sens{it['design']}-{it['which']}", fix={d['code']: d[it['which']]})
        if kind == 'all':
            picks = {tid: it['which'] for tid in self.groups}
            return self.run_case(self.changes(picks), f"sens-all-{it['which']}", lead_mode=self.lead_mode(picks))
        if kind in ('binding', 'corner', 'confirm'):
            got = self.fill_slot(it)
            if got is None:
                return dict(skipped='nothing to run')
            picks, fix, tag = got
            it['picks'] = {str(k): v for k, v in picks.items()}
            return self.run_case(self.changes(picks), tag, fix=fix, lead_mode=self.lead_mode(picks))
        raise ValueError(kind)

    def seeded_mean(self):
        hs = [r['hours'] for k, r in self.results['items'].items() if isinstance(r, dict) and r.get('hours')
              and not r.get('reused') and k not in ('baseline', 'quick', 'seed2')]
        return float(np.mean(hs)) if hs else None

    def order_reopt(self):
        """Re-optimized tests ordered by the quick pass's |d cost|, largest first."""
        its = self.plan['items']
        idx = [i for i, it in enumerate(its) if it['kind'] == 'reopt']
        if not idx:
            return
        def size(it):
            tid = it['ids'][0]
            d = self.quick_delta(tid, 'bear')[0], self.quick_delta(tid, 'bull')[0]
            return max([abs(x) for x in d if x is not None] or [0.0])
        block = sorted((its[i] for i in idx), key=size, reverse=True)
        for i, it in zip(idx, block):
            its[i] = it

    def add_fill(self):
        """Spare hours: more confirm rows, then the next interaction pair."""
        its = self.plan['items']
        k = 1 + max([it.get('rank', -1) for it in its if it['kind'] == 'confirm'] or [-1])
        for which in ('bear', 'bull'):
            its.append(dict(key=f"confirm-{k + 1}-{which}", kind='confirm', rank=k, which=which, status='pending',
                            label=f"confirm row {k + 1} at {which} (fill)", est_h=self.hours('confirm'), slot=True))
        p = 1 + max([it.get('pair', -1) for it in its if it['kind'] == 'corner'] or [-1])
        if p < 3:
            for corner in ('bear-bear', 'bear-bull', 'bull-bear', 'bull-bull'):
                its.append(dict(key=f"corner-{p + 1}-{corner}", kind='corner', pair=p, corner=corner, status='pending',
                                label=f"interaction pair {p + 1}, {corner} (fill)", est_h=self.hours('corner'), slot=True))

    def run(self):
        os.makedirs(self.out, exist_ok=True)
        if self.plan is None:
            self.make_plan()
            with open(os.path.join(self.out, 'medium_vs_code.txt'), 'w', encoding='utf-8') as fh:
                fh.write(medium_text(self.med_lines) + '\n')
            try:
                shutil.copy2(self.inputs_path, os.path.join(self.out, 'inputs.json')) if os.path.isfile(self.inputs_path) else None
            except OSError:
                pass
        self.say(medium_text(self.med_lines))
        self.say(self.plan_text())
        self.baseline_run = (self.results['items'].get('baseline') or {}).get('run')
        cap = float(self.st['budget_h']) * (1 - float(self.st['margin']))
        from . import batch as B
        B._keep_awake(True)
        try:
            i = 0
            while i < len(self.plan['items']):
                it = self.plan['items'][i]
                i += 1
                if it['status'] in ('done', 'failed', 'skipped'):
                    continue
                if it['kind'] not in ('baseline', 'quick') and not self.baseline_run:
                    it['status'], it['why'] = 'skipped', 'no baseline run'
                    continue
                est = it['est_h']
                m = self.seeded_mean()
                if m and it['kind'] not in ('baseline', 'quick'):
                    est = m * (2 if it['kind'] == 'second_seed' else 1) + (it['est_h'] - self.hours(it['kind']))
                if self.elapsed_h() + est > cap:
                    it['status'], it['why'] = 'skipped', (f"budget: {self.elapsed_h():.1f} h + {est:.1f} h > {cap:.1f} h")
                    self.say(f"[{it['key']}] skipped ({it['why']})")
                    self.save()
                    continue
                self.say(f"[{it['key']}] {it['label']} (estimate {est:.2f} h; {self.elapsed_h():.1f} h elapsed) ...")
                t0 = time.time()
                try:
                    rec = self.run_item(it)
                    rec = dict(rec or {}, kind=it['kind'], label=it['label'], ids=it.get('ids'), picks=it.get('picks'))
                    rec.setdefault('hours', (time.time() - t0) / 3600)
                    it['status'] = 'skipped' if rec.get('skipped') else 'done'
                    if rec.get('skipped'):
                        it['why'] = rec['skipped']
                    self.results['items'][it['key']] = rec
                    self.say(f"[{it['key']}] {it['status']} in {(time.time() - t0) / 3600:.2f} h"
                             + (f": f {rec['f']:.3f} $M, RTE {rec['RTE'] * 100:.2f}%, {rec.get('run')}"
                                if rec.get('f') is not None and rec.get('RTE') is not None else ''))
                except Exception as e:               # noqa: BLE001
                    it['status'], it['why'] = 'failed', f"{type(e).__name__}: {e}"
                    self.results['items'][it['key']] = dict(kind=it['kind'], label=it['label'], error=it['why'],
                                                            traceback=traceback.format_exc(),
                                                            hours=(time.time() - t0) / 3600)
                    self.say(f"[{it['key']}] FAILED {it['why']}\n{traceback.format_exc(limit=6)}")
                    if it['kind'] == 'baseline':
                        self.save()
                        break
                if it['kind'] == 'quick' and it['status'] == 'done':
                    self.order_reopt()
                if i == len(self.plan['items']) and self.st['fill_spare'] and not self.tiny:
                    m = self.seeded_mean() or float(self.st['hours_seeded_run'])
                    if self.elapsed_h() + 2 * m <= cap and len(self.plan['items']) < 400:
                        self.add_fill()
                self.save()
        finally:
            B._keep_awake(False)
            self.save()
            try:
                self.write_outputs()
            except Exception as e:                   # noqa: BLE001
                self.say(f"results files FAILED: {type(e).__name__}: {e}\n{traceback.format_exc(limit=6)}")
        self.say(f"study done in {self.elapsed_h():.1f} h; results in {self.out}")

    # ---------------------------------------------------------------- results
    def noise(self):
        it = self.results['items']
        b = (it.get('baseline') or {}).get('f')
        out = []
        for k in ('null', 'seed2'):
            f = (it.get(k) or {}).get('f')
            if b and f:
                out.append(abs(f - b) / b * 100)
        return max(out) if out else None

    def test_result(self, tid, which):
        """(d cost %, d RTE pts, method text, comment text) for one test value."""
        rows = self.groups.get(tid) or []
        method = rows[0]['method'] if rows else ''
        q = ((self.results.get('quick') or {}).get('tests') or {}).get(f"{tid}-{which}") or {}
        bind = ((self.results.get('quick') or {}).get('binding') or {}).get(tid, {}).get(which)
        rec = None
        for k, v in self.results['items'].items():
            if isinstance(v, dict) and v.get('kind') in ('reopt', 'binding', 'confirm') and v.get('f') is not None \
                    and v.get('picks') == {str(tid): which}:
                rec = v
                break
        if rec is not None:
            dc, dr, refk = self.reopt_delta(rec)
            base = self.results['items'].get('baseline') or {}
            vs_b = (rec['f'] / base['f'] - 1) * 100 if base.get('f') else None
            com = (f"re-optimized ({rec.get('run')}); vs {refk}"
                   + (f"; vs the baseline {vs_b:+.2f} %" if vs_b is not None and refk != 'baseline' else '')
                   + (f"; quick {q['d_cost']:+.2f} %" if q.get('d_cost') is not None else ''))
            return dc, dr, 're-optimized', com
        if bind is not None and not bind['matters']:
            return 0.0, 0.0, 'quick: not binding', f"not binding: {bind['why']}"
        if q.get('d_cost') is not None or q.get('held_infeasible'):
            nd = len((self.results.get('quick') or {}).get('designs') or [])
            com = (f"quick: best of {nd}" + (f" (design #{q['best_idx'] + 1})" if q.get('best_idx') else '')
                   + (f"; the baseline optimum held: {q['d_cost_held']:+.2f} %" if q.get('d_cost_held') is not None
                      else "; the baseline optimum is infeasible at this value" if q.get('held_infeasible') else '')
                   + (" (Δ vs the baseline optimum re-evaluated at the Medium inputs)"))
            return q.get('d_cost'), q.get('d_rte'), f"quick: best of {nd}", com
        if q.get('error'):
            return None, None, 'failed', q['error']
        return None, None, 'not run', 'not run' + (f" ({method})" if method else '')

    def write_outputs(self):
        self.write_workbook()
        self.write_summary()

    def write_workbook(self):
        import openpyxl
        from openpyxl.comments import Comment
        from openpyxl.styles import Font, PatternFill
        from openpyxl.chart import BarChart, Reference
        src = self.wb['path']
        stem = os.path.splitext(os.path.basename(src))[0]
        dst = os.path.join(self.out, f"{stem} results.xlsx")
        shutil.copy2(src, dst)
        wbk = openpyxl.load_workbook(dst)
        ws = wbk[TESTS_SHEET]
        cols = self.wb['cols']
        gray = PatternFill('solid', fgColor='D9D9D9')
        noise = self.noise()
        tor = []
        for tid, rows in tests_by_id(self.wb, included_only=False).items():
            r0 = rows[0]
            vals = {}
            for which in ('bear', 'bull'):
                dc, dr, meth, com = self.test_result(tid, which)
                vals[which] = (dc, dr)
                for k, v in ((f'dcost_{which}', dc), (f'drte_{which}', dr)):
                    c = cols.get(k)
                    if not c or v is None:
                        continue
                    cell = ws.cell(r0['row'], c)
                    cell.value = round(float(v), 3)
                    cell.comment = Comment(com[:1500], 'sensitivity runner')
                    if k.startswith('dcost') and noise is not None and abs(v) < noise:
                        cell.fill = gray
            if any(vals[w][0] is not None for w in vals):
                tor.append((tid, r0.get('test') or r0.get('parameter'), vals['bear'][0], vals['bull'][0]))
        dcols = self.wb['design_cols']
        q = self.results.get('quick') or {}
        for d in q.get('design_tests') or []:
            for which in ('low', 'high'):
                t = (q.get('tests') or {}).get(f"{d['id']}-{which}") or {}
                rec = self.results['items'].get(f"pinned-{d['id']}-{which}") or {}
                dc = dr = com = None
                if rec.get('f') is not None:
                    dc, dr, refk = self.reopt_delta(rec)
                    com = f"pinned re-optimize at {d.get(which):g} ({rec.get('run')}); vs {refk}"
                elif t.get('d_cost') is not None or t.get('held'):
                    dc, dr = t.get('d_cost'), t.get('d_rte')
                    com = f"slice at {d.get(which):g} (the baseline optimum, one variable moved)" + (
                        '; infeasible' if t.get('held_infeasible') else '')
                for k, v in ((f'dcost_{which}', dc), (f'drte_{which}', dr)):
                    c = dcols.get(k)
                    if c and v is not None:
                        cell = ws.cell(d['row'], c)
                        cell.value = round(float(v), 3)
                        cell.comment = Comment(com, 'sensitivity runner')
                        if k.startswith('dcost') and noise is not None and abs(v) < noise:
                            cell.fill = gray
                if dc is not None:
                    tor.append((d['id'], d.get('variable'), dc if which == 'low' else None, dc if which == 'high' else None))
            lc = (q.get('log_curves') or {}).get(d['id'])
            if lc and dcols.get('dcost_low'):
                ws.cell(d['row'], dcols['dcost_low']).comment = Comment(
                    'from the run log: ' + json.dumps(lc, default=str)[:1500], 'sensitivity runner')
        # Results sheet
        if 'Results' in wbk.sheetnames:
            del wbk['Results']
        rs = wbk.create_sheet('Results')
        hdr = ['item', 'kind', 'ID(s)', 'test', 'value(s)', 'method', 'f [$M]', 'Δ cost vs null [%]',
               'Δ cost vs baseline [%]', 'net RTE [%]', 'Δ RTE [pts]', 'capex [$M]', 'feasible', 'run folder', 'hours',
               'status / note']
        rs.append(hdr)
        for c in rs[1]:
            c.font = Font(bold=True)
        base = self.results['items'].get('baseline') or {}
        null = self.results['items'].get('null') or {}
        for it in self.plan['items'] if self.plan else []:
            rec = self.results['items'].get(it['key']) or {}
            ids = rec.get('ids') or it.get('ids') or ([it['design']] if it.get('design') else None)
            f = rec.get('f')
            rs.append([it['key'], it['kind'], ', '.join(str(x) for x in ids) if ids else '',
                       '; '.join(str((self.groups.get(x) or [{}])[0].get('test') or '') for x in (ids or []) if x in self.groups),
                       json.dumps(rec.get('picks') or it.get('picks') or it.get('which') or '') if (rec.get('picks') or it.get('picks') or it.get('which')) else '',
                       it['label'], f, None if f is None or not null.get('f') else round((f / null['f'] - 1) * 100, 3),
                       None if f is None or not base.get('f') else round((f / base['f'] - 1) * 100, 3),
                       None if rec.get('RTE') is None else round(rec['RTE'] * 100, 3),
                       None if rec.get('RTE') is None or base.get('RTE') is None else round((rec['RTE'] - (null or base).get('RTE', base['RTE'])) * 100, 3),
                       rec.get('capex'), rec.get('feasible'), rec.get('run'),
                       None if rec.get('hours') is None else round(rec['hours'], 3),
                       it['status'] + (f": {it.get('why')}" if it.get('why') else '')])
        rs.append([])
        rs.append(['Additivity check: all tests at one end against the sum of the one-at-a-time changes'])
        for which in ('bear', 'bull'):
            rec = self.results['items'].get(f"all-{which}") or {}
            ssum = sum(v for v in (self.test_result(t, which)[0] for t in self.groups) if v is not None)
            dc = self.reopt_delta(rec)[0] if rec.get('f') is not None else None
            rs.append([f"all-{which}", 'Δ cost all at once [%]', dc, 'sum of single Δ [%]', round(ssum, 3)])
        rs.append([])
        rs.append(['Interaction corners: corner Δ against the sum of its two single Δs'])
        for k, rec in self.results['items'].items():
            if isinstance(rec, dict) and rec.get('kind') == 'corner' and rec.get('picks'):
                singles = [self.test_result(int(t) if str(t).isdigit() else t, w)[0] for t, w in rec['picks'].items()]
                dc = self.reopt_delta(rec)[0]
                rs.append([k, json.dumps(rec['picks']), dc, 'sum of singles',
                           None if None in singles else round(sum(singles), 3)])
        # Tornado sheet
        if 'Tornado' in wbk.sheetnames:
            del wbk['Tornado']
        ts = wbk.create_sheet('Tornado')
        tor = sorted(tor, key=lambda t: max(abs(t[2] or 0), abs(t[3] or 0)))
        r0 = 22
        ts.cell(r0, 1, 'test'); ts.cell(r0, 2, 'Δ cost, bear / low (%)'); ts.cell(r0, 3, 'Δ cost, bull / high (%)')
        for c in (1, 2, 3):
            ts.cell(r0, c).font = Font(bold=True)
        for k, (tid, name, b, u) in enumerate(tor, 1):
            ts.cell(r0 + k, 1, f"{tid} {name}")
            ts.cell(r0 + k, 2, None if b is None else round(b, 3))
            ts.cell(r0 + k, 3, None if u is None else round(u, 3))
        if tor:
            ch = BarChart()
            ch.type = 'bar'
            ch.grouping = 'clustered'
            ch.overlap = 100
            ch.title = 'Change in lifetime cost from the baseline (%)'
            ch.y_axis.title = 'Δ cost (%)'
            data = Reference(ts, min_col=2, min_row=r0, max_col=3, max_row=r0 + len(tor))
            cats = Reference(ts, min_col=1, min_row=r0 + 1, max_row=r0 + len(tor))
            ch.add_data(data, titles_from_data=True)
            ch.set_categories(cats)
            from openpyxl.chart.data_source import AxDataSource, StrRef
            for s_ in ch.series:                     # test names are text: a string reference shows them
                s_.cat = AxDataSource(strRef=StrRef(f=str(cats)))
            ch.roundedCorners = False
            ch.legend.overlay = False
            ch.x_axis.delete = False
            ch.y_axis.delete = False
            try:
                ch.title.overlay = False
            except AttributeError:
                pass
            ch.height, ch.width = 10 + 0.4 * len(tor), 22
            ts.add_chart(ch, 'A1')
        wbk.save(dst)
        self.say(f"results workbook {dst}")
        return dst

    def write_summary(self):
        it = self.results['items']
        noise = self.noise()
        L = [f"# Sensitivity study: {os.path.basename(self.wb['path'])}", '',
             f"Output folder: {self.out}. Total time {self.elapsed_h():.1f} h. Baseline run: "
             f"{(it.get('baseline') or {}).get('run')}.", '']
        b = it.get('baseline') or {}
        if b.get('f') is not None:
            L.append(f"Baseline: lifetime cost ${b['f']:.2f}M, net RTE {b['RTE'] * 100:.2f} %.")
        L += ['', '## Medium values that differ from the code', '']
        L += [f"- {ln['key']} (sheet row {ln['row']}): code {_fmt(ln['code'])} -> Medium {_fmt(ln['medium'])}"
              for ln in self.med_lines if ln['changed']] or ['- none']
        L += ['', '## Noise band', '']
        L.append(f"{noise:.2f} % of the lifetime cost (the larger of the null case's and the second seed's difference "
                 "from the baseline). Changes smaller than this are within the optimizer's noise." if noise is not None
                 else "Not measured (no null case or second seed finished).")
        L += ['', '## Top 10 tests by the larger of the bear and bull change in lifetime cost', '',
              '| ID | test | Δ cost bear % | Δ cost bull % | Δ RTE bear pts | Δ RTE bull pts | method |',
              '|---|---|---|---|---|---|---|']
        for _, tid in self.ranked_tests()[:10]:
            rb, ru = self.test_result(tid, 'bear'), self.test_result(tid, 'bull')
            f = lambda v: '-' if v is None else f"{v:+.2f}" + (' (noise)' if noise is not None and abs(v) < noise else '')
            L.append(f"| {tid} | {self.groups[tid][0].get('test')} | {f(rb[0])} | {f(ru[0])} | "
                     f"{'-' if rb[1] is None else f'{rb[1]:+.2f}'} | {'-' if ru[1] is None else f'{ru[1]:+.2f}'} | {rb[2]} |")
        L += ['', '## Additivity and interactions', '']
        for which in ('bear', 'bull'):
            rec = it.get(f"all-{which}") or {}
            ssum = sum(v for v in (self.test_result(t, which)[0] for t in self.groups) if v is not None)
            dc = self.reopt_delta(rec)[0] if rec.get('f') is not None else None
            L.append(f"- all at {which}: {'not run' if dc is None else f'{dc:+.2f} %'} against a sum of single changes "
                     f"of {ssum:+.2f} %")
        for k, rec in it.items():
            if isinstance(rec, dict) and rec.get('kind') == 'corner' and rec.get('f') is not None:
                singles = [self.test_result(int(t) if str(t).isdigit() else t, w)[0] for t, w in rec['picks'].items()]
                L.append(f"- corner {rec['picks']}: {self.reopt_delta(rec)[0]:+.2f} % against "
                         + ('n/a' if None in singles else f"{sum(singles):+.2f} %") + " for the two alone")
        L += ['', '## Binding limits', '']
        for tid, bb in ((self.results.get('quick') or {}).get('binding') or {}).items():
            for which in ('bear', 'bull'):
                L.append(f"- ID {tid} {which}: {'binding: re-optimized' if bb[which]['matters'] else 'not binding'} "
                         f"({bb[which]['why']})")
        L += ['', '## Skipped or failed items', '']
        L += [f"- {x['key']}: {x['status']} ({x.get('why')})" for x in (self.plan or {}).get('items', [])
              if x['status'] in ('skipped', 'failed')] or ['- none']
        with open(os.path.join(self.out, 'summary.md'), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(L) + '\n')


def resume(out_dir, say=None):
    """A study re-read from its output folder (plan.json, results.json): finished items are kept."""
    with open(os.path.join(out_dir, 'plan.json')) as fh:
        plan = json.load(fh)
    s = Study(plan['workbook'], inputs=plan['inputs'], out_dir=out_dir, tiny=plan.get('tiny', False), say=say)
    s.st = plan['settings']
    s.plan = plan
    rp = os.path.join(out_dir, 'results.json')
    if os.path.exists(rp):
        with open(rp) as fh:
            s.results = json.load(fh)
    s.elapsed0 = float(s.results.get('elapsed_h') or 0.0)
    for it in s.plan['items']:
        if it['status'] == 'skipped' and str(it.get('why', '')).startswith('budget'):
            it['status'] = 'pending'                 # re-checked against the budget now
    return s


def dry_run(workbook, inputs=None, tiny=False):
    s = Study(workbook, inputs=inputs, tiny=tiny)
    s.make_plan()
    txt = [f"inputs: {s.inputs['source']}", medium_text(s.med_lines), s.plan_text()]
    if s.st.get('baseline_run'):
        b = baseline_optimum(s.st['baseline_run'])
        base_case = build_case(s.ctx, s.med_changes, dry=True)
        opt_med = case_opt(s.ctx, base_case)
        for tid, bb in binding_status(s.ctx, s.wb, b, opt_med, float(s.st['binding_tol']), s.groups).items():
            for which in ('bear', 'bull'):
                txt.append(f"binding ID {tid} {which}: {'re-optimize' if bb[which]['matters'] else 'not binding'} "
                           f"({bb[which]['why']})")
    out = '\n'.join(txt)
    print(out)
    return out


# --------------------------------------------------------------------------
# separate process helpers (as batch.launch / status / stop)
# --------------------------------------------------------------------------
def launch(workbook, inputs=None, out_dir=None, tiny=False, lead_table=None):
    """Start the study in a separate process (keeps running if the notebook closes). -> (Popen, out_dir)"""
    st = read_workbook(workbook)['settings']
    out = out_dir or str(st['out_dir'] or 'opt_runs/sensitivity_<date>').replace('<date>', time.strftime('%Y%m%d_%H%M'))
    os.makedirs(out, exist_ok=True)
    args = [sys.executable, '-u', '-m', 'thermal.sensitivity', workbook, '--yes', '--out', out]
    if inputs:
        args += ['--inputs', inputs]
    if tiny:
        args.append('--tiny')
    if lead_table:
        args += ['--lead-table', lead_table]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    con = open(os.path.join(out, 'console.txt'), 'w')
    p = subprocess.Popen(args, stdout=con, stderr=subprocess.STDOUT, cwd=os.getcwd(), creationflags=flags)
    with open(os.path.join(out, 'sensitivity.pid'), 'w') as fh:
        fh.write(str(p.pid))
    return p, out


def _resume_launch(out_dir):
    args = [sys.executable, '-u', '-m', 'thermal.sensitivity', '--resume', out_dir]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    con = open(os.path.join(out_dir, 'console.txt'), 'a')
    p = subprocess.Popen(args, stdout=con, stderr=subprocess.STDOUT, cwd=os.getcwd(), creationflags=flags)
    with open(os.path.join(out_dir, 'sensitivity.pid'), 'w') as fh:
        fh.write(str(p.pid))
    return p


def status(out_dir):
    """Short status text: items done / failed / skipped / pending, hours, the last log lines."""
    from . import batch as B
    out = []
    try:
        with open(os.path.join(out_dir, 'plan.json')) as fh:
            plan = json.load(fh)
        n = {}
        for it in plan['items']:
            n[it['status']] = n.get(it['status'], 0) + 1
        out.append('items: ' + ', '.join(f"{v} {k}" for k, v in n.items()))
    except OSError:
        out.append('no plan yet')
    try:
        with open(os.path.join(out_dir, 'results.json')) as fh:
            out.append(f"elapsed {json.load(fh).get('elapsed_h', 0):.1f} h")
    except OSError:
        pass
    pid = os.path.join(out_dir, 'sensitivity.pid')
    if os.path.exists(pid):
        with open(pid) as fh:
            p = fh.read().strip()
        alive = B._alive(log=os.path.join(out_dir, 'sensitivity.log'))     # reads sensitivity.pid
        out.append(f"process {p}: {'running' if alive else 'not running'}")
    lp = os.path.join(out_dir, 'sensitivity.log')
    if os.path.exists(lp):
        with open(lp, encoding='utf-8') as fh:
            out += ['  ' + l.rstrip() for l in fh.readlines()[-8:]]
    return '\n'.join(out)


def stop(out_dir):
    """Stop the study's process and its workers (resume later with --resume)."""
    from . import batch as B
    with open(os.path.join(out_dir, 'sensitivity.pid')) as fh:
        pid = fh.read().strip()
    r = subprocess.run(B.stop_command(pid), shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Sensitivity study runner driven by the assumptions workbook')
    ap.add_argument('workbook', nargs='?')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--yes', action='store_true', help='run without asking')
    ap.add_argument('--resume', metavar='OUT_DIR')
    ap.add_argument('--inputs', help="inputs file or run folder (in place of the sheet's inputs_file)")
    ap.add_argument('--out', help='output folder')
    ap.add_argument('--tiny', action='store_true', help='short end-to-end check (tests 2 and 7, maxiter 3, popsize 3)')
    ap.add_argument('--lead-table', help='a lead_table.json for the baseline to reuse (in place of building one)')
    a = ap.parse_args(argv)
    if a.resume:
        s = resume(a.resume)
        s.run()
        return 0
    if not a.workbook:
        ap.error('give the workbook (or --resume OUT_DIR)')
    if a.dry_run:
        dry_run(a.workbook, a.inputs, a.tiny)
        return 0
    s = Study(a.workbook, inputs=a.inputs, out_dir=a.out, tiny=a.tiny, lead_table=a.lead_table)
    if not a.yes:
        s.make_plan()
        print(medium_text(s.med_lines))
        print(s.plan_text())
        if input('start the study? [y/N] ').strip().lower() not in ('y', 'yes'):
            return 1
    s.run()
    return 0


if __name__ == '__main__':
    sys.exit(main())
