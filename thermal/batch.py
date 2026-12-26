"""
Batch of optimizer cases: the whole optimizer-notebook pipeline for each case, in a loop.

For every case (cost scenario x electricity price, or cost scenario x RTE target, on top of the notebook's
OPT_INPUTS; the plant rating per scenario from settings['rated_MW'], else OPT_INPUTS['P_rated']):
  1. optimizer inputs (O.build_opt); case overrides (cycle, charge, duration, overrides) on top of the scenario
  2. heater lead table for the case's costs and price (heater_leads.build_lead_table; cached in
     opt_runs/_lead_tables by an input hash, copied into the run folder); an RTE-target case: with the
     loss-weight axis (heater_leads.LEAD_W_GRID) and no electricity price
  3. differential evolution (O.run_de), logged to opt_runs/<time>_p<price>_<scenario>[_layout]/ (an RTE-target
     case: <time>_rte<target x 1000>_<scenario>...); optionally seeded from earlier runs and from the batch's
     earlier cases of the same setup (scenario, rating, cycle, overrides: every price / RTE target)
  4. results: best designs, Pareto / capex figure, variable scatter, cell-flux band of the optimum
  5. detailed-settings check of the top n_verify designs; an RTE-target case then the RTE trim
     (thermal/rte_target.py): the optimum brought to RTE in [target, target + rte_tol] at detailed settings.
     An RTE target no design reaches (optimizer stopped after nofeas_gens generations): the setup's higher
     targets are skipped and a maximum-RTE case of the setup runs instead (objective.mode 'max_rte': its
     optimum = the checked top design with the highest detailed RTE; the right end of the capex vs RTE curve)
  6. full charge-hold-discharge cycle of the optimum at detailed settings (+ layout, time-series and
     loss figures); then, with run_2D_thermal_distribution, the 2-D plan-view conduction of that cycle
     (thermal/plan2d.py)
  7. full lead optimization of the optimum's heater leads (heater_leads.lead_for_design)
  8. run report (report.write_report) in the run folder
Each step after the optimizer run is guarded: a failure is logged and the case goes on to the
report with what it has; the batch goes on to the next case. At the end: a summary table in the log and the
batch summary report (thermal/batch_report.py, opt_runs/batch_<time>_summary.docx).

Use from the notebook (cell opt_batch: run_cases(...)), or as a separate process that does not
depend on the notebook kernel:
    python -m thermal.batch <batch_inputs.json>
where the json holds dict(cases, base_cfg, opt_inputs, lead_inputs, lead_table, settings).
"""
import copy
import glob
import hashlib
import json
import os
import re
import sys
import time
import traceback

from .properties import storage_key, BASE_STORAGE

C2K = 273.15

SETTINGS_DEFAULTS = dict(
    workers=20, popsize=10, maxiter=40, seed=0,
    # stagnation stop (O.run_de / StallStop): after min_gen generations, stop when the best improved by
    # less than stall_tol over the last stall_gens generations; stall_gens 0 = run to maxiter
    stall_gens=12, stall_tol=0.0025, min_gen=20,
    seed_runs=[],                 # run folders whose best designs seed every case (and the sizing warm start)
    seed_previous=True,           # also seed each case from the batch's earlier cases of the same scenario
    # plant AC rating per cost scenario [MW], e.g. {'Pilot': 1, 'NOAK': 25}; a scenario not listed keeps
    # opt_inputs['P_rated'] (the cost scenarios themselves only change costs and efficiencies)
    rated_MW={},
    use_lead_table=True,         # heater leads modeled (lead table per case); False: not modeled
    # a lead table file (e.g. a baseline run's lead_table.json) used as it is for every case: copied into the run
    # folder, nothing built or looked up by key (sensitivity runner, 2026-12-25). None = build / look up per case
    lead_table_file=None,
    seed_frac=None,               # share of the first population seeded from seed_runs (None = run_de's 0.3)
    rebuild_lead_table=False,     # False: reuse a saved lead table built with exactly the case's inputs
    n_verify=3,                   # top designs re-checked at detailed settings
    cycle_hr=168.0,               # full-cycle check: cycle length [h]
    detailed_fidelity=None,       # fidelity of the verify and full-cycle steps; None = O.DETAILED
    run_cycle=True, run_lead_detail=True, run_verify=True,
    # RTE-target cases (objective.mode 'min_capex'): trim the optimum to RTE in [target, target + rte_tol] at
    # detailed settings (thermal/rte_target.py); trim_n_line detailed evaluations per line-search round
    run_rte_trim=True, trim_n_line=10,
    # RTE-target cases: stop the optimizer after nofeas_gens generations without a design that reaches the
    # target (0 = off); the setup's later cases with a target at or above it are then skipped, and with
    # run_max_rte a maximum-RTE run of the setup (objective.mode 'max_rte', case RTE 'max') gives the right
    # end of its capex vs RTE curve (once per setup)
    nofeas_gens=6, run_max_rte=True,
    # maximum-RTE case's result: the max_rte_n_cand cheapest logged designs within max_rte_window (0.002 = 0.2
    # point) of the highest RTE found, plus the checked top designs, re-run at detailed settings; the best by the
    # case's objective (RTE with a very weak capex weight, $1000M per point) wins
    max_rte_window=0.002, max_rte_n_cand=6,
    # batch summary report at the end (thermal/batch_report.py): opt_runs/batch_<time>_summary.docx with the capex
    # vs RTE plot, the case outcomes and the optimal designs side by side
    batch_report=True,
    # RTE-target / maximum-RTE cases: an earlier finished run with the same inputs (find_reusable: effective
    # optimizer inputs; also the YAML and lead inputs for runs that recorded them) stands in for the case, not
    # run again. True = search opt_runs/*; a list of folders / glob patterns; False = always run
    reuse_runs=True,
    # 2-D plan-view conduction of the optimum's full cycle (thermal/plan2d.py; needs run_cycle): ~5-10 s
    # per cavity orientation (the layout's and 45 deg away)
    run_2D_thermal_distribution=True,
    # also an animation of its last cycle (frame every 0.1 h, hourly in the hold, both orientations; ~2-3 min) as
    # an MP4 (imageio-ffmpeg) in the run folder: plan2d_<scenario>_<MW>MW_p<price>_<date>.mp4
    plan2d_animation=False,
    # whole plant in 2-D (thermal/plant2d.py: every stick and heater, edge effects); small plants only (skipped
    # above plant2d.MAX_STICKS sticks or plant2d.MAX_CELLS grid cells, e.g. a 25 MW plant at 50 mm); ~0.5 min per
    # cycle at 100 mm cells
    run_2D_full_plant=False, plant2d_dx=0.05, plant2d_cycles=3,
    yaml_path='tinless_optim_input.yaml', notebook='tinless system optimizer.ipynb',
)


SETUP_KEYS = ('cycle_hr', 'charge_hr', 'duration_hr', 'charge_ratio', 'overrides', 'fix', 'storage', 'deposition',
              'standing_max', 'tag')
# storage medium of a case (setup key 'storage', thermal/bed.py): case-name label and run-folder tag; 'carbon_block'
# (the solid block; old name 'graphite', still accepted) is the default and gets neither
STORAGE_LABEL = {'petcoke_25mm': ('petcoke 25 mm', 'pc25'), 'petcoke_mix': ('petcoke 25+2 mm', 'pcmix'),
                 'iso_graphite': ('iso graphite', 'iso')}


def storage_text(name):
    """' petcoke 25 mm' for a case's storage medium (empty for the carbon block / none)."""
    n = storage_key(name)
    if n == BASE_STORAGE:
        return ''
    if n not in STORAGE_LABEL:
        raise ValueError(f"storage must be 'carbon_block' or one of {sorted(STORAGE_LABEL)}, not {name!r}")
    return ' ' + STORAGE_LABEL[n][0]
# where carbon deposits on the stick (setup key 'deposition' -> optimizer deposition.surfaces): case-name label and
# run-folder tag; 'all' (cells and bare area) is the default and gets neither
DEPOSITION_LABEL = {'bare': ('clean cells', 'cleancells'), 'none': ('no deposition', 'nodep')}
# gas director on the stick (thermal/gas_curtain.py): deposition 'gas_director:<factor>' = full deposition with the
# gas director on and the deposit on the cells x factor (bare area unchanged); 'gas_director' alone = the input
# file's gas_curtain.cell_deposition_factor
GAS_DIRECTOR = 'gas_director'


def gas_director(factor=None):
    """The deposition setting of a gas-director case: gas_director(0.1) -> 'gas_director:0.1' (cell deposit x 0.1;
    None: the input file's factor)."""
    if factor is None:
        return GAS_DIRECTOR
    f = float(factor)
    if f < 0:
        raise ValueError(f"gas director: cell deposition factor must be >= 0, not {f:g}")
    return f"{GAS_DIRECTOR}:{f:g}"


def deposition_key(v):
    """A case's deposition setting, normalized: 'all' | 'bare' | 'none' | 'gas_director' | 'gas_director:<factor>'.
    Also accepted: ('gas_director', 0.1), 'gas_director(0.1)', 'gas director 0.1'."""
    if isinstance(v, (tuple, list)):
        if len(v) == 2 and str(v[0]).strip().lower().replace(' ', '_') == GAS_DIRECTOR:
            return gas_director(v[1])
        raise ValueError(f"deposition {v!r}: a pair must be ('gas_director', factor)")
    n = str(v or 'all').strip().lower()
    m = re.fullmatch(r'gas[ _]director\s*(?:[:(]?\s*([0-9.eE+-]+)\s*\)?)?', n)
    if m:
        return gas_director(float(m.group(1)) if m.group(1) else None)
    if n in ('all', 'bare', 'none'):
        return n
    raise ValueError(f"deposition must be 'all', 'bare' (no deposit on the cells), 'none' (none on the stick) or "
                     f"'gas_director:<factor>' (gas director, cell deposit x factor), not {v!r}")


def gas_director_factor(v):
    """(on, factor) of a deposition setting: on = gas director; factor None = the input file's."""
    k = deposition_key(v)
    if not k.startswith(GAS_DIRECTOR):
        return False, None
    f = k.partition(':')[2]
    return True, (float(f) if f else None)


def deposition_label(v):
    """(case-name label, run-folder tag) of a deposition setting; None for 'all' (the default, neither)."""
    k = deposition_key(v)
    if k == 'all':
        return None
    if k in DEPOSITION_LABEL:
        return DEPOSITION_LABEL[k]
    f = k.partition(':')[2]
    return (f"gas director (cell deposit x{f})" if f else 'gas director'), 'gd' + f


def deposition_text(v):
    """' clean cells' / ' no deposition' / ' gas director (cell deposit x0.1)' for a case's deposition setting
    (empty for 'all' / none)."""
    lab = deposition_label(v)
    return ' ' + lab[0] if lab else ''


def standing_text(v):
    """' standing <= 1%/day' for a case's cap on the standing loss (setup key 'standing_max' -> optimizer
    objective.standing_max, % of the stored heat per day; empty for none)."""
    if v in (None, ''):
        return ''
    if not float(v) > 0:
        raise ValueError(f"standing_max must be a positive % of the stored heat per day, not {v!r}")
    return f" standing <= {float(v):g}%/day"


FIX_LABEL = {'avg_flux': ('flux', 'W/cm2')}        # case-name label and unit of a fixed design variable


def fix_text(fix):
    """' flux 10 W/cm2' for a case's fixed design variables (empty for none)."""
    out = ''
    for k, v in (fix or {}).items():
        lab, unit = FIX_LABEL.get(k, (k, ''))
        out += f" {lab} {float(v):g}" + (f" {unit}" if unit else '')
    return out


def fix_vars(inputs, fix):
    """The design_vars of `inputs` with each variable in `fix` ({name: value}, the value in the variable's own
    units as in design_vars, e.g. avg_flux in W/cm2) pinned there (lower bound = upper bound), so the optimizer
    searches every other variable. The value replaces the inputs' search range for that variable, so it may lie
    outside it, but not outside the model's range (the wider of optimize.DESIGN_VARS' and the inputs' bounds).
    ValueError: an unknown name, or a value outside that range."""
    from . import optimize as O
    dv = [list(v) for v in O.design_vars(O.merge(O.OPT_DEFAULTS, inputs or {}))]
    names = [v[0] for v in dv]
    default = {v[0]: v for v in O.DESIGN_VARS}
    for k, val in (fix or {}).items():
        if k not in names:
            raise ValueError(f"fix: unknown design variable {k!r} (design variables: {names})")
        v = dv[names.index(k)]
        x = float(round(float(val))) if v[3] else float(val)
        d = default.get(k, v)
        lo, hi = min(float(v[1]), float(d[1])), max(float(v[2]), float(d[2]))
        if not lo - 1e-9 <= x <= hi + 1e-9:
            raise ValueError(f"fix: {k} = {val:g} is outside the model's range [{lo:g}, {hi:g}] (optimize.DESIGN_VARS "
                             f"and the inputs cell's design_vars)")
        v[1] = v[2] = x
    return dv


def _setup_text(setup):
    """' 72 h cycle 20 h charge 10 h discharge flux 10 W/cm2 [tag]' for a case's setup keys (empty for none)."""
    setup = setup or {}
    out = ''
    if setup.get('cycle_hr'):
        out += f" {float(setup['cycle_hr']):g} h cycle"
    if setup.get('charge_hr'):
        out += f" {float(setup['charge_hr']):g} h charge"
    if setup.get('duration_hr'):
        out += f" {float(setup['duration_hr']):g} h discharge"
    if setup.get('charge_ratio'):
        out += f" charge:discharge {float(setup['charge_ratio']):g}:1"
    out += fix_text(setup.get('fix'))
    out += storage_text(setup.get('storage'))
    out += deposition_text(setup.get('deposition'))
    out += standing_text(setup.get('standing_max'))
    if setup.get('tag'):
        out += f" [{setup['tag']}]"
    elif setup.get('overrides'):
        out += ' [overrides]'
    return out


def case_name(scenario, price, P_rated=None, match=None, rte_target=None, setup=None):
    """Case label: '<scenario> <MW> MW $<price>/MWh' or, an RTE-target case, '<scenario> <MW> MW RTE <t>%',
    '<scenario> <MW> MW RTE max' (maximum-RTE case), then the setup (cycle, charge, discharge hours, [tag]) and
    the matched source."""
    rte = (None if rte_target is None else 'RTE max' if is_max(rte_target) else f"RTE {float(rte_target) * 100:g}%")
    return (f"{scenario or 'inputs'} " + (f"{P_rated / 1e6:g} MW " if P_rated else '')
            + (rte or f"${price:g}/MWh")
            + _setup_text(setup)
            + (f" matched to {os.path.basename(os.path.normpath(match))}" if match else ''))


def is_max(rte_target):
    """True for the maximum-RTE case's rte_target ('max')."""
    return isinstance(rte_target, str) and rte_target.strip().lower() == 'max'


def as_case(c):
    """A batch case as a dict: (scenario, price) -> dict(scenario, price); a dict as given. Dict keys:
    scenario, price, P_rated_MW (optional: overrides settings['rated_MW']), match (run folder: a matched
    case built from that run's optimum, thermal/matched.py), free_vars (matched case: the design variables
    still searched, default matched.FREE_VARS), heater_voltage (matched case: 'source' = the source's
    supply voltage, same heater element, default; 'case' = the case's scenario voltage), compare (run folder whose optimum the matched case's
    report compares against, e.g. the Pilot optimization).
    RTE-target cases (objective.mode 'min_capex': minimum capex + O&M opex at net RTE >= rte_target; no price):
      rte_target   net RTE target, a fraction (0.30 = 30%); 0 = the cheapest design, no target; 'max' = the
                   highest RTE the setup reaches (objective.mode 'max_rte'; capex reported). The batch
                   adds it by itself after the first target of a setup that no design reaches (run_max_rte)
    Setup keys (any case; on top of the cost scenario, so they win over it):
      cycle_hr     cycle length [h] (cycles_per_year = 8760 / cycle_hr, and the full-cycle check)
      charge_hr    design charge time [h]
      duration_hr  discharge duration at the rated power [h]
      charge_ratio charge time / discharge duration (charge_hr = charge_ratio x duration_hr; not with charge_hr)
                   hold = cycle - charge - discharge >= 0 is checked before the batch starts (cycle_hours);
                   a short or zero hold: the heaters are sized to charge in what the cycle leaves after the
                   discharge (optimize.charge_window)
      overrides    dict merged into the optimizer inputs after the scenario, e.g.
                   {'costs': {'cell_per_cm2': 0.5}, 'cells': {'efficiency': 0.50}}
      fix          design variables held at a value, every other one searched: {name: value} in the variable's
                   units, e.g. {'avg_flux': 10.0} (cell flux target 10 W/cm2); in the case name ('flux 10 W/cm2')
                   and run folder ('_flux10'). Cases that differ only in fix still seed each other (the seeds'
                   fixed variables moved onto this case's values), but each is its own setup for the RTE-target
                   skips and the maximum-RTE case. A sweep over a variable: one case per value
      storage      storage medium: 'carbon_block' (default; 'graphite' accepted) | 'petcoke_25mm' | 'petcoke_mix' |
                   'iso_graphite'
      deposition   where carbon deposits on the stick: 'all' (default) | 'bare' (none on the cells: no cell wear or
                   replacements, 'clean cells' in the case name) | 'none' (none on the stick, 'no deposition') |
                   'gas_director:<factor>' (gas director on the stick, thermal/gas_curtain.py: more bare area, a
                   curtain gap, blowers while discharging, deposit on the cells x factor; gas_director(0.1) makes
                   the string; 'gas director (cell deposit x0.1)' in the case name, '_gd0.1' in the run folder)
      standing_max cap on the standing loss (insulation + heater leads), % of the stored heat per day
                   (objective.standing_max; 'standing <= 1%/day' in the case name, '_sl1' in the run folder); wins
                   over the inputs cell's value. RTE leaves those losses out, so RTE-target and maximum-RTE cases
                   need a cap to size the insulation and the leads
      tag          short label for the case name and run folder, e.g. 'cell0.5' (recommended with overrides)"""
    if isinstance(c, dict):
        c = dict(c)
        c.setdefault('price', None)
        return c
    scenario, price = c
    return dict(scenario=scenario, price=float(price))


def case_setup(c):
    """The setup keys of a case (dict); storage 'carbon_block' (the default medium) is left out, so such a case
    matches one without the key (seeding, reuse of earlier runs)."""
    out = {k: c[k] for k in SETUP_KEYS if c.get(k) not in (None, '', {})
            and not (k == 'storage' and storage_key(c[k]) == BASE_STORAGE)
            and not (k == 'deposition' and deposition_key(c[k]) == 'all')}
    if 'deposition' in out:
        out['deposition'] = deposition_key(out['deposition'])
    return out


def cycle_hours(c, opt_inputs):
    """A case's operating cycle [h]: dict(cycle, charge, hold, discharge, cycles_per_year), the setup keys on
    top of opt_inputs (overrides of charge_hr / duration_hr / economics included). ValueError: charge_hr with
    charge_ratio, or charge + discharge longer than the cycle."""
    from . import optimize as O
    c = as_case(c)
    base = O.merge(O.merge(O.OPT_DEFAULTS, opt_inputs or {}), (opt_inputs or {}).get('overrides') or {})
    base = O.merge(base, c.get('overrides') or {})
    cyc = float(c['cycle_hr']) if c.get('cycle_hr') else 8760.0 / float(base['economics']['cycles_per_year'])
    dis = float(c.get('duration_hr') or base['duration_hr'])
    if c.get('charge_hr') and c.get('charge_ratio'):
        raise ValueError(f"case {c}: give charge_hr or charge_ratio, not both")
    ch = (float(c['charge_ratio']) * dis if c.get('charge_ratio')
          else float(c.get('charge_hr') or base['charge_hr']))
    hold = cyc - ch - dis
    if hold < -1e-9:
        raise ValueError(f"case {c}: charge {ch:g} h + discharge {dis:g} h is longer than the {cyc:g} h cycle")
    return dict(cycle=cyc, charge=ch, hold=max(hold, 0.0), discharge=dis, cycles_per_year=8760.0 / cyc)


def cycle_text(c, opt_inputs):
    """'168 h cycle = 50 h charge + 68 h hold + 50 h discharge (52.1 cycles/yr)'"""
    h = cycle_hours(c, opt_inputs)
    return (f"{h['cycle']:g} h cycle = {h['charge']:g} h charge + {h['hold']:g} h hold + {h['discharge']:g} h "
            f"discharge ({h['cycles_per_year']:.1f} cycles/yr)")


def check_cases(cases, opt_inputs):
    """Every case's cycle (cycle_hours) and fixed design variables (fix_vars) before a batch starts: ValueError
    on the first bad one."""
    for c in cases:
        cycle_hours(c, opt_inputs)
        c = as_case(c)
        if c.get('fix'):
            fix_vars(opt_inputs, c['fix'])
        storage_text(c.get('storage'))
        deposition_text(c.get('deposition'))
        standing_text(c.get('standing_max'))
        if (c.get('rte_target') is not None and not c.get('standing_max')
                and not ((opt_inputs or {}).get('objective') or {}).get('standing_max')):
            import warnings
            warnings.warn(f"case {c}: RTE-target / maximum-RTE case without standing_max: net RTE leaves the insulation "
                          "and heater-lead losses out, so nothing limits them (set the case key standing_max)")


# ---- reuse of earlier runs with the same inputs (settings['reuse_runs']) --------------------------------------
def _norm(v):
    """v with numbers as floats to 10 significant digits (50 == 50.0, 8760/168 computed either way)."""
    if isinstance(v, dict):
        return {str(k): _norm(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    try:
        return float(f"{float(v):.10g}")
    except (TypeError, ValueError):
        return str(v)


def _hash(obj):
    return hashlib.sha1(json.dumps(_norm(obj), sort_keys=True, default=str).encode()).hexdigest()[:16]


def _lead_settings(lead_table, no_price):
    """The lead table settings a case builds with (the loss-weight axis added in the capex modes)."""
    from . import heater_leads as HL
    lt_set = dict(lead_table or {})
    if no_price and not lt_set.get('w'):
        lt_set['w'] = list(HL.LEAD_W_GRID)
    return lt_set


def _lead_hash(st, lead_inputs, lead_table, no_price):
    d = dict(use=bool(st['use_lead_table']), inputs=lead_inputs,
             table=_lead_settings(lead_table, no_price) if st['use_lead_table'] else None)
    if st['use_lead_table'] and st.get('lead_table_file'):     # a given table: its content (older hashes unchanged)
        import hashlib
        with open(st['lead_table_file'], 'rb') as fh:
            d['file'] = hashlib.sha1(fh.read()).hexdigest()[:12]
    return _hash(d)


def inputs_key(opt):
    """The optimizer inputs that decide a run's result, as text: opt with the cost scenario and case overrides
    applied, without the run's bookkeeping (lead table file -> whether there is one, lead_w bounds taken from
    the table, value sources) and, in the capex modes, without the (unused) electricity price."""
    from . import optimize as O
    o = O.apply_scenario(copy.deepcopy(opt))
    for k in ('_sources', 'overrides'):
        o.pop(k, None)
    o['leads'] = dict(o.get('leads') or {}, table=bool((o.get('leads') or {}).get('table')))
    o['design_vars'] = [list(v) for v in O.design_vars(o) if v[0] != 'lead_w']
    ps = {k: v for k, v in (o.pop('powerstick', None) or {}).items() if v is not None}
    if ps:                                       # coolant override (2026-12-24); unset = as runs logged before it
        o['powerstick'] = ps
    h = o.get('heater') or {}                    # hairpin heater (2026-12-24): unset = as runs logged before it
    if h.get('type') is None:
        h.pop('type', None)
    if not h.get('hairpin'):
        h.pop('hairpin', None)
    c = o.get('costs') or {}
    if h.get('type') == 'tube' or (h.get('type') is None and c.get('cfc_per_kg') == O.OPT_DEFAULTS['costs']['cfc_per_kg']):
        c.pop('cfc_per_kg', None)
    if O.capex_modes(o):
        (o.get('economics') or {}).pop('elec_price', None)
    return json.dumps(_norm(o), sort_keys=True, default=str)


def _reuse_pool(st):
    """Run folders that may stand in for a case: [(run, inputs.json dict)] of RTE-target / maximum-RTE /
    electricity-price runs (not matched cases), newest first. reuse_runs: True = every opt_runs/* folder; a list of folders / glob
    patterns; False = none."""
    from . import optimize as O
    spec = st.get('reuse_runs')
    if not spec:
        return []
    pats = ['opt_runs/*'] if spec is True else ([spec] if isinstance(spec, str) else list(spec))
    dirs = sorted({d for p in pats for d in glob.glob(p) if os.path.isfile(os.path.join(d, 'inputs.json'))},
                  key=lambda d: os.path.basename(os.path.normpath(d)), reverse=True)
    pool = []
    for d in dirs:
        try:
            with open(os.path.join(d, 'inputs.json')) as fh:
                inp = json.load(fh)
            if inp.get('opt') and not os.path.exists(os.path.join(d, 'matched.json')):
                pool.append((d, inp))
        except (OSError, ValueError):
            continue
    return pool


def find_reusable(c, base_cfg, opt_inputs, lead_inputs, lead_table, st, pool):
    """An earlier finished run of an RTE-target / maximum-RTE / electricity-price case with the same inputs (inputs_key; and the
    same YAML and lead table inputs when the run recorded them, runs from 2026-12-04 on) and the same model
    physics (optimize.MODEL_REV recorded in inputs.json; older runs have none and are never reused) ->
    (run, 'optimum' | 'no_feasible', note) or None. Finished = optimum.json, or (electricity-price run, which
    saves no optimum.json) its report was written, or (RTE-target run) its optimizer finished without a feasible
    design; a run still going or stopped part way is not used."""
    from . import optimize as O
    c = as_case(c)
    if not pool or c.get('match'):
        return None
    P = float(c['P_rated_MW']) * 1e6 if c.get('P_rated_MW') else case_P_rated(c['scenario'], opt_inputs, st)
    opt = O.build_opt(case_inputs(opt_inputs, c['scenario'], c.get('price'), P, c.get('rte_target'), case_setup(c)))
    opt = O.merge(opt, {'leads': {'table': 'lead_table.json' if st['use_lead_table'] else None}})   # as run_case
    key = inputs_key(opt)
    cfg_h = _hash(base_cfg)
    lead_h = _lead_hash(st, lead_inputs, lead_table, O.capex_modes(opt))
    for run, inp in pool:
        if inp.get('_key') is None:
            try:
                inp['_key'] = inputs_key(inp['opt'])
            except Exception:                        # noqa: BLE001
                inp['_key'] = ''
        if inp['_key'] != key:
            continue
        if (inp.get('de') or {}).get('nit') is None:     # its optimizer failed or was stopped: not a result
            continue
        if inp.get('model_rev') != O.MODEL_REV:         # made with other model physics (optimize.MODEL_REV)
            continue
        if inp.get('cfg_hash') not in (None, cfg_h) or inp.get('lead_hash') not in (None, lead_h):
            continue
        note = ('' if inp.get('cfg_hash') else
                ' (an older run: its YAML and lead inputs were not recorded, so they were not compared)')
        if os.path.exists(os.path.join(run, 'optimum.json')):
            return run, 'optimum', note
        if not O.capex_modes(inp['opt']) and glob.glob(os.path.join(run, 'report_*.docx')):
            return run, 'optimum', note
        if O.objective_mode(inp['opt']) == 'min_capex' and not any(r.get('feasible') for r in O.load_log(run)):
            return run, 'no_feasible', note
    return None


def _reused_result(run, kind, note, name, log):
    """The batch result of a reused run (as run_case returns it), with the log lines the batch report and the
    curves read."""
    from . import optimize as O
    _say(log, f"[{name}] reused: {run} ran these inputs before{note}; not run again")
    _say(log, f"[{name}] run folder {run}")
    out = dict(case=name, log_dir=run, reused=True, errors={})
    with open(os.path.join(run, 'inputs.json')) as fh:
        opt = json.load(fh)['opt']
    if kind == 'no_feasible':
        rows = O.load_log(run)
        top = max((r for r in rows if r.get('RTE') is not None and set(r.get('violations') or {}) <= {'rte'}),
                  key=lambda r: r['RTE'], default=None)
        out['errors']['results'] = 'no feasible design'
        out['no_feasible'] = dict(target=O.rte_floor(opt), max_RTE=top['RTE'] if top else None)
        _say(log, f"[{name}] no design reaches RTE {O.rte_floor(opt) * 100:.2f}%"
             + (f" (highest {top['RTE'] * 100:.2f}% among designs that meet every other constraint)" if top else ''))
        return out
    from . import rte_curve as RC
    b = RC.load_optimum(run)[2]                      # optimum.json, or (price run) the best feasible logged design
    reps = sorted(glob.glob(os.path.join(run, 'report_*.docx')))
    out['report'] = reps[-1] if reps else None
    out['best'] = dict(lifetime_cost=b.get('lifetime_cost'), obj_cost=O.obj_cost(b), capex_total=b['capex_total'],
                       capex0=b['capex0'], RTE=b['RTE'], N_ps=b.get('N_ps'), N_h=b.get('N_h'), layout=b.get('layout'),
                       RTE_cycle=None, rte_target=O.rte_floor(opt) if O.objective_mode(opt) == 'min_capex' else None,
                       trim_status=b.get('trim_status'), mode=O.objective_mode(opt))
    _say(log, f"[{name}] case done (reused): best ${O.obj_cost(b) / 1e6:,.2f}M "
              f"({'capex + O&M opex' if O.capex_modes(opt) else 'capex + opex'}), "
              f"RTE {b['RTE'] * 100:.2f}%" + (f" ({b['trim_status']})" if b.get('trim_status') else '')
              + f"; report {out['report']}")
    return out


def case_label(c, opt_inputs, settings=None):
    c = as_case(c)
    P = float(c['P_rated_MW']) * 1e6 if c.get('P_rated_MW') else case_P_rated(c['scenario'], opt_inputs, settings)
    return case_name(c['scenario'], c['price'], P, c.get('match'), c.get('rte_target'), case_setup(c))


def setup_key(c, opt_inputs, settings=None):
    """Cases with the same key share a setup (scenario, rating, cycle, overrides; any price or RTE target):
    the batch seeds a case from its earlier cases of the same key."""
    c = as_case(c)
    P = float(c['P_rated_MW']) * 1e6 if c.get('P_rated_MW') else case_P_rated(c['scenario'], opt_inputs, settings)
    return json.dumps(dict(scenario=str(c['scenario']).lower(), P=P, match=c.get('match'), **case_setup(c)),
                      sort_keys=True, default=str)


def seed_key(c, opt_inputs, settings=None):
    """setup_key without the fixed design variables: a case seeds from the batch's earlier cases of the same
    key, so the points of a sweep over a fixed variable seed each other."""
    return setup_key(dict(as_case(c), fix=None), opt_inputs, settings)


def case_inputs(opt_inputs, scenario, price, P_rated, rte_target=None, setup=None):
    """Optimizer inputs of a case: opt_inputs with the rating, cost scenario, price, the RTE target
    (objective mode 'min_capex') and the setup keys (as overrides, applied after the scenario)."""
    from . import optimize as O
    eco = {'cost_scenario': scenario}
    if price is not None:
        eco['elec_price'] = float(price)
    inputs = O.merge(opt_inputs, {'P_rated': P_rated, 'economics': eco})
    if is_max(rte_target):
        inputs = O.merge(inputs, {'objective': {'mode': 'max_rte', 'rte_target': None}})
    elif rte_target is not None:
        inputs = O.merge(inputs, {'objective': {'mode': 'min_capex', 'rte_target': float(rte_target)}})
    setup = setup or {}
    ov = O.merge(inputs.get('overrides') or {}, setup.get('overrides') or {})
    if setup.get('cycle_hr'):
        ov = O.merge(ov, {'economics': {'cycles_per_year': 8760.0 / float(setup['cycle_hr'])}})
    for k in ('charge_hr', 'duration_hr'):
        if setup.get(k):
            ov[k] = float(setup[k])
    if setup.get('charge_ratio'):                    # charge = ratio x the case's (or the inputs') duration
        if setup.get('charge_hr'):
            raise ValueError("give charge_hr or charge_ratio, not both")
        dis = float(setup.get('duration_hr') or O.merge(O.merge(O.OPT_DEFAULTS, inputs), inputs.get('overrides') or {})['duration_hr'])
        ov['charge_hr'] = float(setup['charge_ratio']) * dis
    if storage_key(setup.get('storage')) != BASE_STORAGE:   # storage medium (thermal/bed.py)
        ov = O.merge(ov, {'storage': {'material': storage_key(setup['storage'])}})
    dk = deposition_key(setup.get('deposition'))
    gd_on, gd_f = gas_director_factor(dk)
    if gd_on:                                        # gas director: full deposition, cell deposit x factor
        ov = O.merge(ov, {'gas_curtain': dict(enabled=True, **({} if gd_f is None else
                                                                {'cell_deposition_factor': gd_f}))})
    elif dk != 'all':                                # deposition.surfaces
        ov = O.merge(ov, {'deposition': {'surfaces': dk}})
    if ov:
        inputs = O.merge(inputs, {'overrides': ov})
    if setup.get('standing_max'):                    # cap on the standing loss [%/day]
        inputs = O.merge(inputs, {'objective': {'standing_max': float(setup['standing_max'])}})
    if setup.get('fix'):                             # fixed design variables: pinned (lower = upper bound)
        inputs = O.merge(inputs, {'design_vars': fix_vars(inputs, setup['fix'])})
    return inputs


def case_P_rated(scenario, opt_inputs, settings=None):
    """Plant AC rating [W] of a case: settings['rated_MW'][scenario] if listed, else opt_inputs['P_rated']."""
    from . import optimize as O
    by = {str(k).lower(): v for k, v in (dict(SETTINGS_DEFAULTS, **(settings or {}))['rated_MW'] or {}).items()}
    mw = by.get(str(scenario or '').lower())
    return float(mw) * 1e6 if mw is not None else float(opt_inputs.get('P_rated', O.OPT_DEFAULTS['P_rated']))


def _say(log, *a):
    msg = ' '.join(str(x) for x in a)
    print(msg, flush=True)
    if log:
        with open(log, 'a', encoding='utf-8') as fh:
            fh.write(time.strftime('%H:%M:%S ') + msg + '\n')


def _run_dir(opt, setup=None):
    """opt_runs/<time>_p<price> (or _rte<target x 1000>)_<scenario>_<MW>MW[_layout][_cyc<h>h...][_tag][_matched]"""
    from . import optimize as O
    p = opt['layout']['pattern']
    setup = setup or {}
    mode = O.objective_mode(opt)
    head = (f"_rte{O.rte_floor(opt) * 1000:.0f}" if mode == 'min_capex' else '_rtemax' if mode == 'max_rte'
            else f"_p{opt['economics']['elec_price']:.0f}")
    tail = ''.join(f"_{k[:3]}{float(setup[k]):g}h" for k in ('cycle_hr', 'charge_hr', 'duration_hr') if setup.get(k))
    if setup.get('charge_ratio'):
        tail += f"_cd{float(setup['charge_ratio']):g}"
    for k, v in (setup.get('fix') or {}).items():
        tail += f"_{FIX_LABEL.get(k, (k,))[0]}{float(v):g}"
    if storage_text(setup.get('storage')):
        tail += '_' + STORAGE_LABEL[str(setup['storage']).lower()][1]
    if deposition_text(setup.get('deposition')):
        tail += '_' + deposition_label(setup['deposition'])[1]
    if setup.get('standing_max'):
        tail += f"_sl{float(setup['standing_max']):g}"
    tag = str(setup.get('tag') or '').strip()
    if tag:
        tail += '_' + ''.join(ch if ch.isalnum() or ch in '.-' else '-' for ch in tag)
    return os.path.join('opt_runs', time.strftime('%Y%m%d_%H%M%S') + head
                        + (f"_{O.scenario_name(opt)}" if O.scenario_name(opt) else '')
                        + f"_{opt['P_rated'] / 1e6:g}MW"
                        + ('' if p == 'checkerboard' else '_' + (p if isinstance(p, str) else '-'.join(p)))
                        + tail
                        + (f"_{O.pinned(opt)['label']}" if O.pinned(opt) else ''))


def _figures(figs, opt, rows, best, base_cfg, say):
    """The results-cell figures: Pareto / capex breakdown, variable scatter, cell-flux band."""
    import numpy as np
    import matplotlib.pyplot as plt
    from . import optimize as O
    ok = [r for r in rows if r.get('feasible')]
    pool = [r for r in rows if 'capex_total' in r and set(r.get('violations') or {}) <= {'rte'}]
    front = O.pareto(rows)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    if pool:
        ax[0].scatter([r['RTE'] * 100 for r in pool], [r['capex_total'] / 1e6 for r in pool], s=8, alpha=.35,
                      label='feasible except RTE floor')
        ax[0].plot([r['RTE'] * 100 for r in front], [r['capex_total'] / 1e6 for r in front], 'o-', c='C3', ms=4,
                   label='Pareto front')
        if O.rte_floor(opt) > 0 or O.objective_mode(opt) != 'max_rte':
            ax[0].axvline(O.rte_floor(opt) * 100, c='k', ls=':', lw=.8,
                          label='this run RTE target' if O.objective_mode(opt) == 'min_capex' else 'this run RTE floor')
    ax[0].set_xlabel('net round-trip efficiency [%]'); ax[0].set_ylabel('capex + O&M opex [$M]')
    ax[0].grid(alpha=.3); ax[0].legend(fontsize=8); ax[0].set_title('Capex vs efficiency')
    if best:
        b = best[0]
        parts = {k.split(' (')[0]: v * (1 + opt['economics']['soft_cost_frac']) for k, v in b['capex_lines'].items()}
        parts['cell replacements'] = b['n_rep'] * b['rep_cost']
        parts['bare cleanings'] = b['n_clean'] * b['clean_cost']
        ax[1].barh(list(parts), np.array(list(parts.values())) / 1e6)
        ax[1].set_xlabel('$M incl. soft costs'); ax[1].invert_yaxis(); ax[1].grid(alpha=.3, axis='x')
        ax[1].set_title(f"Best: capex \\${b['capex0']/1e6:,.1f}M + O&M \\${(b['capex_total'] - b['capex0'])/1e6:,.1f}M, "
                        f"RTE {b['RTE']*100:.1f}% "
                        + (f"(energy lost {b.get('E_lost_life_MWh', float('nan')):,.0f} MWh over the life)"
                           if O.capex_modes(opt) else f"(+ electricity \\${b['loss_cost']/1e6:,.1f}M)"))
    plt.tight_layout()
    figs.keep('pareto_and_capex', 'Left: capex + O&M opex (cell replacements, cleanings) vs net round-trip efficiency '
                                  '(conversion only) of every feasible design, with the Pareto front. Right: capex '
                                  'breakdown of the optimum and its O&M opex (incl. soft costs).', fig=fig)
    plt.close(fig)
    if ok:
        keys = ['liner_side', 'ps_side', 'L', 'H_block', 'avg_flux', 'shade_thickness', 't_side', 't_top',
                'L_bot', 'T_max_C', 'T_min_C', 'swing'] + (['lead_w'] if any('lead_w' in r['design'] for r in ok) else [])
        fig, axs = plt.subplots(3, 5, figsize=(19, 10))
        v = np.array([O.obj_cost(r) for r in ok]) / 1e6
        ylab = 'capex + O&M opex [$M]' if O.capex_modes(opt) else 'capex + opex [$M]'
        e = np.array([r['RTE'] for r in ok]) * 100
        sc = None
        for a, k in zip(axs.flat, keys):
            sc = a.scatter([r['design'].get(k, r.get(k)) for r in ok], v, c=e, s=8, alpha=.6, cmap='viridis')
            a.set_xlabel(k); a.grid(alpha=.3)
        for a in axs.flat[len(keys):]:
            a.axis('off')
        fig.colorbar(sc, ax=axs.flat[-1], label='net RTE [%]')
        for a in axs[:, 0]:
            a.set_ylabel(ylab)
        plt.tight_layout()
        figs.keep('variable_scatter', f"Objective ({ylab.split(' [')[0]}) of every feasible design vs each "
                                      'optimized variable and the sizing outputs T_min and swing; color = net RTE. A '
                                      'tight lower edge means the variable matters; a flat one means it does not.', fig=fig)
        plt.close(fig)
    if best:
        r = best[0]
        cfg = O.design_cfg(base_cfg, r['design'], opt)
        cfg['heater']['area_ratio'] = r.get('heater_area_ratio', cfg['heater'].get('area_ratio'))
        cfg['storage']['T_min'] = r['T_min_C'] + C2K
        cfg['storage']['block_temp_range'] = r['swing']
        cfg['storage']['volume_factor'] = r['volume_factor']
        m, run, _, fm = O._discharge(cfg, opt, deposition=False)
        ps = m.powerstick
        A = 4 * ps.width * ps.height * ps.f_cov * ps.f_active * 1e4
        t = run['time'] / 3600
        fig, ax = plt.subplots(1, 2, figsize=(14, 4))
        ax[0].plot(t, run['Q_cell'] / A, label='cell flux')
        ax[0].axhline(m.avg_flux, c='k', ls=':', label='target')
        ax[0].set_xlabel('time [h]'); ax[0].set_ylabel('W/cm2'); ax[0].grid(alpha=.3); ax[0].legend()
        ax[1].plot(t, run['f_shade'], c='C1'); ax[1].set_xlabel('time [h]'); ax[1].set_ylabel('shade closed fraction')
        ax[1].grid(alpha=.3)
        plt.tight_layout()
        figs.keep('flux_band', 'Clean discharge of the optimum (screening settings): cell flux vs the target, and the '
                               'shade closed fraction (1 = closed, 0 = fully open). The shades open fully at the end of '
                               'the discharge by construction (shade-open sizing).', fig=fig)
        plt.close(fig)


# maximum-RTE case: variables whose bound side raises RTE (linear fit over the top-RTE designs of the NOAK 25 MW
# runs of 2026-12-01: lower flux, longer sticks, deeper bottom stack, thicker insulation; heater leads at the
# lowest-loss end); the corner design is one member of the first population, the search does the rest
RTE_CORNER = {'avg_flux': 'min', 'L': 'max', 'L_bot': 'max', 't_side': 'max', 't_top': 'max', 'lead_w': 'max'}


def rte_corner(seed_rows, opt):
    """The highest-RTE seed design (feasible apart from its RTE floor) with the RTE_CORNER variables at their
    RTE side of this run's bounds (pinned ones kept). -> x (this run's design vector) or None"""
    import numpy as np
    from . import optimize as O
    ok = [r for r in seed_rows or [] if r.get('design') and r.get('RTE') is not None
          and set(r.get('violations') or {}) <= {'rte'}]
    if not ok:
        return None
    top = max(ok, key=lambda r: r['RTE'])
    try:
        x = O.encode(top['design'], opt)
    except (KeyError, TypeError, ValueError):
        return None
    b = np.array(O.var_bounds(opt), float)
    x = np.clip(x, b[:, 0], b[:, 1])
    names = [v[0] for v in O.design_vars(opt)]
    for k, side in RTE_CORNER.items():
        if k in names:
            i = names.index(k)
            x[i] = b[i, 0] if side == 'min' else b[i, 1]
    integ = O.var_integrality(opt)
    x[integ] = np.round(x[integ])
    return x


def near_max_pick(rows, verified, base_cfg, opt, window=0.002, n_cand=6, fidelity=None, workers=8, say=print):
    """Maximum-RTE case's optimum at detailed settings: candidates = the n_cand cheapest logged designs within
    window (0.002 = 0.2 point) of the highest RTE found (screening) and the checked top designs (verified); all at
    detailed settings (in parallel); the best by the case's objective (O.obj_rank: RTE with a very weak capex
    weight) wins, so a design a hair below the top but far cheaper beats the very top. -> the chosen detailed
    result (with x, x_names, trim_status 'max RTE', fidelity, max_rte_found / max_rte_capex: the highest
    detailed RTE among the candidates and its capex) or None"""
    from . import optimize as O
    from . import rte_target as RT
    feas = [r for r in rows if r.get('feasible') and r.get('RTE') is not None]
    if not feas:
        return None
    hi = max(r['RTE'] for r in feas)
    done = [rv for _, rv in verified or []]
    seen = {json.dumps(rv.get('design'), sort_keys=True, default=str) for rv in done}
    new = []
    for r in sorted([r for r in feas if r['RTE'] >= hi - window], key=lambda r: r['capex_total']):
        k = json.dumps(r['design'], sort_keys=True, default=str)
        if k not in seen:
            seen.add(k)
            new.append(r['design'])
        if len(new) >= n_cand:
            break
    if not done:                                     # no verify step: the highest-RTE design too
        new.append(max(feas, key=lambda r: r['RTE'])['design'])
    done += RT._eval_many(new, base_cfg, opt, fidelity or O.DETAILED, workers)
    det = [r for r in done if r.get('feasible') and r.get('RTE') is not None]
    if not det:
        say("maximum-RTE pick: no candidate feasible at detailed settings")
        return None
    top = max(det, key=lambda r: r['RTE'])
    pick = min(det, key=O.obj_rank)
    say(f"maximum-RTE pick (detailed settings, {len(det)} candidates within {window * 100:.1f} point of the top "
        f"{hi * 100:.2f}% at screening): RTE {pick['RTE'] * 100:.2f}%, capex + O&M opex ${pick['capex_total'] / 1e6:,.2f}M; "
        f"highest RTE {top['RTE'] * 100:.2f}% at ${top['capex_total'] / 1e6:,.2f}M")
    return dict(pick, x=[float(v) for v in O.encode(pick['design'], opt)], x_names=[v[0] for v in O.design_vars(opt)],
                trim_status='max RTE', fidelity='detailed', max_rte_found=top['RTE'], max_rte_capex=top['capex_total'])


def run_case(scenario, price, base_cfg, opt_inputs, lead_inputs, lead_table, settings=None, seed_rows=None,
             log=None, P_rated=None, match=None, free_vars=None, compare=None, heater_voltage=None,
             rte_target=None, setup=None):
    """One case of the batch (see the module docstring). P_rated [W]: overrides settings['rated_MW'].
    match: run folder: a matched case (thermal/matched.py): the plant built from that run's optimum (its
    design except free_vars, its sizing, heater and layout pinned), free_vars searched by the optimizer;
    compare: a run folder whose optimum the report sets beside it. rte_target: an RTE-target case (minimum
    capex + O&M opex at net RTE >= rte_target; price None); 'max': the maximum-RTE case. setup: the case's setup
    keys (as_case). -> dict(log_dir, report, best, error per step, no_feasible (an RTE-target case that no
    design reached))"""
    import matplotlib
    import matplotlib.pyplot as plt
    from . import optimize as O
    from . import heater_leads as HL
    from . import report as R
    st = dict(SETTINGS_DEFAULTS, **(settings or {}))
    P_rated = float(P_rated) if P_rated else case_P_rated(scenario, opt_inputs, st)
    setup = dict(setup or {})
    if setup.get('cycle_hr'):                        # the full-cycle check runs the case's cycle
        st['cycle_hr'] = float(setup['cycle_hr'])
    name = case_name(scenario, price, P_rated, match, rte_target, setup)
    out = dict(case=name, errors={})
    inputs = case_inputs(opt_inputs, scenario, price, P_rated, rte_target, setup)
    t_case = time.perf_counter()

    def step(label, fn):
        t0 = time.perf_counter()
        _say(log, f"[{name}] {label} ...")
        try:
            v = fn()
            _say(log, f"[{name}] {label}: done ({(time.perf_counter() - t0) / 60:.1f} min)")
            return v
        except Exception as e:                       # noqa: BLE001
            out['errors'][label] = f"{type(e).__name__}: {e}"
            _say(log, f"[{name}] {label}: FAILED {type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}")
            return None
        finally:
            plt.close('all')

    # matched case: the source run's optimum re-evaluated with today's code, then its design / sizing /
    # heater / layout pinned in the inputs
    matched = None
    if match:
        from . import matched as MT
        ref = step('source optimum re-evaluated (matched case)', lambda: MT.reference(match, base_cfg))
        if ref is None:
            return out
        r_ = ref['ref']
        _say(log, f"[{name}] source {match}: {r_.get('N_ps')} sticks + {r_.get('N_h')} heaters ({r_.get('layout')}), "
                  f"T_min {r_['T_min_C']:.0f} C, heater {r_['heater']['P_heater'] / 1e3:,.0f} kW, "
                  f"RTE {r_.get('RTE', float('nan')) * 100:.1f}% (logged {ref['row']['RTE'] * 100:.1f}%)")
        inputs = step('matched-case inputs', lambda: MT.matched_inputs(
            inputs, ref, base_cfg, free_vars=MT.FREE_VARS if free_vars is None else free_vars,
            heater_voltage=heater_voltage or MT.HEATER_VOLTAGE))
        if inputs is None:
            return out
        matched = dict(source_run=match, source_row=ref['row'], ref=ref['ref'],
                       source_scenario=O.scenario_name(ref['opt']), source_P_rated=ref['opt']['P_rated'],
                       compare_run=compare, compare_row=MT.compare_row(compare))
        seed_rows = None                             # the source run's designs do not fit the pinned bounds

    # finishing an earlier run (settings resume_dir, finish_runs): its inputs and optimizer log as they are, the
    # optimizer skipped; everything after it (verify, trim / pick, cycle, 2-D, leads, report) runs again
    resume = st.get('resume_dir')
    if resume:
        import types
        with open(os.path.join(resume, 'inputs.json')) as fh:
            rin = json.load(fh)
        opt = rin['opt']
        min_capex = O.objective_mode(opt) == 'min_capex'
        max_rte = O.objective_mode(opt) == 'max_rte'
        no_price = O.capex_modes(opt)
        if st['use_lead_table']:
            lead_table = _lead_settings(lead_table, no_price)
        log_dir = resume
        out['log_dir'] = log_dir
        dd = rin.get('de') or {}
        de = types.SimpleNamespace(nit=dd.get('nit'), message=dd.get('message'), fun=dd.get('fun'), x=dd.get('x') or [])
        _say(log, f"[{name}] finishing the run in {log_dir}: optimizer skipped ({dd.get('nit')} generations logged)")
    else:
        # 1-2. inputs and heater lead table
        opt = O.build_opt(inputs)
        min_capex = O.objective_mode(opt) == 'min_capex'
        max_rte = O.objective_mode(opt) == 'max_rte'
        no_price = O.capex_modes(opt)                    # min_capex or max_rte: no electricity price
        if min_capex:
            _say(log, f"[{name}] objective: minimum capex + O&M opex at net RTE >= {O.rte_floor(opt) * 100:.2f}% "
                      f"(trimmed to +{opt['objective']['rte_tol'] * 100:.2f} at detailed settings)")
        if max_rte:
            _say(log, f"[{name}] objective: maximum net RTE with a very weak capex weight "
                      f"(${1 / O.MAX_RTE_CAPEX_W / 1e6:,.0f}M = 1 point of RTE)")
        lead_table_in = lead_table
        if st['use_lead_table']:
            lead_table = _lead_settings(lead_table, no_price)   # the leads' capex vs loss range: no electricity price
            if st.get('lead_table_file'):                # a given table, used as it is (copied into the run folder)
                def _given():
                    with open(st['lead_table_file']) as fh:
                        t = HL.LeadTable(json.load(fh), st['lead_table_file'])
                    if no_price and not t.data['grid'].get('w'):
                        raise ValueError(f"lead_table_file {st['lead_table_file']} has no loss-weight axis (w), "
                                         "which a capex-mode case needs")
                    return t
                lt = step(f"lead table reused from {st['lead_table_file']}", _given)
            else:
                lt = step('lead table', lambda: HL.build_lead_table(base_cfg, inputs, lead_inputs, lead_table,
                                                                    force=st['rebuild_lead_table']))
            if lt is None:
                return out
            if no_price:                                 # lead_w spans the table's weights (within any narrower bounds)
                lo_w, hi_w = next((v[1], v[2]) for v in O.design_vars(opt) if v[0] == 'lead_w')
                w_ax = [float(w) for w in lt.data['grid']['w']]
                opt = O.with_lead_w(opt, max(lo_w, min(w_ax)), min(hi_w, max(w_ax)))
        else:
            lt = None
            opt = O.merge(opt, {'leads': {'table': None}})
            if no_price:                                 # leads not modeled: lead_w has no effect, pinned
                opt = O.with_lead_w(opt, 0.0, 0.0)
        log_dir = _run_dir(opt, setup)
        os.makedirs(log_dir, exist_ok=True)
        out['log_dir'] = log_dir
        if matched:
            with open(os.path.join(log_dir, 'matched.json'), 'w') as fh:
                json.dump(matched, fh, indent=1, default=str)
        if lt is not None:
            lt_path = os.path.join(log_dir, 'lead_table.json')
            with open(lt_path, 'w') as fh:
                json.dump(lt.data, fh, indent=1, default=float)
            opt = O.merge(opt, {'leads': {'table': lt_path, 'n_per_heater': lead_inputs.get('n_leads', 2)}})
        _say(log, f"[{name}] run folder {log_dir}")

        # 3. differential evolution
        gen = [0]
        t_run = time.perf_counter()

        def cb(xk, convergence, info):
            gen[0] += 1
            rows = O.load_log(log_dir)
            feas = [r for r in rows if r.get('feasible')]
            b = min(feas, key=O.obj_rank) if feas else None
            g = info.get('gain')
            _say(log, f"[{name}] gen {gen[0]:3d} {(time.perf_counter() - t_run) / 60:6.1f} min {len(rows)} designs  best "
                 + ('none feasible' if b is None else
                    f"RTE {b['RTE'] * 100:.2f}% (${O.obj_cost(b) / 1e6:,.2f}M, {b.get('layout')})" if max_rte else
                    f"${O.obj_cost(b) / 1e6:,.2f}M (RTE {b['RTE'] * 100:.2f}%, {b.get('layout')})")
                 + f"  diversity {info['diversity']:.3f}"
                 + (f"  gain/{st['stall_gens']} gen {g * 100:.2f}%" if g is not None else '')
                 + f"  convergence {convergence:.3f}")
            if info.get('stop'):
                _say(log, f"[{name}] optimizer {info['reason']}: stopping at generation {gen[0]}")

        d0 = O.design_from_cfg(base_cfg)                 # None: the optimizer YAML holds no design
        x0 = O.encode(d0, opt) if d0 else None
        if max_rte and seed_rows:                        # maximum-RTE case: a corner design in the first population
            x0 = rte_corner(seed_rows, opt)
            if x0 is not None:
                _say(log, f"[{name}] seeded with the highest-RTE seed design pushed to the RTE side of its bounds "
                          f"({', '.join(f'{k} {s}' for k, s in RTE_CORNER.items())})")
        de = step('optimizer', lambda: O.run_de(base_cfg, opt, log_dir, maxiter=st['maxiter'], popsize=st['popsize'],
                                                 workers=st['workers'], seed=st['seed'], x0=x0, callback=cb,
                                                 seed_rows=seed_rows or None, stall_gens=st['stall_gens'],
                                                 stall_tol=st['stall_tol'], min_gen=st['min_gen'],
                                                 nofeas_gens=st.get('nofeas_gens', 0) if min_capex else 0,
                                                 **({'seed_frac': float(st['seed_frac'])}
                                                    if st.get('seed_frac') is not None else {})))
        with open(os.path.join(log_dir, 'inputs.json'), 'w') as fh:
            json.dump(dict(opt=opt, base_yaml=st['yaml_path'], batch_case=name, case_setup=setup, rte_target=rte_target,
                           cfg_hash=_hash(base_cfg), lead_hash=_lead_hash(st, lead_inputs, lead_table_in, no_price),
                           model_rev=O.MODEL_REV,
                           de=dict(fun=None if de is None else float(de.fun),
                                   x=[] if de is None else [float(v) for v in de.x],
                                   nit=None if de is None else int(de.nit),
                                   message=None if de is None else str(de.message),
                                   best=[] if de is None or not hasattr(de, 'stall') else de.stall.best,
                                   diversity=[] if de is None or not hasattr(de, 'stall') else de.stall.diversity)),
                      fh, indent=1, default=str)

        if de is None:                                   # a partial search is not a result: no trim, report or reuse
            _say(log, f"[{name}] the optimizer failed (see above): case stopped, no results from a partial search")
            return out
        _say(log, f"[{name}] optimizer ended after {de.nit} generations: {de.message}")

    # 4. results and figures
    rows = O.load_log(log_dir)
    ok = [r for r in rows if r.get('feasible')]
    best = sorted(ok, key=O.obj_rank)[:10]
    _say(log, f"[{name}] {len(rows)} designs, {len(ok)} feasible, {sum('error' in r for r in rows)} failed")
    if not best:
        out['errors']['results'] = 'no feasible design'
        if min_capex:                                # the target is out of reach for this setup
            top = max((r for r in rows if r.get('RTE') is not None and set(r.get('violations') or {}) <= {'rte'}),
                      key=lambda r: r['RTE'], default=None)
            out['no_feasible'] = dict(target=O.rte_floor(opt), max_RTE=top['RTE'] if top else None)
            _say(log, f"[{name}] no design reaches RTE {O.rte_floor(opt) * 100:.2f}%"
                 + (f" (highest {top['RTE'] * 100:.2f}% among designs that meet every other constraint)" if top else ''))
        return out
    for p, v in O.layout_bests(rows).items():
        _say(log, f"[{name}]   {p:13s} ${v['obj_cost'] / 1e6:8.2f}M  RTE {v['RTE'] * 100:5.2f}%  "
                  f"{v['N_ps']} sticks + {v['N_h']} heaters")
    figs = R.FigureStore()
    step('results figures', lambda: _figures(figs, opt, rows, best, base_cfg, lambda *a: _say(log, *a)))

    # 5. detailed check of the top designs
    verified = []
    if st['run_verify']:
        def verify():
            for r in best[:st['n_verify']]:
                verified.append((r, O.evaluate(r['design'], base_cfg, opt, fidelity=st['detailed_fidelity'] or O.DETAILED)))
        step('detailed check of the top designs', verify)

    # 5b. RTE trim (RTE-target cases): the optimum at detailed settings within [target, target + rte_tol]
    trim = None
    if min_capex and st.get('run_rte_trim', True):
        from . import rte_target as RT
        b_det = verified[0][1] if verified and verified[0][0] is best[0] else None
        trim = step('RTE trim (detailed)', lambda: RT.trim(
            rows, best[0], base_cfg, opt, log_dir=log_dir, fidelity=st['detailed_fidelity'] or O.DETAILED,
            workers=st['workers'], n_line=st.get('trim_n_line', 10), best_det=b_det,
            say=lambda m: _say(log, f"[{name}] {m}")))
        if trim and trim.get('row'):
            best = [trim['row']] + best              # the trimmed design is the optimum from here on
    # 5c. maximum-RTE case: the best of the near-top designs by the case's objective, at detailed settings
    if max_rte:
        pick = step('maximum-RTE pick (detailed)', lambda: near_max_pick(
            rows, verified, base_cfg, opt, window=st.get('max_rte_window', 0.002), n_cand=st.get('max_rte_n_cand', 6),
            fidelity=st['detailed_fidelity'] or O.DETAILED, workers=st['workers'],
            say=lambda m: _say(log, f"[{name}] {m}")))
        if pick:
            best = [pick] + best
    if no_price:                                     # the optimum for thermal/rte_curve.py
        with open(os.path.join(log_dir, 'optimum.json'), 'w') as fh:
            json.dump(O._jsonable(dict(best[0], trim_status=best[0].get('trim_status') or 'screening')), fh, default=str)

    # 6. full cycle of the optimum
    cy = None
    if st['run_cycle']:
        def cycle():
            from .cycle import run_cycle, plot_layout, plot_timeseries, plot_losses
            top = best[0]
            opt_det = O.merge(opt, {'fidelity': st['detailed_fidelity'] or O.DETAILED})
            cfg_top, kw = O.cycle_setup(base_cfg, top, opt_det)     # sized as the optimizer (or pinned)
            c = run_cycle(cfg_top, opt=opt_det, cycle_hr=st['cycle_hr'], verbose=False, **kw)
            for fn, key, cap in (
                    (plot_layout, 'cycle_layout', 'Optimum to scale: plan (sticks in square cavities with liner and '
                     'shade vanes, heaters in square cavities turned with them, in the run\'s layout pattern) and a '
                     'vertical section through a stick and its nearest heater; dashed circles = the annular cells the '
                     'model analyses.'),
                    (plot_timeseries, 'cycle_timeseries', f"One {st['cycle_hr']:g} h cycle of the optimum (detailed settings, clean "
                     'cells): temperatures, powers per stick / heater, and cell flux with the shade position during '
                     'discharge.'),
                    (plot_losses, 'cycle_losses', 'Where the electricity bought in one cycle goes, as % of AC in '
                     '(detailed settings, clean cells).')):
                fig, _ = fn(c)
                figs.keep(key, cap, fig=fig)
                plt.close(fig)
            return c
        cy = step('full cycle of the optimum (detailed)', cycle)

    # 6b. 2-D plan-view temperature distribution of that cycle
    plan2d = None
    if cy is not None and st.get('run_2D_thermal_distribution'):
        from . import plan2d as P2
        anim = bool(st.get('plan2d_animation'))
        plan2d = step('2-D plan-view temperature distribution',
                      lambda: P2.run_plan2d(cy, frame_dt_h=0.1 if anim else None, verbose=False))
        if plan2d:
            for ln in P2.summary(plan2d).splitlines():
                _say(log, f"[{name}] {ln}")
            if anim:
                base = os.path.join(log_dir, R.report_filename(opt, log_dir).replace('report_', 'plan2d_')[:-5])
                plan2d['animation'] = step('2-D animation', lambda: P2.animate(plan2d, base + '.mp4'))
                for c_ in plan2d['cases'].values():            # frames are large: not kept in memory
                    c_.pop('frames', None)

    # 6c. whole plant in 2-D (small plants)
    plant2d = None
    if cy is not None and st.get('run_2D_full_plant'):
        from . import plant2d as PL
        _why = PL.size_check(cy, st['plant2d_dx'])[1]
        if _why:
            _say(log, f"[{name}] {_why}")
        else:
            plant2d = step('2-D whole plant', lambda: PL.run_plant2d(cy, dx=st['plant2d_dx'], n_cycles=st['plant2d_cycles'],
                                                                     verbose=False))
            if plant2d:
                for ln in PL.summary(plant2d).splitlines():
                    _say(log, f"[{name}] {ln}")

    # 7. heater leads of the optimum
    lead_detail = None
    if st['run_lead_detail'] and O.lead_table(opt) is not None:
        def leads():
            dd = HL.lead_for_design(base_cfg, inputs, best[0], lead_inputs, lead_table, lt=O.lead_table(opt),
                                    verbose=False)
            dd['rank'] = 0
            return dd
        lead_detail = step('lead design of the optimum', leads)

    # 8. report
    def report():
        return R.write_report(log_dir, dict(
            opt=opt, opt_inputs=inputs, base_cfg=base_cfg, rows=rows, best=best, figs=figs,
            run=dict(RUN_DE=True, WORKERS=st['workers'], POPSIZE=st['popsize'], MAXITER=st['maxiter'], SEED=st['seed'],
                     BATCH_CASE=name),
            de=de, verified=verified or None, cycle=cy, plan2d=plan2d, lead_detail=lead_detail, lead_inputs=lead_inputs,
            matched=matched, plant2d=plant2d, trim=trim,
            lead_table_settings=lead_table, yaml_path=st['yaml_path'], notebook=st['notebook'],
            lead_table_source=st.get('lead_table_file'), lead_detail_auto=bool(st['run_lead_detail'])))
    out['report'] = step('report', report)
    b = best[0]
    out['best'] = dict(lifetime_cost=b['lifetime_cost'], obj_cost=O.obj_cost(b), capex_total=b['capex_total'],
                       capex0=b['capex0'], RTE=b['RTE'], N_ps=b['N_ps'],
                       N_h=b.get('N_h'), layout=b.get('layout'), RTE_cycle=getattr(cy, 'RTE', None),
                       rte_target=O.rte_floor(opt) if min_capex else None, trim_status=b.get('trim_status'),
                       mode=O.objective_mode(opt))
    _say(log, f"[{name}] case done in {(time.perf_counter() - t_case) / 3600:.2f} h: best ${O.obj_cost(b) / 1e6:,.2f}M "
              f"({'capex + O&M opex' if no_price else 'capex + opex'}), "
              f"RTE {b['RTE'] * 100:.2f}%" + (f" ({b['trim_status']})" if b.get('trim_status') else '')
              + f", {b['N_ps']} sticks + {b.get('N_h')} heaters ({b.get('layout')}); report {out.get('report')}")
    return out


def run_cases(cases, base_cfg, opt_inputs, lead_inputs, lead_table, settings=None, log=None):
    """Run every case [(scenario, price), ...] in order (see the module docstring).
    -> list of run_case results; a summary table is printed and logged at the end."""
    import matplotlib
    if 'ipykernel' not in sys.modules:             # separate process: no display needed
        matplotlib.use('Agg', force=False)
    from . import optimize as O
    st = dict(SETTINGS_DEFAULTS, **(settings or {}))
    check_cases(cases, opt_inputs)                   # every case's cycle before anything runs
    log = log or os.path.join('opt_runs', time.strftime('batch_%Y%m%d_%H%M%S.log'))
    os.makedirs(os.path.dirname(log) or '.', exist_ok=True)
    _say(log, f"batch of {len(cases)} cases: " + ', '.join(case_label(c, opt_inputs, st) for c in cases) + f"; log {log}")
    base_seed = [r for run in st['seed_runs'] for r in O.load_log(run)]
    results = []
    t0 = time.perf_counter()
    _keep_awake(True)
    try:
        _run_all(cases, base_cfg, opt_inputs, lead_inputs, lead_table, st, base_seed, results, log)
    finally:
        _keep_awake(False)
    _summary(results, t0, log)
    if st.get('batch_report', True):                 # batch summary report next to the log
        try:
            from . import batch_report as BR
            _say(log, f"batch summary report {BR.write_batch_report(log)}")
        except Exception as e:                       # noqa: BLE001
            _say(log, f"batch summary report FAILED: {type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}")
    return results


def _keep_awake(on):
    """Windows: stop the PC from going to sleep on idle while the batch runs (a closed lid or a manual
    sleep still pauses it)."""
    if os.name != 'nt':
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:                                # noqa: BLE001
        pass


def _run_all(cases, base_cfg, opt_inputs, lead_inputs, lead_table, st, base_seed, results, log):
    """The cases in order. An RTE-target case that no design reaches caps its setup: the setup's later
    cases with a target at or above it are skipped, and (run_max_rte) a maximum-RTE case of the setup runs
    right after it (once per setup, also when the list holds one)."""
    capped, maxed = {}, set()                        # setup key -> lowest unreachable target; max-RTE done
    pool = _reuse_pool(st)                           # earlier runs that may stand in for a case (reuse_runs)
    if pool:
        _say(log, f"reuse_runs: {len(pool)} earlier run folders checked for the same inputs")
    for k, c in enumerate(cases, 1):
        c = as_case(c)
        name = case_label(c, opt_inputs, st)
        key = setup_key(c, opt_inputs, st)
        rt = c.get('rte_target')
        _say(log, f"=== case {k}/{len(cases)}: {name} ===")
        if rt is not None and not is_max(rt) and key in capped and float(rt) >= capped[key]:
            why = f"no design of this setup reached RTE {capped[key] * 100:g}%"
            _say(log, f"[{name}] skipped: {why}")
            results.append(dict(case=name, setup_key=key, skipped=True, errors={'skipped': why}))
            continue
        if is_max(rt) and key in maxed:
            _say(log, f"[{name}] skipped: the setup's maximum-RTE case already ran")
            results.append(dict(case=name, setup_key=key, skipped=True, errors={'skipped': 'maximum RTE already run'}))
            continue
        r = _run_one(c, name, key, base_cfg, opt_inputs, lead_inputs, lead_table, st, base_seed, results, log, pool)
        if is_max(rt):
            maxed.add(key)
        if r.get('no_feasible') and rt is not None and not is_max(rt):
            capped[key] = min(capped.get(key, float('inf')), float(rt))
            if st.get('run_max_rte', True) and key not in maxed:
                cm = dict(c, rte_target='max')
                nm = case_label(cm, opt_inputs, st)
                _say(log, f"=== case {k}/{len(cases)} (added): {nm}: the highest RTE of the setup ===")
                _run_one(cm, nm, key, base_cfg, opt_inputs, lead_inputs, lead_table, st, base_seed, results, log, pool)
                maxed.add(key)


def _run_one(c, name, key, base_cfg, opt_inputs, lead_inputs, lead_table, st, base_seed, results, log, pool=None):
    """One case of _run_all (seeded from the batch's earlier cases of its setup), or an earlier run with the
    same inputs (pool: reuse_runs); appended to results."""
    from . import optimize as O
    try:
        got = find_reusable(c, base_cfg, opt_inputs, lead_inputs, lead_table, st, pool) if pool else None
    except Exception as e:                           # noqa: BLE001
        _say(log, f"[{name}] reuse check FAILED ({type(e).__name__}: {e}); running the case")
        got = None
    skey = seed_key(c, opt_inputs, st)
    if got:
        r = _reused_result(*got, name, log)
        r['setup_key'], r['seed_key'] = key, skey
        results.append(r)
        return r
    seed_rows = list(base_seed)
    if st['seed_previous'] and not c.get('match'):    # same setup: scenario, rating, cycle, overrides (any fix)
        for prev in results:
            if prev.get('log_dir') and prev.get('seed_key', prev.get('setup_key')) == skey:
                seed_rows += O.load_log(prev['log_dir'])
    try:
        r = run_case(c['scenario'], c.get('price'), base_cfg, opt_inputs, lead_inputs, lead_table, st,
                     seed_rows=seed_rows, log=log,
                     P_rated=float(c['P_rated_MW']) * 1e6 if c.get('P_rated_MW') else None,
                     match=c.get('match'), free_vars=c.get('free_vars'), compare=c.get('compare'),
                     heater_voltage=c.get('heater_voltage'), rte_target=c.get('rte_target'),
                     setup=case_setup(c))
    except Exception as e:                           # noqa: BLE001
        _say(log, f"case {name} FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        r = dict(case=name, errors={'case': repr(e)})
    r['setup_key'], r['seed_key'] = key, skey
    results.append(r)
    return r


def _summary(results, t0, log):
    _say(log, f"\nbatch done in {(time.perf_counter() - t0) / 3600:.1f} h")
    _say(log, f"{'case':28s} {'objective':>11s} {'capex':>9s} {'RTE':>7s} {'cycle RTE':>10s}  plant / run folder"
              "  (objective: capex + opex, or capex + O&M opex for RTE-target and maximum-RTE cases; "
              "capex = installed; RTE = conversion only, standing loss apart)")
    for r in results:
        b = r.get('best')
        if b:
            _say(log, f"{r['case']:28s} ${b.get('obj_cost', b['lifetime_cost']) / 1e6:9.2f}M ${b['capex0'] / 1e6:7.2f}M {b['RTE'] * 100:6.2f}% "
                      + (f"{b['RTE_cycle'] * 100:9.2f}%" if b.get('RTE_cycle') else f"{'-':>10s}")
                      + f"  {b['N_ps']} + {b['N_h']} {b['layout']}  {r.get('log_dir')}"
                      + (f"  (failed steps: {', '.join(r['errors'])})" if r.get('errors') else ''))
        elif r.get('skipped'):
            _say(log, f"{r['case']:28s} skipped ({r['errors'].get('skipped')})")
        else:
            nf = r.get('no_feasible') or {}
            _say(log, f"{r['case']:28s} no result ({r.get('errors')})"
                 + (f"; highest RTE reached {nf['max_RTE'] * 100:.2f}%" if nf.get('max_RTE') is not None else ''))


def launch(cases, base_cfg, opt_inputs, lead_inputs, lead_table, settings=None, path=None):
    """Start run_cases in a separate process (survives the notebook kernel); inputs saved to `path`.
    -> (subprocess.Popen, log path)"""
    import subprocess
    check_cases(cases, opt_inputs)                   # a bad cycle fails here, not hours into the batch
    stamp = time.strftime('%Y%m%d_%H%M%S')
    path = path or os.path.join('opt_runs', f'batch_{stamp}_inputs.json')
    log = os.path.join('opt_runs', f'batch_{stamp}.log')
    os.makedirs('opt_runs', exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(dict(cases=[as_case(c) for c in cases], base_cfg=base_cfg, opt_inputs=opt_inputs,
                       lead_inputs=lead_inputs, lead_table=lead_table, settings=settings or {}, log=log),
                  fh, indent=1, default=str)
    flags = 0
    if os.name == 'nt':
        # a hidden console that the pool's worker processes inherit. (DETACHED_PROCESS gave every worker
        # its own console window; closing one killed that worker and hung the pool's map for good.)
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    out = open(log.replace('.log', '_console.txt'), 'w')
    p = subprocess.Popen([sys.executable, '-u', '-m', 'thermal.batch', path], stdout=out, stderr=subprocess.STDOUT,
                         cwd=os.getcwd(), creationflags=flags)
    with open(log.replace('.log', '.pid'), 'w') as fh:            # for stop() after a kernel restart
        fh.write(str(p.pid))
    return p, log


def stop_command(pid):
    """Terminal command that stops a detached batch and all its worker processes."""
    return f"taskkill /PID {int(pid)} /T /F" if os.name == 'nt' else f"pkill -TERM -P {int(pid)}; kill {int(pid)}"


def stop(pid_or_log):
    """Stop a detached batch: its process id, or its log path (reads batch_<time>.pid); a queue: its
    queue_<time>.json path (stops the whole queue). -> output text."""
    import subprocess
    pid = pid_or_log
    if isinstance(pid_or_log, str) and not pid_or_log.isdigit():
        with open(re.sub(r'\.(log|json)$', '.pid', pid_or_log)) as fh:
            pid = fh.read().strip()
    r = subprocess.run(stop_command(pid), shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def latest_log(folder='opt_runs'):
    """Path of the newest batch log (e.g. to re-attach watch() after a kernel restart)."""
    import glob
    logs = sorted(glob.glob(os.path.join(folder, 'batch_*.log')), key=os.path.getmtime)
    return logs[-1] if logs else None


def _alive(proc=None, log=None):
    """True while the batch process runs (proc: its Popen; else the pid in batch_<time>.pid)."""
    if proc is not None:
        return proc.poll() is None
    try:
        with open(log.replace('.log', '.pid')) as fh:
            pid = int(fh.read().strip())
    except (OSError, ValueError):
        return False
    if os.name == 'nt':
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259                         # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def status(log, proc=None):
    """State of a detached batch from its log. -> dict(state 'running' | 'done' | 'stopped', text)
    (stopped = the process ended without finishing: killed or crashed)."""
    try:
        with open(log, encoding='utf-8') as fh:
            lines = [ln.rstrip('\n') for ln in fh]
    except OSError:
        lines = []
    try:
        t0 = os.path.getmtime(log.replace('.log', '.pid'))
    except OSError:
        t0 = None
    el = f"{(time.time() - t0) / 3600:.1f} h since launch" if t0 else ''
    done_i = next((i for i, ln in enumerate(lines) if 'batch done in' in ln), None)
    if done_i is not None:
        return dict(state='done', text=f"BATCH DONE ({time.strftime('%H:%M')} check)\n" + '\n'.join(lines[done_i:]))
    cases = [ln for ln in lines if '=== case ' in ln]
    finished = [ln for ln in lines if '] case done in' in ln or (' FAILED: ' in ln and ' case ' in ln and '[' not in ln)]
    gens = [ln for ln in lines if '] gen ' in ln]
    last = lines[-1] if lines else '(log empty)'
    alive = _alive(proc, log)
    head = ('RUNNING' if alive else 'STOPPED (process ended without finishing: killed or crashed)')
    txt = [f"{head}  {el}  (checked {time.strftime('%H:%M:%S')})",
           f"case: {cases[-1].split('=== ', 1)[-1].rstrip(' =') if cases else '-'}",
           f"last generation: {gens[-1] if gens else '-'}",
           f"last log line:   {last}"]
    if finished:
        txt += ['finished cases:'] + [f"  {ln}" for ln in finished]
    return dict(state='running' if alive else 'stopped', text='\n'.join(txt))


def watch(log, proc=None, every=30.0):
    """Live status of a detached batch in the notebook cell that calls it: a background thread re-reads
    the log every `every` s and updates one output block (the notebook stays usable; the batch process is
    not touched). Stops itself when the batch is done or stopped. -> the thread"""
    import threading
    from IPython.display import display
    h = display({'text/plain': status(log, proc)['text']}, raw=True, display_id=True)

    def loop():
        while True:
            s = status(log, proc)
            h.update({'text/plain': s['text']}, raw=True)
            if s['state'] != 'running':
                return
            time.sleep(every)

    th = threading.Thread(target=loop, daemon=True, name='batch-watch')
    th.start()
    return th


def finish_runs(batch_inputs, runs, log=None, settings=None):
    """Redo everything after the optimizer (detailed check, RTE trim / maximum-RTE pick, full cycle, 2-D, leads,
    report) of finished runs of a batch, from their logged designs: e.g. a report that failed, or one to rewrite
    with today's report code. batch_inputs: the batch's opt_runs/batch_<time>_inputs.json (its cases, YAML config,
    optimizer and lead inputs, settings); runs: run folders of that batch; settings: on top of the batch's.
    Results match the original only with the same model code (optimize.MODEL_REV). -> [run_case results]"""
    with open(batch_inputs) as fh:
        a = json.load(fh)
    st = {**SETTINGS_DEFAULTS, **(a.get('settings') or {}), **(settings or {})}
    cases = [as_case(c if isinstance(c, dict) else tuple(c)) for c in a['cases']]
    out = []
    for run in runs:
        with open(os.path.join(run, 'inputs.json')) as fh:
            rin = json.load(fh)
        c = next((c for c in cases if case_label(c, a['opt_inputs'], st) == rin.get('batch_case')), None)
        if c is None:
            raise ValueError(f"{run}: its case {rin.get('batch_case')!r} is not in {batch_inputs}")
        out.append(run_case(c['scenario'], c.get('price'), a['base_cfg'], a['opt_inputs'], a['lead_inputs'],
                            a['lead_table'], dict(st, resume_dir=run), log=log,
                            P_rated=float(c['P_rated_MW']) * 1e6 if c.get('P_rated_MW') else None,
                            rte_target=c.get('rte_target'), setup=case_setup(c)))
    return out


def launch_queue(batches, base_cfg, opt_inputs, lead_inputs, lead_table, settings=None):
    """Several batches one after the other in ONE separate process (survives the notebook kernel), each with its
    own log opt_runs/batch_<time>_q<k>_<name>.log, its summary report and its run folders, as if launched one by
    one. batches: [(name, cases)] or [dict(name=..., cases=[...], settings={...})] (a batch's settings go on top
    of `settings`). Every case of every batch is checked before anything starts. A batch that crashes is logged
    and the queue goes on with the next. The inputs go to opt_runs/queue_<time>.json; stop the whole queue with
    stop(<that path>) or stop_command(pid). -> (subprocess.Popen, queue path)"""
    import subprocess
    stamp = time.strftime('%Y%m%d_%H%M%S')
    items = []
    for k, b in enumerate(batches, 1):
        b = b if isinstance(b, dict) else dict(name=b[0], cases=b[1])
        cases = [as_case(c) for c in b['cases']]
        if not cases:
            raise ValueError(f"queue batch {k} ({b.get('name')}): no cases")
        check_cases(cases, opt_inputs)
        name = re.sub(r'[^A-Za-z0-9-]+', '-', str(b.get('name') or f'batch{k}')).strip('-')
        items.append(dict(name=name, cases=cases, settings=dict(settings or {}, **(b.get('settings') or {})),
                          log=os.path.join('opt_runs', f'batch_{stamp}_q{k}_{name}.log')))
    os.makedirs('opt_runs', exist_ok=True)
    path = os.path.join('opt_runs', f'queue_{stamp}.json')
    with open(path, 'w') as fh:
        json.dump(dict(batches=items, base_cfg=base_cfg, opt_inputs=opt_inputs, lead_inputs=lead_inputs,
                       lead_table=lead_table), fh, indent=1, default=str)
    flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else 0
    out = open(path.replace('.json', '_console.txt'), 'w')
    p = subprocess.Popen([sys.executable, '-u', '-m', 'thermal.batch', '--queue', path], stdout=out,
                         stderr=subprocess.STDOUT, cwd=os.getcwd(), creationflags=flags)
    with open(path.replace('.json', '.pid'), 'w') as fh:
        fh.write(str(p.pid))
    return p, path


def run_queue(path):
    """Run the batches of a queue file (launch_queue) in order, in this process."""
    with open(path) as fh:
        a = json.load(fh)
    for b in a['batches']:
        with open(b['log'].replace('.log', '.pid'), 'w') as fh:      # status() / watch() / stop() per batch
            fh.write(str(os.getpid()))
        t0 = time.perf_counter()
        try:
            run_cases([c if isinstance(c, dict) else tuple(c) for c in b['cases']], a['base_cfg'], a['opt_inputs'],
                      a['lead_inputs'], a['lead_table'], b['settings'], log=b['log'])
        except Exception:
            _say(b['log'], f"batch FAILED:\n{traceback.format_exc()}")
            _say(b['log'], f"batch done in {(time.perf_counter() - t0) / 3600:.1f} h (FAILED, see above); "
                           f"the queue goes on with the next batch")


def queue_status(path, proc=None):
    """State of a queue (launch_queue). -> dict(state 'running' | 'done' | 'stopped', text): one line per batch
    (queued / running / done / stopped) and the running batch's status()."""
    with open(path) as fh:
        a = json.load(fh)
    alive = proc.poll() is None if proc is not None else _alive(log=path.replace('.json', '.log'))
    rows, cur = [], None
    for k, b in enumerate(a['batches'], 1):
        if os.path.exists(b['log']):
            s = status(b['log'])
            st = s['state']
            if st == 'running':
                cur = s
        else:
            st = 'queued' if alive else 'not run'
        rows.append(f"  {k}/{len(a['batches'])} {b['name']}: {st} ({len(b['cases'])} cases) {b['log']}")
    try:
        el = f"{(time.time() - os.path.getmtime(path.replace('.json', '.pid'))) / 3600:.1f} h since launch"
    except OSError:
        el = ''
    done = all(os.path.exists(b['log']) and status(b['log'])['state'] == 'done' for b in a['batches'])
    state = 'running' if alive else ('done' if done else 'stopped')
    head = {'running': 'QUEUE RUNNING', 'done': 'QUEUE DONE',
            'stopped': 'QUEUE STOPPED (process ended before every batch finished)'}[state]
    txt = [f"{head}  {el}  (checked {time.strftime('%H:%M:%S')})"] + rows
    if cur:
        txt += ['', 'running batch:', cur['text']]
    return dict(state=state, text='\n'.join(txt))


def watch_queue(path, proc=None, every=30.0):
    """Live queue_status in the calling notebook cell (background thread, like watch). -> the thread"""
    import threading
    from IPython.display import display
    h = display({'text/plain': queue_status(path, proc)['text']}, raw=True, display_id=True)

    def loop():
        while True:
            s = queue_status(path, proc)
            h.update({'text/plain': s['text']}, raw=True)
            if s['state'] != 'running':
                return
            time.sleep(every)

    th = threading.Thread(target=loop, daemon=True, name='queue-watch')
    th.start()
    return th


def latest_queue(folder='opt_runs'):
    """Path of the newest queue file (to re-attach watch_queue after a kernel restart)."""
    qs = sorted(glob.glob(os.path.join(folder, 'queue_*.json')), key=os.path.getmtime)
    return qs[-1] if qs else None


if __name__ == '__main__':
    import warnings
    warnings.simplefilter('ignore')
    if sys.argv[1] == '--queue':
        run_queue(sys.argv[2])
        sys.exit(0)
    if sys.argv[1] == '--finish':                 # --finish <batch inputs.json> <log> <run> [<run> ...]
        import matplotlib
        matplotlib.use('Agg')
        finish_runs(sys.argv[2], sys.argv[4:], log=sys.argv[3])
        _say(sys.argv[3], 'finish done')
        sys.exit(0)
    with open(sys.argv[1]) as fh:
        a = json.load(fh)
    run_cases([c if isinstance(c, dict) else tuple(c) for c in a['cases']], a['base_cfg'], a['opt_inputs'], a['lead_inputs'], a['lead_table'],
              a.get('settings'), log=a.get('log'))
