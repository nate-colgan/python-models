"""Word (.docx) report of an optimizer run (tinless system optimizer.ipynb).

    FIGS = FigureStore()                  # in the setup cell
    ...; FIGS.keep('pareto', 'caption')   # after each figure, before plt.show()
    write_report(LOG_DIR, dict(opt=..., opt_inputs=..., base_cfg=..., rows=..., best=..., ...))

Writes <run dir>/report_<SCENARIO>_<MW>MW_p<price>_<run date>.docx (figures embedded), <run dir>/figures/*.png and
<run dir>/report_inputs.json (everything needed to rerun). Needs python-docx.
"""
import datetime as _dt
import io
import json
import math
import os
import re
import subprocess
import sys

import numpy as np
from .heater import describe as _heater_describe
from .cycle import hcav_text as _cycle_hcav

INCH = 0.0254
C2K = 273.15


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
class FigureStore:
    """Keeps a PNG of each notebook figure (rendered when kept, so plt.show() closing the
    figure does not matter). Re-keeping a name replaces it, so re-running a cell is fine."""

    def __init__(self):
        self.items = {}

    def keep(self, name, caption='', fig=None, dpi=150):
        import matplotlib.pyplot as plt
        fig = fig or plt.gcf()
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
        self.items[name] = dict(caption=caption, png=buf.getvalue())

    def __len__(self):
        return len(self.items)


# --------------------------------------------------------------------------
# Descriptions of the non-optimized inputs (thermal.optimize.OPT_DEFAULTS keys)
# --------------------------------------------------------------------------
DESC = {
    'leads.table': ('', 1, 'heater lead table (heater_leads.build_lead_table): lead cost and losses interpolated per design; None = leads not modeled'),
    'leads.n_per_heater': ('', 1, 'current leads per heater (supply + return)'),
    'P_rated': ('MW', 1e-6, 'plant AC export power'),
    'duration_hr': ('h', 1, 'discharge duration at P_rated (energy target, enforced on clean performance)'),
    'charge_hr': ('h', 1, 'design charge time: heater power, then heater cavity, sized to meet it'),
    'economics.eta_out': ('-', 1, 'DC -> AC inverter efficiency'),
    'economics.eta_in': ('-', 1, 'AC -> heater supply efficiency'),
    'economics.cycles_per_year': ('1/yr', 1, 'cycles per year (8760 h / cycle length; cycle = charge + hold + discharge)'),
    'economics.lifetime_yr': ('yr', 1, 'plant life'),
    'economics.discount_rate': ('-', 1, 'real discount rate for the opex (present value at the start of operation)'),
    'economics.soft_cost_frac': ('-', 1, 'soft costs (tax, freight, EPC) added to all capex'),
    'economics.elec_price': ('$/MWh', 1, 'one price for charge and discharge: the electricity opex (energy lost)'),
    'objective.rte_min': ('-', 1, 'optional floor on net RTE (0 = none; lifetime_cost mode)'),
    'objective.mode': ('', 1, "'lifetime_cost': capex + opex (O&M + energy lost at elec_price); 'min_capex': capex + "
                              "O&M opex at an RTE target; 'max_rte': the highest RTE (capex reported)"),
    'deposition.surfaces': ('', 1, "where carbon deposits on the stick: 'all', 'bare' (cells clean) or 'none'"),
    'gas_curtain.enabled': ('', 1, 'gas director on the stick (thermal/gas_curtain.py): more bare area, a curtain gap, '
                                   'blowers while discharging, less deposit on the cells'),
    'gas_curtain.cell_deposition_factor': ('-', 1, 'gas director: deposit on the cells / without it (bare area unchanged)'),
    'objective.rte_target': ('-', 1, 'min_capex mode: net RTE target (the design must reach it)'),
    'objective.rte_tol': ('-', 1, 'min_capex mode: the optimum is trimmed to RTE in [target, target + rte_tol] at detailed settings'),
    'costs.cell_per_cm2': ('$/cm2', 1, 'cells, per cm2 of cell-covered stick face (also each replacement)'),
    'costs.stick_per_m': ('$/m', 1, 'powerstick, per m of length'),
    'costs.stick_fixed': ('$', 1, 'powerstick, fixed per stick'),
    'economics.cost_scenario': ('', 1, 'cost scenario (thermal/cost_scenarios.py) applied over the inputs; '
                                       'None = inputs as written'),
    'costs.iso_graphite_per_kg': ('$/kg', 1, 'iso-molded graphite: support columns and heaters (None = input-file '
                                             'column_graphite_per_kg)'),
    'costs.heater_fixed': ('$', 1, 'heater, fixed per heater (machining, terminals, assembly, install)'),
    'costs.heater_graphite_per_kg': ('$/kg', 1, 'heater element graphite (None = iso_graphite_per_kg)'),
    'tank_costs.storage_graphite_per_kg': ('$/kg', 1, 'storage carbon block (pass-through line)'),
    'tank_costs.steel_per_t': ('$/t', 1, 'tank shell, bottom, roof steel, field-erected'),
    'tank_costs.deck_per_t': ('$/t', 1, 'deck trusses'),
    'tank_costs.structural_steel_per_kg': ('$/kg', 1, 'bearing plates, fabricated'),
    'tank_costs.thermax_per_kg': ('$/kg', 1, 'Thermax insulation (side, top, bottom)'),
    'tank_costs.oxide_per_kg': ('$/kg', 1, 'oxide posts under the graphite columns'),
    'tank_costs.gas_tight_fixed': ('$', 1, 'gas tightness, nozzles, gas holder'),
    'tank_costs.per_penetration': ('$', 1, 'per stick + heater roof penetration'),
    'tank_costs.tie_grid': ('$', 1, 'column tie grid, per column'),
    'tank_costs.floor_per_m2': ('$/m2', 1, 'floor plate upgrade, fins, welds'),
    'tank_costs.slab_per_m2': ('$/m2', 1, 'HT concrete slab, rails, firebrick caps'),
    'tank_costs.cellular_glass_per_m2': ('$/m2', 1, 'cellular glass'),
    'tank_costs.mat_per_m3': ('$/m3', 1, 'structural mat'),
    'tank_costs.fans_per_m3s': ('$/(m3/s)', 1, 'floor-cooling fans, louvres, exhaust, controls'),
    'costs.charge_electrics_per_kW': ('$/kW', 1, 'heater power supply (placeholder)'),
    'costs.inverter_per_kW': ('$/kW', 1, 'inverters, sized on peak plant AC output'),
    'costs.heat_rejection_per_kWth': ('$/kWth', 1, 'dry coolers, sized on peak stick heat rejection'),
    'costs.bare_clean_per_stick': ('$', 1, 'per stick per bare-area cleaning (count tracked)'),
    'costs.interconnect_per_kW': ('$/kW', 1, 'grid connection on max(peak charge, peak output) AC (placeholder)'),
    'costs.liner_wall_per_m2': ('$/m2', 1, 'liner walls, 4 x side x L'),
    'costs.liner_floor_per_m2': ('$/m2', 1, 'CFC liner floor'),
    'costs.liner_floor_area_factor': ('-', 1, 'CFC area = factor x side^2 (extra covers upper features)'),
    'costs.shade_rgf_per_m3': ('$/m3', 1, 'RGF shade vanes, 8 per stick, full block height (placeholder)'),
    'costs.shade_axle_per_m': ('$/m', 1, 'graphite / CFC axle per vane (placeholder)'),
    'costs.shade_axle_extra': ('m', 1, 'axle length above the top insulation'),
    'costs.shade_drive': ('', 1, "'linkage': 1 motor + linkage per stick, 'per_vane': 1 motor per vane"),
    'costs.shade_motor': ('$', 1, 'per motor incl. driver (placeholder)'),
    'costs.shade_linkage': ('$', 1, 'per stick, linkage drive (placeholder)'),
    'parasitics.heat_rejection_kWe_per_kWth': ('kWe/kWth', 1, 'dry-cooler fans + pumps per kW rejected'),
    'heater.voltage': ('V', 1, 'heater DC supply voltage at full power (element, current I = P / V, arc gap) of designs '
                               'without the heater_V design variable; None = input-file heater.voltage; scenarios: '
                               'Pilot 60, FOAK 80, NOAK 100 V'),
    'heater.voltage_var': ('', 1, 'True: the supply voltage is the design variable heater_V (added when not listed)'),
    'heater.voltage_override': ('V', 1, 'voltage study only: wins over heater.voltage'),
    'cells.efficiency': ('-', 1, 'TPV cell efficiency: a number = that flat efficiency (wins over cells.case); '
                                 'None = the cells.case model'),
    'cells.case': ('-', 1, 'TPV cell model: None = quadratic fit in the emitter (liner) temperature with the flux '
                           'derate; 2J_opt / 3J_opt = bandgap-optimized 2- / 3-junction cells for the design emitter '
                           "temperature; 2J_SS (= 2J_SS_bull) = 2-junction tandem on the cell contractor's model "
                           "(lookup table), 2J_SS_bear = her v4 model (scenarios: Pilot fit, FOAK 2J_SS, NOAK "
                           '2J_SS_bear)'),
    'powerstick.cooling_temp_C': ('C', 1, 'powerstick coolant temperature; None = the YAML powerstick.cooling_temp '
                                          '(scenarios: NOAK 40 C); not in the cell efficiency'),
    'cells.design_T_C': ('C', 1, '2J_opt / 3J_opt / 2J_SS design emitter temperature; None = the liner inner face at '
                                 "the design's target flux"),
    'cells.dEg': ('eV', 1, '2J_SS bottom-gap offset below the efficiency optimum (more power per cm2), -0.40..0'),
    'cells.table': ('-', 1, '2J_SS lookup table file; None = data/ss_tandem_2J.npz'),
    'deposition.model': ('-', 1, "deposit optics: 'film' (thin-film fits) or 'linear' (before 2026-12-30)"),
    'deposition.cell_replace_nm': ('nm', 1, 'film: replace cells when their deposit reaches this'),
    'deposition.bare_clean_nm': ('nm', 1, 'film: clean the bare area (gold; gas directors) at this deposit'),
    'deposition.cell_front': ('-', 1, "film: 'coated' (anti-reflection) or 'uncoated' cells"),
    'deposition.optical_factor': ('-', 1, 'film: multiplier on the deposit in the optics (graphite-like ~4)'),
    'deposition.rate_factor': ('-', 1, "film: multiplier on the rate model's deposit"),
    'deposition.tandem_factor': ('-', 1, 'film: f_dep multiplier for 2- and 3-junction cells'),
    'deposition.d_dead_nm': ('nm', 1, 'linear: deposit at which cells are dead (D = deposit / d_dead)'),
    'deposition.emis_end': ('-', 1, 'linear: bare / inactive area emissivity at D = 1'),
    'deposition.cell_replace_D': ('-', 1, 'linear: replace cells at this degradation'),
    'deposition.bare_clean_D': ('-', 1, 'linear: clean bare areas at this degradation'),
    'flux_band_tol': ('-', 1, '|flux / target - 1| within this counts as at target'),
    'sizing.tol_T': ('K', 1, 'shade-open sizing: shades open within this of T_min'),
    'sizing.tol_t': ('-', 1, 'shade-open sizing: and within this fraction of the duration'),
    'sizing.max_iter': ('', 1, 'shade-open sizing passes, max'),
    'sizing.swing_guess': ('K', 1, 'first guess of the swing'),
    'geometry.ps_liner_gap': ('m', 1, 'min powerstick -> liner clearance per side'),
    'geometry.heater_min_gap': ('m', 1, 'min heater -> cavity wall clearance (None = the larger of heater_gap_mech '
                                        'and the arc clearance V / heater_arc_V_per_in)'),
    'geometry.heater_gap_mech': ('m', 1, 'mechanical heater -> cavity wall clearance (expansion, bow, install)'),
    'geometry.heater_arc_V_per_in': ('V/in', 1, 'arcing breakdown across the heater gap: min gap = heater voltage / this'),
    'geometry.H_max': ('m', 1, 'block height upper bound'),
    'geometry.min_lower_zone': ('m', 1, 'block always this much taller than the stick (lower zone)'),
    'geometry.T_cap_C': ('C', 1, 'max block temperature'),
    'geometry.T_min_floor_C': ('C', 1, 'lowest allowed T_min (constraint)'),
    'geometry.min_wall': ('m', 1, 'min carbon block wall between neighboring cavities (constraint)'),
    'geometry.swing_min': ('C', 1, 'min block temperature swing (constraint)'),
    'geometry.swing_max': ('C', 1, 'max block temperature swing (constraint)'),
    'limits.D_tank_max': ('m', 1, 'max tank diameter (constraint)'),
    'limits.H_tank_max': ('m', 1, 'max tank height (constraint)'),
    'fidelity.dz': ('m', 1, 'block ring height (screening)'),
    'fidelity.nrad': ('', 1, 'radial block segments'),
    'fidelity.dt_scale': ('', 1, 'timestep multiplier (screening)'),
    'fidelity.vane_rays': ('', 1, 'rays per surface, vane view factors'),
    'fidelity.heater_ar_tol': ('', 1, 'heater cavity search tolerance'),
    'fidelity.newton_tol': ('', 1, 'radiation Newton tolerance (x max sigma T_w^4)'),
}
COST_GROUPS = ('costs', 'economics', 'tank_costs')        # shown with the cost results

# optimizer variable -> (design key, unit, scale, format)
VAR_PHYS = {
    'liner_side': ('liner_side', 'mm', 1e3, '.0f'),
    'ps_frac': ('ps_side', 'mm (powerstick side)', 1e3, '.0f'),
    'L': ('L', 'm', 1, '.2f'),
    'H_frac': ('H_block', 'm (block height)', 1, '.2f'),
    'avg_flux': ('avg_flux', 'W_t/cm2', 1, '.2f'),
    'shade_8th': ('shade_thickness', 'in', 1 / INCH, '.3f'),
    't_side': ('t_side', 'm', 1, '.2f'),
    't_top': ('t_top', 'm', 1, '.2f'),
    'L_bot': ('L_bot', 'm', 1, '.2f'),
    'T_max_C': ('T_max_C', 'C', 1, '.0f'),
}

# YAML keys the optimizer sets for every design (the YAML value is not used)
SET_BY_OPTIMIZER = {
    'end_time', 'storage.L', 'storage.block_height', 'storage.avg_flux', 'storage.duration_hr', 'storage.T_min',
    'storage.block_temp_range', 'storage.num_ax_segments', 'storage.num_rad_segments', 'storage.volume_factor',
    'powerstick.liner_side_len', 'powerstick.side_len', 'shade.thickness', 'tank.t_side', 'tank.t_top', 'tank.L_bot',
    'tank.P_rated', 'tank.duration_hr', 'heater.area_ratio', 'radiation.vane_rays', 'radiation.vf_cache_dir',
}

ASSUMPTIONS = [
    "Each stick and each heater is analyzed as an annulus of carbon block with an adiabatic outer radius "
    "(a stick's share of the block; each heater charges N_ps / N_h of it); in the plant they sit in one "
    "continuous carbon block in the run's layout pattern (checkerboard, hex6, honeycomb or hex3: "
    "thermal/layout.py), every stick fully surrounded by heaters, with only the symmetric stick counts below "
    "20 (layout figure). All cells are assumed to run in step.",
    "Block sizing (shade-open): T_max is a design variable; T_min is the volume-average block temperature at "
    "which the shades are fully open, and the block volume is set so that this happens at the target duration.",
    "Charge: heater power is the smallest that charges in charge_hr with the cavity at its minimum gap (the "
    "cavity grows only if the power cap, max_power_per_m x block height, is not enough). Grid interconnect is "
    "sized on max(all heaters at full power, peak output).",
    "Steady cycle (length 8760 h / cycles per year): charge, hold at T_max (heaters make up all losses, stick "
    "retracted and a door closed; door loss not modeled), discharge with the stick inserted until the cutoff. No "
    "deposition while the stick is retracted. When the cycle leaves less than charge_hr after the discharge (a "
    "short or zero hold), the heaters are sized to charge in the time left.",
    "Degradation: deposition per cycle from the clean discharge; cells replaced and bare areas cleaned at the "
    "set thresholds (deposition.surfaces can keep the cells clean, or the whole stick). Performance is the average "
    "over every cycle of the life.",
    "Net RTE = conversion only: net AC out / (heat the powersticks take / heater supply efficiency). It covers the "
    "heater supply, inverters, cells, the stick's non-cell area and the parasitic loads (floor fans while charging "
    "and discharging, heat rejection of the sticks). Every insulation loss and every heater-lead loss (Joule heat, "
    "heat drawn from the storage, the fans on the leads' heat), with the heater supply's share of them and the "
    "floor fans during the hold, is the standing loss, reported apart as %/day of the stored heat and MWh/day of "
    "grid electricity (design-cycle average): hold times in service are unknown. 'RTE with every loss' = net AC / "
    "AC bought over the whole design cycle.",
    "Capex = the installed cost (incl. soft costs). Opex over the life = O&M (cell replacements and bare-area "
    "cleanings, incl. soft costs) + electricity (AC bought - net AC sold per cycle, charge and discharge, at the "
    "electricity price), as a present value at the discount rate (each replacement and cleaning at its year, the "
    "electricity as an equal yearly cost). Electricity-price runs minimize capex + opex; RTE-target and maximum-RTE runs use no "
    "price and minimize capex + O&M opex.",
    "Not modeled: heat leak through roof penetrations (sticks, heaters, shade axles), the hold-phase door, "
    "edge cells of the grid. Costs marked estimate are placeholders to be replaced.",
]

WARN = 'B5520A'
DIM = '6B7385'
HEAD_FILL = 'DCE3EE'


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _fmt(v, f=None):
    if v is None:
        return '-'
    if isinstance(v, (bool, np.bool_)):
        return 'yes' if v else 'no'
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if f:
            return format(v, f)
        if not np.isfinite(v):
            return str(v)
        a = abs(v)
        if a == 0:
            return '0'
        if a >= 1e4:
            return f"{v:,.0f}"
        if a >= 100:
            return f"{v:,.1f}"
        if a >= 10:
            return f"{v:.1f}"
        return f"{v:.3g}"
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, default=str)
    return str(v)


def _flatten(d, pre=''):
    out = {}
    for k, v in d.items():
        key = f"{pre}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + '.'))
        else:
            out[key] = v
    return out


def _git():
    try:
        rev = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
        br = subprocess.run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'thermal'], capture_output=True,
                               text=True).stdout.strip()
        return f"{br} @ {rev}" + (' (thermal/ has uncommitted changes)' if dirty else '')
    except Exception:
        return 'unknown'


def _M(v):
    return f"${v / 1e6:,.1f}M"


class _Doc:
    """Thin python-docx wrapper: headings, paragraphs, bullets, tables, figures."""

    def __init__(self):
        from docx import Document
        from docx.shared import Pt, Inches
        from docx.enum.section import WD_ORIENT
        self.Pt, self.Inches = Pt, Inches
        d = Document()
        s = d.sections[0]
        s.orientation = WD_ORIENT.PORTRAIT
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        for side in ('left_margin', 'right_margin'):
            setattr(s, side, Inches(0.7))
        s.top_margin = s.bottom_margin = Inches(0.7)
        self.width = 8.5 - 1.4
        st = d.styles['Normal']
        st.font.name, st.font.size = 'Calibri', Pt(10)
        st.paragraph_format.space_after = Pt(4)
        for name, size, before in (('Title', 22, 0), ('Heading 1', 15, 16), ('Heading 2', 12, 10)):
            h = d.styles[name]
            h.font.name, h.font.size = 'Calibri', Pt(size)
            h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(before), Pt(4)
            h.paragraph_format.keep_with_next = True
        self.d = d

    def title(self, text, sub):
        self.d.add_paragraph(text, style='Title')
        self.para(sub, size=9, color=DIM)

    def h1(self, text):
        self.d.add_heading(text, level=1)

    def h2(self, text):
        self.d.add_heading(text, level=2)

    def para(self, text, size=None, color=None, italic=False, bold_prefix=None):
        from docx.shared import RGBColor
        p = self.d.add_paragraph()
        if bold_prefix:
            r = p.add_run(bold_prefix)
            r.bold = True
        r = p.add_run(text)
        if size:
            r.font.size = self.Pt(size)
        if color:
            r.font.color.rgb = RGBColor.from_string(color)
        r.italic = italic
        return p

    def bullets(self, items):
        for it in items:
            self.d.add_paragraph(it, style='List Bullet')

    def mono(self, text):
        for ln in text.splitlines():
            p = self.d.add_paragraph()
            p.paragraph_format.space_after = self.Pt(0)
            r = p.add_run(ln)
            r.font.name, r.font.size = 'Consolas', self.Pt(7.5)

    @staticmethod
    def _shade(cell, fill):
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement('w:shd')
        shd.set(qn('w:val'), 'clear')
        shd.set(qn('w:color'), 'auto')
        shd.set(qn('w:fill'), fill)
        tcPr.append(shd)

    @staticmethod
    def _repeat_header(row):
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        trPr = row._tr.get_or_add_trPr()
        el = OxmlElement('w:tblHeader')
        el.set(qn('w:val'), 'true')
        trPr.append(el)

    def table(self, head, rows, widths=None, size=8.5, header=True):
        """rows: lists of cells; a cell is text or (text, {'bold', 'color', 'italic'})."""
        from docx.shared import RGBColor
        n = len(head) if head else len(rows[0])
        t = self.d.add_table(rows=0, cols=n)
        t.style = 'Table Grid'
        t.autofit = widths is None
        all_rows = ([head] if header and head else []) + list(rows)
        for i, r in enumerate(all_rows):
            cells = t.add_row().cells
            for j, v in enumerate(r):
                txt, fmt = (v if isinstance(v, tuple) else (v, {}))
                c = cells[j]
                c.text = ''
                p = c.paragraphs[0]
                p.paragraph_format.space_after = self.Pt(0)
                run = p.add_run(str(txt))
                run.font.size = self.Pt(size)
                run.bold = bool(fmt.get('bold')) or (header and i == 0)
                run.italic = bool(fmt.get('italic'))
                if fmt.get('color'):
                    run.font.color.rgb = RGBColor.from_string(fmt['color'])
                if header and i == 0:
                    self._shade(c, HEAD_FILL)
                if widths:
                    c.width = self.Inches(widths[j])
        if header and head:
            self._repeat_header(t.rows[0])
        self.d.add_paragraph().paragraph_format.space_after = self.Pt(2)
        return t

    def kv(self, rows, w0=2.6):
        self.table(None, [(k, v) for k, v in rows], widths=[w0, self.width - w0], header=False)

    def figure(self, png, caption, name):
        self.d.add_picture(io.BytesIO(png), width=self.Inches(self.width))
        p = self.para(caption, size=9, color=DIM, italic=True, bold_prefix=f"{name}: ")
        p.paragraph_format.space_after = self.Pt(10)

    def page_break(self):
        from docx.enum.text import WD_BREAK
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def save(self, path):
        self.d.save(path)


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------
def _scenario_text(opt):
    from .optimize import scenario_name
    from .cost_scenarios import NOTES
    sc = scenario_name(opt)
    return (f"{sc.upper()}: {NOTES[sc]} Values it sets are marked in the cost tables." if sc
            else "none (the inputs cell as written)")


def _key_results(doc, b, ctx):
    d = b['design']
    hs = b.get('heater', {})
    cy = ctx.get('cycle')
    from . import optimize as O
    min_capex = O.objective_mode(ctx['opt']) == 'min_capex'
    max_rte = O.objective_mode(ctx['opt']) == 'max_rte'
    no_price = min_capex or max_rte
    rows = [
        ('Net round-trip efficiency (life average' + (', conversion only)' if 'standing_pct_day' in b else
                                                      ', charge + discharge)'), f"{b['RTE'] * 100:.2f}%"
         + (f" (target {O.rte_floor(ctx['opt']) * 100:.2f}%"
            + (f"; {b['trim_status']} at detailed settings" if b.get('trim_status') else '') + ')' if min_capex else
            ' (maximum-RTE case: the highest RTE of this setup, with a very weak capex weight'
            + ('; detailed settings' if b.get('fidelity') == 'detailed' else '') + ')' if max_rte else '')),
        ('Capex (installed)', _M(_capex(b))),
        ('Opex over the life' + (f" (present value at {b['discount_rate'] * 100:g}%)" if b.get('discount_rate') else ''),
         f"O&M {_M(_om(b))} (cell replacements, cleanings)"
         + (f" + electricity {_M(b['loss_cost'])} (energy lost at ${ctx['opt']['economics']['elec_price']:.0f}/MWh)"
            if not no_price else '; electricity not priced')),
        ('Objective', (f"capex + O&M opex {_M(b['capex_total'])}" if min_capex else
                       f"highest RTE (capex + O&M opex {_M(b['capex_total'])})" if max_rte else
                       f"capex + opex {_M(b['lifetime_cost'])}")),
        (('Standing loss (insulation + heater leads, not in the RTE)' if 'standing_pct_day' in b else
          'Standby loss (hold, not in the RTE)'), _standby_text(b)),
    ]
    if max_rte and b.get('max_rte_found') is not None:
        rows.append(('Highest RTE found (detailed settings)',
                     f"{b['max_rte_found'] * 100:.2f}% at {_M(b['max_rte_capex'])} capex + O&M opex (among the near-top "
                     f"designs checked at detailed settings)"))
    rows += [
        ('Cost scenario', _scenario_text(ctx['opt'])),
        ('Plant', f"{ctx['opt']['P_rated'] / 1e6:.0f} MW x {ctx['opt']['duration_hr']:.0f} h: {b['N_ps']} powersticks "
                  f"+ {b.get('N_h', b['N_ps'])} heaters ({b.get('layout', 'checkerboard')} layout)"),
        ('Block', f"{b['T_min_C']:.0f} - {d['T_max_C']:.0f} C (swing {b['swing']:.0f} C), {d['H_block']:.2f} m tall"),
        ('Powerstick / liner', f"{d['ps_side'] * 1e3:.0f} mm x {d['L']:.2f} m / {d['liner_side'] * 1e3:.0f} mm, "
                               f"flux target {d['avg_flux']:.1f} W_t/cm2"),
        ('Tank', f"{b['D_tank']:.1f} m dia x {b['H_tank']:.1f} m"),
        ('Heater', f"{hs.get('P_heater', np.nan) / 1e3:,.0f} kW each; grid interconnect "
                   f"{b['interconnect_kW'] / 1e3:.1f} MW"),
    ]
    if b.get('leads'):
        rl = _lead_rte(b, ctx['opt'])
        n_l = b.get('N_h', b['N_ps']) * int((ctx['opt'].get('leads') or {}).get('n_per_heater', 2))
        new = 'standing_pct_day' in b
        rows.append(('Heater leads (in the standing loss)' if new else 'Heater leads (in the RTE above)',
                     f"{b['E_lead_lost_MWh']:,.0f} MWh lost per cycle; "
                     + (f"${b['leads']['capex'] * n_l / 1e6:,.2f}M capex (loss weight {b['design'].get('lead_w', float('nan')):.0f} $/MWh)"
                        if no_price else f"${b['leads']['total'] * n_l / 1e6:,.1f}M lifetime")
                     + ('' if new else f"; RTE without them {rl[0] * 100:.1f}%")))
    if cy is not None:
        rows.append(('Full-cycle check (detailed settings, clean cells)', f"net RTE {cy.RTE * 100:.1f}%"
                     + (f" ({cy.RTE_hold * 100:.1f}% with every loss of the cycle)" if hasattr(cy, 'standing_day') else
                        f" ({cy.RTE_hold * 100:.1f}% with the hold)" if hasattr(cy, 'RTE_hold') else '')
                     + (' (incl. heater leads)' if getattr(cy, 'lead', None) else
                        ' (without heater leads: re-run the full-cycle cell)' if b.get('leads') else '')))
    for k, p in _rte_parts(b, cy).items():
        rows.append((f"RTE / average cell efficiency ({k})",
                     f"{p['frac'] * 100:.1f}% (RTE {p['RTE'] * 100:.1f}% / cell {p['eta'] * 100:.1f}%)"))
    doc.kv(rows)


def _variables(doc, b, opt):
    from . import optimize as O
    x = b.get('x')
    xs = dict(zip(b.get('x_names') or O.VAR_NAMES, x)) if x is not None else {}
    d = b['design']
    rows = []
    for name, lo, hi, integer, desc in O.design_vars(opt):
        key, unit, sc, f = VAR_PHYS.get(name, (name, '', 1, '.3g'))
        xv = xs.get(name)
        at = ''
        if xv is not None and hi > lo:
            u = (xv - lo) / (hi - lo)
            at = 'at lower bound' if u < 0.02 else 'at upper bound' if u > 0.98 else ''
        rows.append([name, desc, (f"{lo:g} - {hi:g}" if hi > lo else f"pinned {lo:g}") + (' (integer)' if integer else ''),
                     _fmt(xv),
                     format(d[key] * sc, f) + ' ' + unit if key in d else '-',
                     (at, {'bold': True, 'color': WARN}) if at else ''])
    doc.table(['variable', 'description', 'range searched', 'optimum (search value)', 'optimum (physical)', ''],
              rows, widths=[0.8, 2.3, 0.9, 0.9, 1.3, 0.9])
    h = b.get('heater', {})
    pin = opt.get('pinned') or {}
    if pin:
        doc.h2('Sizing and heater (pinned to the source optimum, not sized for this plant)')
        doc.kv([
            ('T_min (pinned)', f"{b['T_min_C']:.0f} C"),
            ('Swing', f"{b['swing']:.0f} C"),
            ('Block volume factor (pinned)', f"{b['volume_factor']:.3f}"),
            ('Heater power (pinned)', f"{h.get('P_heater', np.nan) / 1e3:,.0f} kW at "
                                      f"{(pin.get('heater') or {}).get('voltage', np.nan):g} V"),
            ('Heater cavity (pinned)', f"{_hcav(b)} (perimeter-equivalent radius / element radius "
                                       f"{b['heater_area_ratio']:.2f})"),
            ('Charge time (output: the heater power is pinned)', f"{b['t_charge_hr']:.1f} h"),
        ] + ([('Heater element', f"{_heater_describe(h['element'])}; {b.get('m_heater_kg', np.nan):,.0f} kg graphite at "
                                 f"${b.get('heater_per_kg', np.nan):.2f}/kg")] if h.get('element') else []))
        return
    doc.h2('Sizing outputs (not search variables)')
    doc.kv([
        ('T_min (from shade-open sizing)', f"{b['T_min_C']:.0f} C"),
        ('Swing', f"{b['swing']:.0f} C"),
        ('Block volume factor (sizing)', f"{b['volume_factor']:.3f} ({b['sizing_runs']} sizing runs, "
                                         f"{'converged' if b['sizing_converged'] else 'NOT converged'})"),
        ('Heater power (sized for charge_hr)', f"{h.get('P_heater', np.nan) / 1e3:,.0f} kW"),
        ('Heater cavity (sized)', f"{_hcav(b)} (perimeter-equivalent radius / element radius {b['heater_area_ratio']:.2f})"),
    ] + ([('Heater element (sized for that power)', f"{_heater_describe(h['element'])}; "
                                                    f"{b.get('m_heater_kg', np.nan):,.0f} kg graphite at "
                                                    f"${b.get('heater_per_kg', np.nan):.2f}/kg")]
         if h.get('element') else []))


STORAGE_NAME = {'carbon_block': 'carbon block', 'iso_graphite': 'iso graphite block', 'petcoke_25mm': 'petcoke bed, 25 mm',
                'petcoke_mix': 'petcoke bed, 25 + 2 mm'}
DEPOSITION_NAME = {'all': 'full deposition', 'bare': 'clean cells', 'none': 'no deposition'}


def case_text(opt, case_name=None):
    """The run's case in one line: plant, objective, cycle, storage medium, deposition, and from the batch case
    name its fixed design variables and tag ('NOAK 25 MW, $25/MWh, 168 h cycle = 50 h charge + 68 h hold + 50 h
    discharge, carbon block, full deposition')."""
    from . import optimize as O
    m = O.objective_mode(opt)
    eco = opt.get('economics') or {}
    obj = (f"RTE target {O.rte_floor(opt) * 100:g}%" if m == 'min_capex' else 'maximum RTE' if m == 'max_rte'
           else f"${float(eco.get('elec_price', 0)):g}/MWh")
    cap = (opt.get('objective') or {}).get('standing_max')
    if cap and m != 'lifetime_cost':
        obj += f" (standing loss <= {float(cap):g}%/day)"
    parts = [f"{str(O.scenario_name(opt) or '').upper()} {float(opt['P_rated']) / 1e6:g} MW".strip(), obj]
    cpy = eco.get('cycles_per_year')
    ch, dis = float(opt.get('charge_hr') or 0), float(opt.get('duration_hr') or 0)
    if cpy:
        cyc = 8760.0 / float(cpy)
        parts.append(f"{cyc:.0f} h cycle = {ch:g} h charge + {max(cyc - ch - dis, 0):.0f} h hold + {dis:g} h discharge")
    try:
        st = O.storage_name(opt)
    except ValueError:
        st = 'carbon_block'
    parts.append(STORAGE_NAME.get(st, st))
    dep = O.deposition_surfaces(opt)
    parts.append(DEPOSITION_NAME.get(dep, dep))
    n = case_name or ''
    mf = re.search(r'\bflux [\d.]+ W/cm2', n)
    if mf:
        parts.append(mf.group(0))
    cc = ((opt.get('overrides') or {}).get('costs') or {}).get('cell_per_cm2')
    if cc is not None:
        parts.append(f"cells ${float(cc):g}/cm2")
    mt = re.search(r'\[([^\]]+)\]', n)
    if mt:
        parts.append(f"tag {mt.group(1)}")
    return ', '.join(parts)


def _storage_text(b):
    """The storage medium, and for a petcoke bed its iso-graphite cavity-wall plates (thermal/bed.py)."""
    from .properties import storage_material, storage_key, BASE_STORAGE
    name = storage_key(b.get('storage_material'))     # runs before 2026-12-11 logged the carbon block as 'graphite'
    if name == BASE_STORAGE:
        return 'carbon block'
    from .bed import MATERIALS
    m = MATERIALS.get(name, {})
    txt = (f"{m.get('label', name)}: solid fraction {m.get('fill', float('nan')):.2f}, bulk "
           f"{float(storage_material(name).rho(2000.0)):.0f} kg/m3, {b.get('m_storage_t', float('nan')):,.0f} t")
    w = b.get('wall')
    if w:
        txt += (f"; cavity walls iso graphite {w['t_s'] * 1e3:.0f} mm (stick) / {w['t_h'] * 1e3:.0f} mm (heater), "
                f"sized for {w['p'] / 1e3:.1f} kPa bed pressure (Janssen) at the creep allowable "
                f"{w['sigma_a'] / 1e6:.2f} MPa, {w['m_t']:,.0f} t")
    return txt


def _design(doc, b):
    d = b['design']
    doc.h2('Layout')
    doc.kv([
        ('Liner', f"{d['liner_side'] * 1e3:.0f} mm square"),
        ('Powerstick', f"{d['ps_side'] * 1e3:.0f} mm square x {d['L']:.2f} m"),
        ('Stick cavity', f"{math.pi * b['r_in'] / 2 * 1e3:.0f} mm square (1-D analysis cell outer radius {b['r_out']:.3f} m)"),
        ('Shade', f"RGF, {d['shade_thickness'] / INCH:.3f} in thick, octagonal vanes, full block height"),
        ('Block height', f"{d['H_block']:.2f} m"),
        ('Heater cavity', _hcav(b)),
        ('Layout', _layout_text(b)),
        ('Stick-heater spacing', f"{b['pitch']:.3f} m"),
        ('Storage medium', _storage_text(b)),
        (('Bed between cavity walls' if b.get('wall') else 'Block walls'),
         ', '.join(f"{k} {v * 1e3:.0f} mm" for k, v in b['webs'].items())),
        ('Sticks / heaters', f"{b['N_ps']} / {b.get('N_h', b['N_ps'])}"),
        ('Hot zone diameter', f"{b['D_hot']:.1f} m"),
        ('Tank', f"{b['D_tank']:.1f} m dia x {b['H_tank']:.1f} m tall"),
        ('Insulation side / top / bottom stack', f"{d['t_side']:.2f} m / {d['t_top']:.2f} m / "
                                                 f"{d.get('L_bot', float('nan')):.2f} m"
                                                 + (f" + {b['columns']['rgf_t'] * 1e3:.0f} mm RGF sheet under the block"
                                                    if (b.get('columns') or {}).get('rgf_t') else '')),
        ('Floor (design-day air)', f"max {b.get('T_floor_max_C', float('nan')):.0f} C, column hot spot "
                                   f"{b.get('T_floor_col_C', float('nan')):.0f} C at {b.get('v_air', float('nan')):.1f} m/s; "
                                   f"foundation {b.get('foundation_kPa', float('nan')):.0f} kPa"),
        ('Inverters / interconnect', f"{b['inverter_kW'] / 1e3:.1f} MW / {b['interconnect_kW'] / 1e3:.1f} MW "
                                     f"(charging draw {b['P_charge_ac_kW'] / 1e3:.1f} MW)"),
    ])
    doc.h2('Performance (life average)')
    doc.kv([
        ('Net round-trip efficiency' + (' (conversion only)' if 'standing_pct_day' in b else ' (charge + discharge)'),
         f"{b['RTE'] * 100:.2f}% (before parasitic loads {b['RTE_gross'] * 100:.2f}%)"),
        ('AC bought per cycle', (f"{b['E_in_MWh']:,.0f} MWh for the heat the sticks take (the RTE's AC in); "
                                 f"{b['E_in_all_MWh']:,.0f} MWh in all, standing losses of the design cycle included"
                                 if 'E_in_all_MWh' in b else f"{b['E_in_MWh']:,.0f} MWh"
                                 + (f"; the design cycle's {b['t_hold_hr']:.0f} h hold adds {b['E_hold_MWh']:,.0f} MWh"
                                    if b.get('RTE_hold') is not None else
                                    f" (of which hold losses {b['E_hold_MWh']:,.0f} MWh)"))),
        (('Standing loss (insulation + heater leads)' if 'standing_pct_day' in b else 'Standby loss (hold)'),
         _standby_text(b)),
        *([('Standing loss per design cycle', ', '.join(f"{k.replace('_', ' ')} {v:,.1f}" for k, v in
                                                        b['standing_parts_MWh'].items())
            + f" = {b['E_standing_MWh']:,.1f} MWh of grid electricity")] if b.get('standing_parts_MWh') else []),
        ('AC sold per cycle', f"{b['E_out_MWh']:,.0f} MWh gross, {b['E_net_MWh']:,.0f} MWh net of parasitic loads"),
        ('Fans per cycle (in the RTE)', f"floor cooling {b['E_floor_fan_MWh']:.1f} MWh (charge + discharge), heat "
                                        f"rejection {b['E_rej_fan_MWh']:.1f} MWh"
                                        + (' (sticks)' if 'E_rej_lead_MWh' in b else '')
                                        + (f", gas-director blowers {b['E_blower_MWh']:.1f} MWh (discharge)"
                                           if b.get('gas_director') else '')),
        ('Cycle', f"charge {b['t_charge_hr']:.1f} h, hold {b['t_hold_hr']:.1f} h, discharge {b['t_discharge_hr']:.1f} h "
                  f"clean / {b['t_discharge_deg_hr']:.1f} h at 2x life-mean wear"),
        ('Energy vs target (clean)', f"{b['energy_mismatch'] * 100:+.1f}%"),
        ('Insulation heat loss (cycle average)', f"{b['loss_pct_day']:.2f} %/day of stored heat"),
        ('Per stick per discharge', f"{b['E_stick_fresh_kWh']:,.0f} kWh clean, {b['E_stick_deg_kWh']:,.0f} kWh at 2x "
                                    f"life-mean wear; peak {b['P_stick_fresh_kW']:.0f} kW"),
        ('Peak heat rejection per stick', f"{b['Q_rej_peak_kW']:.0f} kWth"),
    ])
    doc.h2('Deposition and maintenance')
    doc.kv([
        ('Deposition', f"{b['dep_nm_per_cycle'] * 1e3:.3f} pm per cycle"
         + {'bare': ' on the bare area only (deposition.surfaces: cells kept clean)',
            'none': ' (deposition.surfaces: switched off on the stick)'}.get(b.get('deposition_surfaces'), '')),
        ('Cell replacements over the life', f"{b['n_rep']} ({_interval(b['rep_interval_yr'])})"),
        ('Bare-area cleanings over the life', f"{b['n_clean']} ({_interval(b['clean_interval_yr'])})"),
        *_deposit_rows(b),
    ])
    gd = b.get('gas_director')
    if gd:                                       # gas director on the stick (thermal/gas_curtain.py)
        doc.h2('Gas director')
        doc.kv([
            ('Stick area', f"bare {gd['f_bare']:.3f}, curtain gap {gd['f_gap']:.3f} (emissivity {gd['eps_gap']:g}, "
                           f"constant), active cells {gd['f_cell']:.3f}, inactive {gd['f_inact']:.3f}"),
            ('Heat on the curtain gap', f"{gd['Q_gap_kW']:,.1f} kW per stick while discharging, "
                                        f"{gd['gap_pct_of_cell']:.1f}% of the heat on the active cells "
                                        f"(to the stick cooling water: in the heat rejection, against RTE)"),
            ('Blowers', f"{gd['P_blower_kW']:,.2f} kW per stick ({gd['V_dot_m3s']:.3f} m3/s, supply slot "
                        f"{gd['w_slot_mm']:.2f} mm), {gd['P_blower_plant_kW']:,.0f} kW plant, "
                        f"{gd['E_blower_MWh']:,.1f} MWh per cycle (discharge only, in the RTE)"),
            ('Cell deposition', f"x {gd['cell_factor_applied']:g}: {gd['d_cells_nm'] * 1e3:.3f} pm per cycle on the "
                                f"cells, {gd['d_nm'] * 1e3:.3f} pm on the bare area"),
        ])
    lab = {'flux_target': 'target [W_t/cm2]', 'frac_above': 'time above target band', 'frac_band': 'time in target band',
           'frac_below': 'time below target band', 'flux_std': 'flux std [W_t/cm2]',
           'flux_rms': 'rms about target [W_t/cm2]', 'flux_max': 'max flux [W_t/cm2]', 'flux_end': 'flux at end [W_t/cm2]'}
    ff = b.get('flux_fresh') or {}
    doc.h2('Cell flux, clean discharge')
    doc.kv([(lab[k], f"{ff[k] * 100:.0f}%" if k.startswith('frac') else _fmt(ff[k])) for k in lab if k in ff])
    if b.get('tank_warnings'):
        doc.h2('Model notes for this design')
        doc.bullets(b['tank_warnings'])


def plot_columns(rec):
    """Support-column diagram from a tank.column_record: (a) side view of one column (graphite, flare, oxide
    post, bearing plate) in the bottom insulation under the storage block, (b) its 1-D temperature at the
    design point, (c) plan view of the columns under the storage bricks (two per brick) or on the square grid."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    from . import tank as tk
    col, cd = rec['cfg'], tk.column_design_from(rec)
    t_r = float(rec.get('rgf_t') or 0.0)                   # base RGF sheet (records from 2026-12-26)
    pr = tk.column_profile_rgf(cd, col, t_r)
    L_bot, t = rec['L_bot'], col['thickness']
    GR, OX, THX, ST, BLK, TC = '#6e6e6e', '#b87d5b', '#f1ead8', '#4a5a6a', '#3a3a3a', '#c0392b'
    RGF = '#8c6d9e'
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 3.9), gridspec_kw=dict(width_ratios=[1.25, 0.8, 1.35]))
    # (a) side view, widths in mm (not to the height scale)
    plate = math.sqrt(cd.A_plate) if cd.A_plate else 0.0
    half = 0.5e3 * max(np.max(pr['wg']), np.max(pr['wo']), plate) * 1.25
    a1.add_patch(Rectangle((-half, 0), 2 * half, L_bot, color=THX, zorder=0))
    if t_r > 0:
        a1.add_patch(Rectangle((-half, L_bot), 2 * half, t_r, facecolor=RGF, edgecolor='none', zorder=1))
        a1.text(half * 0.97, L_bot + 0.5 * t_r, f"base RGF {t_r * 1e3:.0f} mm", fontsize=6, color='w', ha='right',
                va='center', zorder=4)
    a1.add_patch(Rectangle((-half, L_bot + t_r), 2 * half, 0.18, facecolor=BLK, edgecolor='none', zorder=1))
    a1.text(0, L_bot + t_r + 0.09, f"storage block, {cd.T_design:.0f} C", color='w', ha='center', va='center',
            fontsize=7)
    a1.fill_betweenx(pr['yg'], -pr['wg'] * 500, pr['wg'] * 500, color=GR, zorder=2, lw=0)
    a1.fill_betweenx(pr['yo'], -pr['wo'] * 500, pr['wo'] * 500, color=OX, zorder=2, lw=0)
    if plate:
        a1.add_patch(Rectangle((-plate * 500, -0.04), plate * 1e3, 0.04, color=ST, zorder=3))
    a1.add_patch(Rectangle((-half, -0.14), 2 * half, 0.10, facecolor='#d9d9d9', hatch='////', edgecolor='#9a9a9a',
                           lw=0, zorder=1))
    a1.axhline(cd.L_ox, color='#B5520A', lw=0.7, ls='--', zorder=3)
    lab = lambda A: tk.section_label(A, col)
    kw = dict(fontsize=6.5, zorder=4, ha='left')
    x_t = 0.5e3 * np.max(pr['wg']) + 0.04 * half
    a1.text(x_t, L_bot - 0.12, f"top {lab(cd.A_top)}" + (f", {pr['T_top']:.0f} C" if t_r > 0 else ''), **kw)
    y_n = cd.L_ox + cd.L_flare
    a1.text(0.5e3 * tk.section_width(cd.A_neck, col) + 0.04 * half, y_n + 0.05,
            f"neck {lab(cd.A_neck)}\n({cd.neck_rule})", **kw)
    a1.text(0.5e3 * tk.section_width(cd.A_ox, col) + 0.04 * half, 0.5 * cd.L_ox,
            f"oxide post\n{lab(cd.A_ox)}", **kw)
    a1.text(-half * 0.97, cd.L_ox + 0.03, f"joint {pr['Tj']:.0f} C", fontsize=6.5, color='#B5520A', zorder=4)
    a1.text(-half * 0.97, cd.L_ox + 0.12, 'Thermax', fontsize=7, color='#8a7a50', zorder=4)
    if plate:
        a1.text(0, -0.09, f"bearing plate {plate * 1e3:.0f} mm sq., floor", fontsize=6.5, ha='center', va='center',
                zorder=4)
    a1.set_xlim(-half, half)
    a1.set_ylim(-0.14, L_bot + t_r + 0.18)
    a1.set_xlabel('width or diameter [mm]' if col.get('round_below_thickness', True) else 'width [mm]', fontsize=8)
    a1.set_ylabel('height above the floor plate [m]', fontsize=8)
    a1.set_title('(a) one column (widths stretched)', fontsize=8)
    # (b) temperature
    a2.plot(np.concatenate([pr['To'], pr['Tg']] + ([[pr['T_block']]] if t_r > 0 else [])),
            np.concatenate([pr['yo'], pr['yg']] + ([[L_bot + t_r]] if t_r > 0 else [])), color=TC, lw=1.6)
    a2.axhline(cd.L_ox, color='#B5520A', lw=0.7, ls='--')
    if t_r > 0:
        a2.axhspan(L_bot, L_bot + t_r, color=RGF, alpha=0.35, lw=0)
    a2.set_ylim(a1.get_ylim())
    a2.set_xlabel('temperature [C]', fontsize=8)
    a2.set_title('(b) 1-D temperature, peak', fontsize=8)
    a2.grid(alpha=0.3)
    a2.tick_params(labelleft=False)
    # (c) plan view
    Lb, Wb = col.get('block_length'), col.get('block_width')

    def draw_col(x, y):
        if tk._round(col, cd.A_top):
            a3.add_patch(Circle((x, y), 0.5 * tk.section_width(cd.A_top, col), color=GR, zorder=3))
        else:
            w = tk.section_width(cd.A_top, col)
            a3.add_patch(Rectangle((x - w / 2, y - t / 2), w, t, color=GR, zorder=3))

    if cd.area_rule == 'block' and Lb and Wb:
        nx, ny = 3, 3
        for i in range(-1, nx + 1):                            # extra bricks fill the offset rows' ends
            for j in range(ny):
                x0 = i * Lb + (0.5 * Lb if j % 2 else 0.0)        # running bond
                a3.add_patch(Rectangle((x0, j * Wb), Lb, Wb, facecolor='#e6e6e6', edgecolor=BLK, lw=0.8, zorder=1))
                a3.plot([x0 + Lb / 2] * 2, [j * Wb, (j + 1) * Wb], color='#9a9a9a', lw=0.6, ls=':', zorder=2)
                for f in (0.25, 0.75):
                    draw_col(x0 + f * Lb, (j + 0.5) * Wb)
        a3.set_xlim(0, nx * Lb)
        a3.set_ylim(0, ny * Wb)
        a3.set_title(f"(c) plan: {Lb:.2f} x {Wb:.2f} m bricks, 2 columns each", fontsize=8)
    else:
        p, n = cd.pitch, 3
        for i in range(n):
            for j in range(n):
                a3.add_patch(Rectangle((i * p, j * p), p, p, facecolor='#e6e6e6', edgecolor='#9a9a9a', lw=0.6,
                                       ls=':', zorder=1))
                draw_col((i + 0.5) * p, (j + 0.5) * p)
        a3.set_xlim(0, n * p)
        a3.set_ylim(0, n * p)
        a3.set_title(f"(c) plan: {p:.2f} m square grid", fontsize=8)
    a3.set_aspect('equal')
    a3.set_xlabel('[m]', fontsize=8)
    for a in (a1, a2, a3):
        a.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def _columns(doc, b, cy, out_dir, opt):
    """Support columns of the optimum: what sets their spacing and section, results, diagram."""
    from . import tank as tk
    rec, src = b.get('columns'), ''
    if rec is None and cy is not None and getattr(cy, 'tank', None) is not None:
        rec, src = tk.column_record(cy.tank), 'full-cycle re-run'
    if rec is None:
        doc.para("The column design is not in this run's log (runs before 2026-12-23) and there is no full-cycle "
                 "re-run to take it from. Re-run the full-cycle cell, or re-evaluate the design, to get this section.",
                 color=WARN)
        return
    col, cd = rec['cfg'], tk.column_design_from(rec)
    lab = lambda A: tk.section_label(A, col)
    Lb, Wb = col.get('block_length'), col.get('block_width')
    A_cap = float(tk.sigma_allow(cd.T_design, col)) * col['w_max'] * col['thickness'] / rec['p_bear']
    sa = lambda T: float(tk.sigma_allow(T, col)) / 1e6
    if src:
        doc.para(f"From the {src} of the optimum (this run's log predates the column record).", size=9, color=DIM)
    doc.para("The storage block sits on graphite columns that stand in the bottom insulation (Thermax). Each column "
             "carries the weight of the block above its share of the floor area. Near the hot face the graphite is "
             "weak in creep, so the section there must be large; lower down it is cooler and stronger, so the section "
             "narrows. At the graphite / oxide joint (T1) a dense alumina post takes over and carries the load to a "
             "steel bearing plate on the cooled floor. Column heat is a direct leak from the block to the floor, so "
             "each column is made only as large as its load needs."
             + (f" A {rec['rgf_t'] * 1e3:.0f} mm sheet of rigid graphite felt (RGF) lies under the whole storage zone, "
                "between the block and the column tops and the Thermax. Heat has to cross it before it reaches a column "
                "(through the sheet over the column head, widened by 45 deg spreading) or the Thermax, so the column "
                "tops run cooler than the block. The columns are still sized at the block temperature (conservative)."
                if rec.get('rgf_t') else ''))
    doc.bullets([
        "Area per column: the smaller of (1) half a storage brick's footprint, because each brick has to rest on "
        "two columns of its own, and (2) the area a column at the maximum width w_max can carry at the hot face "
        "(creep allowable x w_max x thickness / bearing pressure).",
        "Section at every height: the load over the creep allowable at the local temperature, but never below the "
        "smallest section allowed. That minimum is set by buckling of the neck (Euler, the neck section over the "
        "full bottom height, with a safety factor) or by w_min if one is given.",
        "Sections narrower than the column thickness are round; wider ones are rectangles of that thickness.",
        "Below the neck the graphite flares out at the flare angle to the oxide post's section at the joint.",
    ])
    soft = 1 + opt['economics']['soft_cost_frac']
    cost = {k: v * soft for k, v in (rec.get('costs') or {}).items()}
    kv = [
        ('Columns', f"{cd.N_col:,.0f} at {cd.pitch:.2f} m pitch, {cd.pitch ** 2:.2f} m2 each, set by "
                    f"{tk._AREA_RULE.get(cd.area_rule, cd.area_rule)}"),
        ('Storage brick', (f"{Lb:.2f} x {Wb:.2f} m: half is {0.5 * Lb * Wb:.2f} m2" if Lb and Wb else
                           'not set (columns.block_length / block_width)')
         + f"; w_max capacity area {A_cap:.2f} m2 ({col['w_max'] * 1e3:.0f} x {col['thickness'] * 1e3:.0f} mm "
           f"at {sa(cd.T_design):.2f} MPa)"),
        ('Load per column', f"{cd.F / 1e3:,.1f} kN ({rec['p_bear'] / 1e3:.0f} kPa bearing pressure)"),
        ('Graphite top (hot face)', f"{lab(cd.A_top)} at {cd.T_design:.0f} C: {cd.F / cd.A_top / 1e6:.2f} MPa "
                                    f"(allowable {sa(cd.T_design):.2f} MPa)"
                                    + (f"; under the RGF sheet it runs at {rec['T_col_top_C']:.0f} C at the peak "
                                       f"(allowable there {sa(rec['T_col_top_C']):.2f} MPa)" if rec.get('rgf_t') else '')),
        ('Graphite neck', f"{lab(cd.A_neck)} at {cd.T_neck:.0f} C, set by {cd.neck_rule}: "
                          f"{cd.F / cd.A_neck / 1e6:.2f} MPa (allowable {sa(cd.T_neck):.2f} MPa)"),
        ('Flare', (f"{col.get('flare_angle'):g} deg, {cd.L_flare * 1e3:.0f} mm long, to {lab(cd.A_joint)} at the joint"
                   if cd.L_flare > 0 else 'none')),
        ('Graphite length / joint', f"{cd.L_g:.2f} m; joint {rec['T_joint_C']:.0f} C (T1 {col['T1']:.0f} C)"),
        ('Oxide post', f"{lab(cd.A_ox)} {cd.oxide.replace('_', ' ')}, {cd.L_ox:.2f} m, "
                       f"{col['sigma_ox'] / 1e6:.0f} MPa"),
        ('Neck buckling', f"Euler load {cd.P_cr / 1e3:,.1f} kN = {cd.P_cr / cd.F:.1f} x the load (required "
                          f"{col.get('buckling_sf', 3.0):g}; E {col.get('E_graphite', 10e9) / 1e9:g} GPa, K "
                          f"{col.get('buckling_K', 1.0):g} over {rec['L_bot']:.2f} m)"),
        ('Bearing plate', f"{cd.A_plate:.2f} m2 ({math.sqrt(cd.A_plate) * 1e3:.0f} mm square); floor under a column "
                          f"{rec['T_floor_col_C']:.0f} C, floor max {rec['T_floor_max_C']:.0f} C"),
        ('Heat through the columns', f"{rec['Q_col_cycle_kW']:,.0f} kW cycle average ({rec['Q_col_peak_kW']:,.0f} kW "
                                     f"at T_max), vs {rec['Q_thx_cycle_kW']:,.0f} kW through the Thermax around them; "
                                     f"{rec['Q_col_cycle_kW'] / rec['Q_total_cycle_kW'] * 100:.0f}% of the insulation "
                                     f"loss"),
        ('Material', f"column graphite {rec['column_graphite_t']:,.0f} t, oxide {rec['oxide_t']:,.0f} t"),
    ]
    if rec.get('rgf_t'):
        s_a = rec.get('rgf_sigma_allow_MPa')
        kv.insert(3, ('Base RGF sheet',
                      f"{rec['rgf_t'] * 1e3:.1f} mm under the whole storage zone ({rec['rgf_t'] * rec['A_hot']:,.0f} m3); "
                      f"at the peak the column tops run at {rec['T_col_top_C']:.0f} C and the Thermax top at "
                      f"{rec['T_thx_top_C']:.0f} C (block {cd.T_design:.0f} C). Column heads bear "
                      f"{rec['rgf_bearing_MPa']:.2f} MPa on the sheet"
                      + (f" vs its allowable {s_a:.2f} MPa (placeholder){': TOO HIGH, the heads need a bearing cap or a stronger sheet (not modeled)' if rec['rgf_bearing_MPa'] > s_a else ''}"
                         if s_a else '')))
    if cost:
        kv.append(('Cost (installed, incl. soft costs)',
                   ', '.join(f"{k} {_M(v)}" for k, v in cost.items()) + f" = {_M(sum(cost.values()))}"))
    doc.kv(kv, w0=2.0)
    doc.figure(_png(plot_columns(rec), out_dir, 'support_columns'),
               "Support columns of the optimum. (a) One column in the bottom insulation: graphite (gray) from the "
               "storage block (the base RGF sheet between them, purple, where there is one) down to the neck and "
               "flare, the joint (dashed), the oxide post (brown) and the steel "
               "bearing plate on the floor; widths are stretched against the height. Where a rectangular section turns round "
               "(area below the thickness squared) the outline steps out: the width of the rectangle and the diameter "
               "of the circle of the same area. (b) Its 1-D temperature at the "
               "peak block temperature (design-day air). (c) Plan view at the hot face: the columns' top sections "
               "under the storage bricks (two per brick, each under half of it; bricks drawn in running bond, the "
               "real laying pattern is not modeled), or on the square grid when the w_max capacity sets the "
               "spacing.", 'Support columns')


def _interval(yr):
    """'interval 15.1 yr', or 'no deposit' for an infinite interval (also 'inf' / 'Infinity' text from JSON)."""
    try:
        yr = float(yr)
    except (TypeError, ValueError):
        yr = None
    return f"interval {yr:.1f} yr" if yr is not None and np.isfinite(yr) else 'no deposit there'


def _deposit_rows(b):
    """Report rows on the deposit thresholds and the averaging run's optics (film model), or the linear D's."""
    if b.get('deposition_model', 'linear') != 'film':
        return [('Wear state of the averaging run', f"D_cell {b['D_cell_end']:.4f}, D_bare {b['D_bare_end']:.4f} "
                                                    f"(2x the life-mean)")]
    rep = b.get('cell_replace_nm')
    rows = [('Thresholds', (f"cells replaced at {float(rep):g} nm" if rep is not None and np.isfinite(float(rep))
                            else 'cells never replaced')
             + f", bare area (gold; gas directors) cleaned at {float(b.get('bare_clean_nm', 0)):g} nm "
               "(2.0 g/cm3 film nm)"),
            ('Deposit in the averaging run', f"{b['d_cell_end_nm']:.4f} nm on the cells, {b['d_bare_end_nm']:.4f} nm "
                                             f"on the bare area (2x the life-mean)")]
    o = b.get('deposit_optics')
    if o:
        rows.append(('Deposit optics there',
                     f"cells: below-gap absorptance +{o['dA_below']:.4f}, above-gap light lost to the deposit "
                     f"{o['f_dep'] * 100:.2f}%" + (f" (x {o['tandem_factor']:g} tandem)" if o['tandem_factor'] != 1 else '')
                     + f"; gold emissivity +{o['d_eps_inactive']:.4f} inactive, +{o['d_eps_bare']:.4f} bare "
                     f"({o['front']} cells, fits at {o['T_emitter_C']:.0f} C, bin edge {o['lam_g_um']:.2f} um"
                     + (f", optical factor {o['optical_factor']:g}" if o.get('optical_factor', 1) != 1 else '') + ')'))
    return rows


def _capex(b):
    """Installed capex [$] of a result (capex0 for records before 2026-12-09)."""
    return b.get('capex', b.get('capex0'))


def _om(b):
    """O&M opex over the life [$]: cell replacements + bare-area cleanings."""
    return b.get('opex_om', (b.get('capex_total') or 0.0) - (b.get('capex0') or 0.0))


def _standby_text(b):
    """Standing loss (records from 2026-12-10: insulation + heater leads, %/day of the stored heat and MWh/day),
    standby loss (2026-12-09 records: per day of hold) or '-' for older records."""
    if b.get('standing_pct_day') is not None:
        return (f"{b['standing_pct_day']:.2f} %/day of the stored heat, {b['standing_MWh_day']:,.1f} MWh/day of grid "
                f"electricity (design-cycle average; {b['E_standby_MWh_day']:,.1f} MWh/day during a hold"
                + (f"; cap {b['standing_max']:.2f} %/day" if b.get('standing_max') else '')
                + f"). Net RTE with every loss of the design cycle ({b.get('t_hold_hr', 0):.0f} h hold) "
                f"{b['RTE_hold'] * 100:.2f}%")
    if b.get('E_standby_MWh_day') is None:
        return '-'
    return (f"{b['E_standby_MWh_day']:,.1f} MWh of grid electricity per day of hold ({b['standby_pct_day']:.2f}% of "
            f"the net output per cycle); net RTE with the design cycle's {b.get('t_hold_hr', 0):.0f} h hold "
            f"{b['RTE_hold'] * 100:.2f}%")


def _cycle(doc, cy):
    A = cy.AC_in
    J = 1 / 3.6e9
    s = cy.cfg['storage']
    doc.kv([
        ('Net round-trip efficiency (clean cells, ' + ('conversion only)' if hasattr(cy, 'standing_day') else
                                                       'charge + discharge)'),
         f"{cy.RTE * 100:.1f}% ({cy.RTE_gross * 100:.1f}% before parasitic loads)"),
        ('AC in / net out' + (' (RTE: heat the sticks take)' if hasattr(cy, 'standing_day') else ' (charge + discharge)'),
         f"{getattr(cy, 'AC_in_cycle', A) * J:,.0f} / {getattr(cy, 'net_cycle', cy.net) * J:,.0f} MWh"),
    ] + ([
        ('Standing loss (rows marked *)', f"{cy.standing_pct_day:.2f} %/day of the stored heat, "
                                          f"{cy.standing_day * J:,.1f} MWh/day of grid electricity (cycle average; "
                                          f"{cy.P_standby * 86400 * J:,.1f} MWh/day during the hold); with every loss of "
                                          f"this cycle ({cy.t_hold_hr:.0f} h hold): RTE {cy.RTE_hold * 100:.1f}%, AC in "
                                          f"{A * J:,.0f} / net out {cy.net * J:,.0f} MWh (the ledger below: the whole cycle)"),
    ] if hasattr(cy, 'standing_day') else [
        ('Hold (standby)', f"{cy.P_standby * 86400 * J:,.1f} MWh of grid electricity per day of hold; with this "
                           f"cycle's {cy.t_hold_hr:.0f} h hold: RTE {cy.RTE_hold * 100:.1f}%, AC in {A * J:,.0f} / net "
                           f"out {cy.net * J:,.0f} MWh (the ledger below: the whole cycle)"),
    ] if hasattr(cy, 'RTE_hold') else []) + [
        ('Cycle', f"{cy.cycle_hr:.0f} h = charge {cy.t_charge_hr:.1f} + hold {cy.t_hold_hr:.1f} + "
                  f"discharge {cy.t_discharge_hr:.1f} h"),
        ('Block', f"{cy.T_min_C:.0f} - {cy.T_max_C:.0f} C, stick cavity {math.pi * cy.m.r_in / 2 * 1e3:.0f} mm square, "
                  f"cell outer radius {cy.m.r_out:.3f} m x "
                  f"{cy.m.H_block:.2f} m (volume factor {float(s.get('volume_factor', 1) or 1):.3f})"),
        ('Heater', f"{cy.hm.heater.max_power / 1e3:,.0f} kW, cavity {_cycle_hcav(cy.hm.element, cy.hm.r_in)}, "
                   f"element {_heater_describe(cy.hm.element)}"),
        ('Sticks / heaters', f"{cy.N} / {getattr(cy, 'N_h', cy.N)} ({getattr(cy, 'layout', 'checkerboard')} layout)"),
    ] + ([('Heater leads', f"{cy.lead['n']} leads at {cy.lead['I'] / 1e3:.2f} kA (lead table, heater power as run): "
                           f"Joule {cy.lead['E_joule'] * J:,.1f} MWh + from the storage {cy.lead['E_drain'] * J:+,.1f} MWh "
                           f"per cycle (ledger group 'heater leads')")] if getattr(cy, 'lead', None) else []))
    from .cycle import is_standing
    rows, last = [], None
    for g, lab, v in cy.ledger:
        bold = {'bold': True} if g == 'output' else {}
        if hasattr(cy, 'standing_day') and is_standing(g, lab):
            lab = '* ' + lab
        rows.append([g if g != last else '', (lab, bold), (f"{v * J:,.1f}", bold), f"{v / cy.N / 3.6e6:,.0f}",
                     (f"{v / A * 100:.1f}%", bold)])
        last = g
    doc.table(['group', 'where the electricity goes', 'MWh / cycle', 'kWh / stick', '% of AC in'], rows,
              widths=[1.5, 2.6, 1.0, 1.0, 1.0])


def lead_table_settings(opt):
    """The run's lead table settings (zones, cooled, idle_break_after) or None."""
    try:
        from .optimize import lead_table
        lt = lead_table(opt)
        return lt.data.get('table') if lt else None
    except Exception:                                # noqa: BLE001
        return None


def lead_capex_line(r):
    """The heater-leads capex line of a design record (named 'heater leads (graphite / W / water-cooled
    Cu)' before 2026-11-30)."""
    cl = r.get('capex_lines') or {}
    return float(cl.get('heater leads', cl.get('heater leads (graphite / W / water-cooled Cu)', 0.0)))


def _lead_rte(b, opt):
    """Net RTE of the same design without its lead losses (Joule, storage drain, rejection fans)."""
    ld = b.get('leads')
    if not ld:
        return None
    if 'standing_pct_day' in b:                  # 2026-12-10 on: the lead losses are in the standing loss
        return b['RTE'], 0.0
    eco = opt['economics']
    n = b.get('N_h', b['N_ps']) * int((opt.get('leads') or {}).get('n_per_heater', 2))
    t_ch = b['t_charge_hr'] * 3600
    if b.get('RTE_hold') is not None:            # RTE over charge + discharge: the leads idle during the discharge
        t_id = 0.5 * (b['t_discharge_hr'] + b['t_discharge_deg_hr']) * 3600
    else:                                        # older records: RTE with the hold (idle = hold + discharge)
        t_id = max(8760.0 / eco['cycles_per_year'] * 3600 - t_ch, 0.0)
    E_rej = n * (max(ld['Q_rej_charge'], 0.0) * t_ch + max(ld['Q_rej_idle'], 0.0) * t_id) / 3.6e9
    fan = opt['parasitics']['heat_rejection_kWe_per_kWth'] * E_rej
    E_in = b['E_in_MWh'] - b['E_lead_lost_MWh'] / eco['eta_in']
    return (b['E_net_MWh'] + fan) / E_in, fan


def _layout_text(b):
    """One-line description of a design's stick / heater layout."""
    from .layout import PATTERNS
    pat = b.get('layout', 'checkerboard')
    tier = b.get('layout_tier')
    tt = {'A': 'symmetric cluster (feasible count)', 'round': 'round cluster'}.get(tier, '')
    return (f"{pat}: {PATTERNS.get(pat, {}).get('desc', '')}; {b['N_ps']} sticks + {b.get('N_h', b['N_ps'])} heaters"
            + (f", {tt}" if tt else '') + (f" ({b['layout_group']})" if b.get('layout_group') else ''))


def _heaters(doc, b, ctx, out_dir):
    """Heaters and their current leads: element, sizing, the lead-table costs and losses the
    optimizer used, and (ctx['lead_detail']) the full lead optimization of a top design."""
    opt = ctx['opt']
    hs = b.get('heater', {}) or {}
    el = hs.get('element') or {}
    N = b.get('N_h', b['N_ps'])                     # heaters
    eco = opt['economics']
    ld = b.get('leads')
    doc.para("Every heater sits in its own " + ("rectangular cavity (hairpin heater: two legs side by side)"
                                               if el.get('type') == 'hairpin' else "square cavity")
             + "; every stick is fully surrounded by heaters (layout pattern "
             f"{b.get('layout', 'checkerboard')}: {b['N_ps']} sticks, {N} heaters). The optimizer sizes each design's heater for the "
             f"target charge time (charge_hr {opt['charge_hr']:g} h): the smallest power that charges the block in "
             "that time with the cavity at its minimum clearance; the cavity grows only if the power cap is not "
             "enough. The graphite tube element is sized for that power at the supply voltage (the design variable "
             "heater_V when the run has it). Each heater's "
             "current comes up through the top insulation to the deck in two current leads (supply + return).")
    doc.h2('Heater')
    rows = [
        ('Heaters', f"{N} for {b['N_ps']} sticks ({b.get('layout', 'checkerboard')} layout; each heater charges "
                    f"{b.get('heater_cell_graphite_ratio', 1.0):.2f} of a stick cell's block)"),
        ('Power each (sized for charge_hr)', f"{hs.get('P_heater', np.nan) / 1e3:,.0f} kW; charge {b['t_charge_hr']:.1f} h"),
        ('Cavity', f"{_hcav(b)} (perimeter-equivalent radius / element radius {b['heater_area_ratio']:.2f})"
                   + (f"; minimum heater-wall gap {hs['min_gap'] * 1e3:.0f} mm" if hs.get('min_gap') else '')
                   + (f" (the larger of the mechanical {opt['geometry'].get('heater_gap_mech') or 0.0:g} m and the arc "
                      f"clearance {(0.5 if el.get('type') == 'hairpin' else 1.0) * el.get('V', 0):g} V / "
                      f"{opt['geometry'].get('heater_arc_V_per_in', 7.5):g} V/in"
                      + ("; supply center-tapped to the grounded block, so a leg is at most V / 2 from the wall"
                         if el.get('type') == 'hairpin' else '') + ")"
                      if hs.get('min_gap') and opt['geometry'].get('heater_min_gap') is None else '')),
    ]
    if el:
        rows.append(('Element', _heater_describe(el)))
        if el.get('type') in ('tube', 'hairpin'):
            rows.append(('Electrical', f"{el['V']:g} V DC at full power, {el['I'] / 1e3:,.2f} kA, "
                                       f"{el['R'] * 1e3:.3f} mOhm (graphite resistivity {el['rho_e'] * 1e6:.1f} "
                                       f"uOhm m, the highest over the operating range), {int(el.get('legs', 1))} leg(s)"))
        if el.get('type') == 'hairpin':
            rows += [
                ('Hairpin legs', f"2 tubes OD {el['D'] * 1e3:.0f} mm x {el['t'] * 1e3:.1f} mm wall, {el['pitch'] * 1e3:.0f} mm "
                                 f"pitch = the wider of leg OD and lead hot end ({el.get('D_lead', 0) * 1e3:.0f} mm) + "
                                 f"{el['leg_clearance'] * 1e3:.0f} mm leg-leg clearance (the legs are the full "
                                 f"{el['V']:g} V apart at the top); they see {100 * el['F_ll']:.1f} % of each other"),
                ('CFC bus bar (bottom)', f"{el['bus_side'] * 1e3:.0f} mm square x {el['bus_L'] * 1e3:.0f} mm, "
                                         f"{el['m_bus']:.2f} kg, {el['R_bus'] * 1e3:.2f} mOhm ({el['P_bus'] / 1e3:.1f} kW), "
                                         f"sized to run no hotter than the legs; "
                                         f"${(b.get('heater_cost_parts') or {}).get('cfc_bus', np.nan):,.0f} at "
                                         f"${(b.get('heater_cost_parts') or {}).get('cfc_bus', np.nan) / max(el['m_bus'], 1e-12):,.0f}"
                                         f"/kg CFC. Note: CFC is rated to about 2200 C in inert gas, but the bus "
                                         f"bar runs at the leg temperature (up to the heater peak): it needs a grade "
                                         f"graphitized above the service temperature"),
            ]
            if b.get('heater_cavity_b') and el.get('D_lead', 0) > b['heater_cavity_b']:
                rows.append(('Lead vs cavity', f"the lead hot end ({el['D_lead'] * 1e3:.0f} mm) is wider than the cavity "
                                               f"({b['heater_cavity_b'] * 1e3:.0f} mm): its end overhangs the block top"))
    rows += [
        ('Element graphite', f"{b.get('m_heater_kg', np.nan):,.0f} kg per heater over "
                             + ("the block height only (the leads carry the current through the roof insulation)"
                                if ld else "the block height + top insulation (leads not modeled)")
                             + f", ${b.get('heater_per_kg', np.nan):.2f}/kg; heater ${b.get('heater_cost_each', np.nan):,.0f} each"),
        ('Plant charging draw', f"{b['P_charge_ac_kW'] / 1e3:,.1f} MW AC (all heaters at full power"
                                + (" + lead Joule heat" if ld else '') + f", / eta_in {eco['eta_in']:g})"),
    ]
    doc.kv(rows)
    if not ld:
        doc.para("Heater leads were not modeled in this run (opt['leads']['table'] = None): the element was costed "
                 "through the top insulation and the leads' losses are not in the efficiency.", color=WARN)
        return
    li = (opt.get('leads') or {})
    n_ph = int(li.get('n_per_heater', 2))
    lt = None
    try:
        from .optimize import lead_table
        lt = lead_table(opt)
    except Exception:
        pass
    tab = (lt.data.get('table') if lt else None) or {}
    zones = ' / '.join(tab.get('zones') or ['graphite', 'tungsten', 'copper'])
    cooled = bool(tab.get('cooled', True))             # tables before 2026-11-30 were all water-cooled
    cool_txt = ('the last zone water-cooled along its length' if cooled else
                'the last zone passive (only the terminal clamp at the top face is water-cooled)')
    doc.h2('Current leads in the optimizer (lead table)')
    doc.para(f"Each lead runs from the element at the bottom face of the top Thermax up through it ({b['design']['t_top']:.2f} m, "
             f"the design's t_top) to the deck: {zones} in series, hot to cold, {cool_txt}"
             + (f", the joint after the {tab['idle_break_after']} opened while the heater is off (hold and discharge)"
                if tab.get('idle_break_after') else '') + ". "
             "Before the run, the optimal lead (lowest lifetime cost per lead with the run's costs and electricity "
             "price) was found on a grid of t_top x block T_max at two currents; every design gets its leads' cost "
             "and losses interpolated from that table at its own heater current, t_top and T_max. They are in the "
             "objective, the capex and the round-trip efficiency:")
    doc.bullets([
        "capex: a heater-leads line (lead material + joints"
        + (f" + ${float(lt.data.get('cooling_per_lead') or 0.0):,.0f} per lead for the water cooling"
           if cooled and lt and lt.data.get('cooling_per_lead') else '')
        + "), the lead Joule power on the heater supply and grid interconnect, and the heat the leads reject at their "
        "cold end on the heat-rejection capacity;",
        "energy: lead Joule heat while charging is bought; the heat the leads draw from the storage (net over the "
        "cycle; negative while charging when Joule heat flows down into the block) is put back by the heaters; "
        "dry-cooler fans on the heat the leads reject.",
    ])
    t_ch = b['t_charge_hr']
    t_id = 8760.0 / eco['cycles_per_year'] - t_ch
    rows = [
        ('Lead table', f"{os.path.basename(str(lt.path)) if lt else li.get('table')} (scenario "
                       f"{(lt.data.get('scenario') if lt else None) or 'none'}, "
                       + (f"loss weights {', '.join(f'{w:g}' for w in lt.data['grid']['w'])} $/MWh; this design "
                          f"{b['design'].get('lead_w', float('nan')):.0f} $/MWh)" if lt and getattr(lt, 'has_w', False) else
                          f"{lt.data.get('elec_price') if lt else eco['elec_price']:g} $/MWh)")
                       + (f"; lead table reused from {ctx['lead_table_source']}" if ctx.get('lead_table_source') else '')),
        ('Leads', f"{n_ph} per heater, {n_ph * N} in the plant; {ld['I_kA']:.2f} kA each"
                  + (" (table clamped: design outside its grid)" if ld.get('clamped') else '')),
        ('Per lead, lifetime', f"${ld['total']:,.0f} = capex ${ld['capex']:,.0f} + energy ${ld['energy_cost']:,.0f} "
                               f"(material ${ld['material']:,.0f} before soft costs)"),
        ('Per lead, charging', f"Joule {ld['Q_J_charge'] / 1e3:.2f} kW, from the storage {ld['drain_charge'] / 1e3:+.2f} kW, "
                               f"rejected {ld['Q_rej_charge'] / 1e3:.2f} kW ({t_ch:.1f} h per cycle)"),
        ('Per lead, heater off', f"from the storage {ld['drain_idle'] / 1e3:+.2f} kW, rejected {ld['Q_rej_idle'] / 1e3:.2f} kW "
                                 f"({t_id:.0f} h per cycle)"),
        ('Plant capex line (before soft costs)', f"${lead_capex_line(b):,.0f}"
         if b.get('capex_lines') else '-'),
        ('Plant energy per cycle', f"Joule {b['E_lead_joule_MWh']:,.1f} MWh + from the storage {b['E_lead_drain_MWh']:+,.1f} MWh "
                                   f"= {b['E_lead_lost_MWh']:,.1f} MWh lost ({b['E_lead_lost_MWh'] / eco['eta_in'] / b.get('E_in_all_MWh', b['E_in_MWh']) * 100:.1f}% "
                                   f"of the AC bought, with the supply loss)"),
    ]
    rl = _lead_rte(b, opt)
    if rl and 'standing_pct_day' in b:
        rows.append(('Effect on net RTE', "none: the lead losses are part of the standing loss (and of the electricity "
                                          "opex in a price run), not of the RTE"))
    elif rl:
        rows.append(('Effect on net RTE', f"{b['RTE'] * 100:.2f}% with the leads; {rl[0] * 100:.2f}% for the same design "
                                          f"without their losses (in the objective and every RTE in this report)"))
    doc.kv(rows)

    det = ctx.get('lead_detail')
    doc.h2('Lead design of the optimum (full lead optimization)')
    if not det or not det.get('res', {}).get('ok'):
        doc.para("No feasible lead design: the full lead optimization of this design found no lead within the "
                 "material temperature limits (or the run's YAML config was not given to the report).", color=WARN)
        return
    from . import heater_leads as HL
    c, r = det['ctx'], det['res']
    lead, ch, idle = r['lead'], r['charge'], r['idle']
    rank = det.get('rank', 0)
    doc.para(f"The leads of design #{rank + 1} optimized in full (differential evolution on each zone's diameter and "
             f"length, zones left at the {c['li']['min_zone_len'] * 100:.0f} cm minimum tried removed) with the table's "
             f"settings, at the design's own heater power ({c['P'] / 1e3:,.0f} kW, {c['I'] / 1e3:.2f} kA at {c['V']:g} V), "
             f"t_top {c['L']:.2f} m, block {c['T_min'] - C2K:.0f} - {c['T_max'] - C2K:.0f} C. Charging: hot end at the "
             f"heater limit {c['charge']['T_hot'] - C2K:.0f} C, rated current for {c['charge']['hours']:.0f} h; heater off: "
             f"hot end at the block mean {c['idle']['T_hot'] - C2K:.0f} C for {c['idle']['hours']:.0f} h; Thermax from "
             f"{c['charge']['T_ins_hot'] - C2K:.0f} C (bottom) to {c['li']['T_ins_cold'] - C2K:.0f} C (top).")
    zr, x0 = [], 0.0
    for i, (m, ln, d) in enumerate(zip(lead['mats'], lead['lens'], lead['d'])):
        if ln <= 0:
            continue
        cool = lead['cooled'] and i == len(lead['mats']) - 1
        Tz = ch['T_zone_max'][i]
        zr.append([m + (' (water-cooled)' if cool else ''), f"{x0:.2f} - {x0 + ln:.2f}", f"{ln:.2f}", f"{d * 1e3:.0f}",
                   f"{c['I'] / (math.pi * d * d / 4) / 1e6:.2f}", f"{r['mass_kg'][i]:,.1f}", f"${r['mat_cost'][i]:,.0f}",
                   f"{Tz - C2K:.0f} / {c['mats'][m]['T_max'] - C2K:.0f}"])
        x0 += ln
    doc.table(['zone (hot -> cold)', 'from - to [m]', 'length [m]', 'body dia [mm]', 'A/mm2', 'mass [kg]',
               'material', 'T max / limit [C]'], zr, widths=[1.4, 0.9, 0.7, 0.8, 0.6, 0.7, 0.8, 1.2])
    notes = []
    if lead.get('d_joint'):
        notes.append("Joints: contact diameter = the smaller body diameter (no necks), widening at no more than "
                     f"{lead.get('taper_deg', 60):g} deg to the larger body: " + ", ".join(
                         f"{lead['mats'][j]}/{lead['mats'][j + 1]} {dj * 1e3:.0f} mm" for j, dj in enumerate(lead['d_joint'])) + ".")
    if ch.get('T_joint'):
        notes.append("Joint temperatures while charging: " + ", ".join(
            f"{j['between'][0]}/{j['between'][1]} at {j['x']:.2f} m: {j['T'] - C2K:.0f} C (limit {j['limit'] - C2K:.0f} C)"
            for j in ch['T_joint']) + ".")
    if ch.get('contacts'):
        notes.append("Contacts (inserted over depth x diameter): " + ", ".join(
            f"{k['between'][0]}/{k['between'][1]} {'actuated' if k['actuated'] else 'fixed'}, "
            f"{k['D_j'] * 1e3:.0f} mm x {k['A_c'] / (math.pi * k['D_j']) * 1e3:.0f} mm: {k['R_c'] * 1e6:.2f} uOhm, "
            f"{k['Q_c']:.1f} W" for k in ch['contacts']) + ".")
    if idle.get('open_joint') is not None:
        oj = [j for j in idle.get('T_joint', []) if j.get('actuated') and j.get('T_pin') is not None]
        notes.append(f"Heater off: the joint at {idle['open_joint']:.2f} m is open ({c['li']['break_gap'] * 1e3:.0f} mm gap, "
                     "radiation + argon conduction across it); closed for charging."
                     + (f" Open, its socket face is at {oj[0]['T'] - C2K:.0f} C (limit {oj[0]['limit'] - C2K:.0f} C) and "
                        f"the withdrawn pin at {oj[0]['T_pin'] - C2K:.0f} C, which meets the louvers hot when the joint "
                        "closes (transient not modeled)." if oj else ''))
    if ch.get('R_lead'):
        notes.append(f"Lead resistance {ch['R_lead'] * 1e6:.1f} uOhm: {c['I'] * ch['R_lead']:.2f} V drop "
                     f"({c['I'] * ch['R_lead'] / c['V'] * 100:.1f}% of the supply voltage) while charging.")
    doc.bullets(notes)
    lo = det.get('losses') or HL.losses(c, r)
    lr = [[ph.replace('charging', 'charging (rated current)'), f"{v['hours']:.0f}", f"{v['joule'] / 1e3:.2f}",
           f"{v['conduction'] / 1e3:+.2f}", f"{v['lost'] / 1e3:.2f}", f"{v['lost_pct']:.2f}%", f"{v['E_kWh']:,.0f}"]
          for ph, v in lo['rows'].items()]
    lr.append([('per cycle', {'bold': True}), '', '', '', '', '', (f"{lo['E_cycle_kWh']:,.0f}", {'bold': True})])
    doc.table(['phase', 'h / cycle', 'Joule [kW]', 'from storage [kW]', 'lost [kW]', '% of heater power',
               'kWh / cycle'], lr, widths=[1.6, 0.7, 0.8, 1.0, 0.8, 1.1, 0.9])
    doc.para(f"Lost = Joule heat + net heat drawn from the storage = heat leaving the system (cooling water, terminal "
             f"and the share of the heat put into the insulation that reaches the deck). Per cycle "
             f"{lo['E_cycle_pct']:.2f}% of the heater's charge energy; per lead lifetime ${r['total']:,.0f} = capex "
             f"${r['capex']:,.0f} + energy ${r['energy_cost']:,.0f}.", size=9)
    if det.get('err'):
        from .heater_leads import err_pct
        tv, e = det['table'], det['err']
        doc.table(['per lead', 'lead table (optimizer)', 'full optimization', 'table error'], [
            ['lifetime cost', f"${tv['total']:,.0f}", f"${r['total']:,.0f}", err_pct(e, 'total')],
            ['capex', f"${tv['capex']:,.0f}", f"${r['capex']:,.0f}", err_pct(e, 'capex')],
            ['energy cost', f"${tv['energy_cost']:,.0f}", f"${r['energy_cost']:,.0f}", err_pct(e, 'energy_cost')],
            ['energy lost per cycle', f"{tv['E_cycle_kWh']:,.0f} kWh", f"{lo['E_cycle_kWh']:,.0f} kWh",
             err_pct(e, 'E_cycle_kWh')],
        ], widths=[1.8, 1.7, 1.7, 1.2])
    tried = det.get('tried') or {}
    if len(tried) > 1:
        doc.para("Zone sets tried (lifetime $ per lead): " + "; ".join(
            f"{' / '.join(z)} " + (f"${t['total']:,.0f}" if t.get('ok') else 'no solution')
            + ('' if t.get('feasible', True) else ' (over a T limit)')
            for z, t in sorted(tried.items(), key=lambda kv: kv[1].get('objective', 1e18))) + ".", size=9)
    fig = HL.plot_lead_section(c, r, title=f"Heater lead of design #{rank + 1}: {' / '.join(lead['mats'])}, "
                                           f"${r['total']:,.0f} per lead (lifetime)")
    doc.figure(_png(fig, out_dir, 'heater_lead_section'),
               "One heater lead to scale. Left: section through the top insulation, material zones and bar diameters "
               "(bore gap and Thermax around it). Middle: temperature along the lead while charging and with the "
               "heater off, the undisturbed Thermax profile and each zone's limit. Right: heat per meter: Joule "
               "heating while charging and exchange with the insulation (< 0: heat taken from it).",
               'heater_lead_section')


def _lead_detail_matches(det, b):
    """True if det (heater_leads.lead_for_design result) is for design row b (heater power, t_top, T_max)."""
    try:
        c, d = det['ctx'], b['design']
        return (det['res'].get('ok') and abs(c['P'] / b['heater']['P_heater'] - 1) < 1e-6
                and abs(c['L'] - d['t_top']) < 1e-9 and abs(c['T_max'] - C2K - d['T_max_C']) < 1e-6)
    except (KeyError, TypeError, ZeroDivisionError):
        return False


def ensure_lead_detail(ctx, b, rank=0):
    """The full lead optimization of design row b for the heater section: ctx['lead_detail'] when it is
    for this design, else run here (heater_leads.lead_for_design with ctx['lead_inputs'] and
    ctx['lead_table_settings'], ~3-5 min) when the run modeled the leads. -> lead detail dict or None"""
    from . import optimize as O
    det = ctx.get('lead_detail')
    if det and _lead_detail_matches(det, b):
        return det
    lt = O.lead_table(ctx['opt'])
    if lt is None or not b.get('leads') or ctx.get('base_cfg') is None:
        return None
    from . import heater_leads as HL
    print(f"run report: optimizing the heater leads of design #{rank + 1} in full for the heater section "
          f"(~3-5 min){'; the lead_detail given is for another design' if det else ''}", flush=True)
    det = HL.lead_for_design(ctx['base_cfg'], ctx['opt'], b, ctx.get('lead_inputs'), ctx.get('lead_table_settings'),
                             lt=lt, verbose=False)
    det['rank'] = rank
    return det


def _voltage_study(doc, vs, opt):
    """Heater supply voltage study (optimizer notebook cell heater_voltage; heater_leads.voltage_case):
    the optimum re-evaluated at several heater supply voltages."""
    vs = [c for c in vs if c.get('res')]
    if not vs:
        return
    doc.h2('Heater supply voltage (study of the optimum)')
    doc.para("The optimum re-evaluated with the heater supply voltage changed and its design variables (geometry, "
             "flux, T_max, insulation) fixed. The voltage sets the heater current I = P / V and the tube element: at a "
             "given power its diameter goes as 1 / V and its graphite as 1 / V^2, and a thinner element radiates from "
             "less area, so it runs hotter and the heater search may need more power or a bigger cavity. The heater "
             "search, block walls, leads (from the run's lead table at the new current), RTE and every capex line "
             "are redone; each case's leads are also optimized in full. The minimum heater-wall gap is the arcing "
             "clearance of the voltage (geometry.heater_arc_V_per_in) when geometry.heater_min_gap is None. Not "
             "modeled: element life at its temperature limit, insulation of the leads and terminals at higher DC "
             "voltage, and any change in supply cost with voltage.")
    ref = vs[0]['res']

    def el(r):
        return r['heater']['element']

    from . import heater_leads as HL

    def zones(c):
        L = c['lead']['lead']
        return ' / '.join(f"{HL.symbol(m)} {ln:.2f} m x {d * 1e3:.0f} mm" for m, ln, d in zip(L['mats'], L['lens'], L['d'])
                          if ln > 0)

    spec = [
        ('feasible', lambda r, c: 'yes' if r['feasible'] else 'NO: ' + ', '.join(r.get('violations') or {})),
        ('net RTE, life average', lambda r, c: f"{r['RTE'] * 100:.2f}%"),
        ('  without the lead losses', lambda r, c: f"{_lead_rte(r, opt)[0] * 100:.2f}%"),
        ('initial capex', lambda r, c: f"${r['capex0'] / 1e6:.3f}M"),
        ('objective (capex + opex)', lambda r, c: f"${r['lifetime_cost'] / 1e6:.3f}M"),
        (f"  vs {vs[0]['V']:.0f} V", lambda r, c: f"{(r['lifetime_cost'] - ref['lifetime_cost']) / 1e3:+,.0f} k$"),
        ('heater power / charge time', lambda r, c: f"{r['heater']['P_heater'] / 1e3:.0f} kW / {r['t_charge_hr']:.1f} h"),
        ('heater peak temperature', lambda r, c: f"{r['heater']['T_heater_max'] - C2K:.0f} C"),
        ('min heater-wall gap / cavity', lambda r, c: f"{r['heater']['min_gap'] * 1e3:.0f} mm / " + _hcav(r)),
        ('min block wall between cavities', lambda r, c: f"{r['min_wall'] * 1e3:.0f} mm"),
        ('element OD x wall', lambda r, c: (f"2 legs {el(r)['D'] * 1e3:.0f} x {el(r)['t'] * 1e3:.1f} mm at "
                                            f"{el(r)['pitch'] * 1e3:.0f} mm pitch" if el(r).get('type') == 'hairpin'
                                            else f"{el(r)['D'] * 1e3:.0f} x {el(r)['t'] * 1e3:.1f} mm")),
        ('element R / current', lambda r, c: f"{el(r)['R'] * 1e3:.1f} mOhm / {el(r)['I'] / 1e3:.2f} kA"),
        ('element graphite / heater cost', lambda r, c: f"{r['m_heater_kg']:.0f} kg / ${r['heater_cost_each']:,.0f}"),
        ('grid interconnect', lambda r, c: f"{r['interconnect_kW'] / 1e3:.2f} MW"),
        ('lead, lead table: lifetime $ / plant MWh lost per cycle',
         lambda r, c: f"${r['leads']['total']:,.0f} / {r['E_lead_lost_MWh']:.2f}" + (' *' if r['leads'].get('clamped') else '')),
        ('lead, full optimization: lifetime $ (table error)',
         lambda r, c: f"${c['lead']['total']:,.0f} ({c['lead_err']['total'] * 100:+.1f}%)"),
        ('lead zones (full optimization)', lambda r, c: zones(c)),
    ]
    rows = []
    for lab, f in spec:
        vals = []
        for c in vs:
            try:
                vals.append(f(c['res'], c))
            except (KeyError, TypeError, IndexError, ZeroDivisionError):
                vals.append('-')
        rows.append([lab] + vals)
    w = max(1.0, 4.6 / len(vs))
    doc.table(['heater supply voltage'] + [f"{c['V']:.0f} V DC" for c in vs], rows, widths=[2.2] + [w] * len(vs))
    notes = ["Zones: gr graphite, tu tungsten, co copper (length x body diameter)."]
    if any((c['res'].get('leads') or {}).get('clamped') for c in vs):
        notes.append("* current outside the lead table's grid: the table's per-ampere values at its edge (the full "
                     "optimization above gives the error).")
    doc.para(' '.join(notes), size=9)


STUDY_DIR = 'docs'      # one-off study reports (voltage study, lead comparison) go here


def study_path(kind, run_dir, ext='.docx'):
    """docs/<kind>_<run folder name><ext>, e.g. docs/voltage_study_20261125_001641_p87_pilot.docx."""
    run = os.path.basename(os.path.normpath(str(run_dir or 'run')))
    os.makedirs(STUDY_DIR, exist_ok=True)
    return os.path.join(STUDY_DIR, f"{kind}_{run}{ext}")


def write_voltage_report(vs, opt, run_dir, rank=0, lead_inputs=None, lead_table=None, path=None):
    """Standalone report of a heater supply voltage study (notebook cell heater_voltage; vs = its
    volt_study list of heater_leads.voltage_case results) -> path (default docs/voltage_study_<run>.docx).
    With lead_inputs / lead_table (the notebook's LEAD_INPUTS / LEAD_TABLE) also each voltage's full lead
    design (text + section / temperature figure)."""
    import matplotlib
    import matplotlib.pyplot as plt
    if 'ipykernel' not in sys.modules:
        matplotlib.use('Agg', force=False)
    from . import heater_leads as HL
    from . import optimize as O
    path = path or study_path('voltage_study', run_dir)
    eco = apply_scenario_safe(opt)['economics']
    doc = _Doc()
    doc.title('Heater supply voltage study',
              f"{os.path.basename(os.path.normpath(str(run_dir)))}: design #{rank + 1}, "
              f"{eco.get('cost_scenario') or 'no'} cost scenario, ${eco['elec_price']:g}/MWh. Generated "
              f"{_dt.datetime.now():%Y-%m-%d %H:%M}.")
    _voltage_study(doc, vs, opt)
    ok = [c for c in vs if c.get('res') and c['res'].get('feasible')]
    if len(ok) > 1:
        V = [c['V'] for c in ok]
        fig, axs = plt.subplots(1, 4, figsize=(14, 3.0))
        for ax, (lab, f) in zip(axs, [('net RTE, life average [%]', lambda r: r['RTE'] * 100),
                                      ('initial capex [$M]', lambda r: r['capex0'] / 1e6),
                                      ('objective [$M]', lambda r: r['lifetime_cost'] / 1e6),
                                      ('lead energy lost / cycle [MWh]', lambda r: r['E_lead_lost_MWh'])]):
            ax.plot(V, [f(c['res']) for c in ok], 'o-', color='#1f4e9e', lw=2, ms=8)
            ax.set_xlabel('heater supply voltage [V DC]')
            ax.set_title(lab, fontsize=9)
            ax.set_xticks(V)
            ax.grid(alpha=0.3)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        doc.figure(buf.getvalue(), 'RTE, capex, objective and lead losses against the heater supply voltage, '
                   'design variables fixed.', 'Figure 1')
        lines = [n for n in ok[0]['res']['capex_lines']
                 if max(c['res']['capex_lines'].get(n, 0.0) for c in ok)
                 - min(c['res']['capex_lines'].get(n, 0.0) for c in ok) > 500]
        if lines:
            doc.h2('Capex lines that change with the voltage (before soft costs)')
            doc.table(['capex line'] + [f"{c['V']:.0f} V" for c in ok],
                      [[n] + [f"${c['res']['capex_lines'].get(n, 0.0):,.0f}" for c in ok] for n in lines],
                      widths=[2.8] + [max(1.0, 4.2 / len(ok))] * len(ok), size=8)
    if lead_inputs is not None:
        k = 1
        for c in vs:
            if not c.get('lead'):
                continue
            ctx, _ = HL.design_lead_context(c['cfg'], O.merge(opt, {'heater': {'voltage_override': c['V']}}),
                                            c['res'], lead_inputs, lead_table)
            doc.h2(f"Lead design at {c['V']:.0f} V ({ctx['I'] / 1e3:.2f} kA)")
            for ln in HL.describe(ctx, c['lead'], ' / '.join(c['lead']['lead']['mats'])).splitlines():
                p = doc.d.add_paragraph()
                p.paragraph_format.space_after = doc.Pt(0)
                run = p.add_run(ln)
                run.font.name, run.font.size = 'Consolas', doc.Pt(6.3)
            fig = HL.plot_lead_section(ctx, c['lead'])
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            k += 1
            doc.figure(buf.getvalue(), 'One lead to scale, its temperatures (charging and idle) and heat per meter.',
                       f"Figure {k}")
    doc.save(path)
    return path


def apply_scenario_safe(opt):
    try:
        from .optimize import apply_scenario, merge, OPT_DEFAULTS
        return apply_scenario(merge(OPT_DEFAULTS, opt))
    except Exception:                                # noqa: BLE001
        return opt


def _hcav(r):
    """Heater cavity of a design record: '<side> mm square', '<a> x <b> mm' (hairpin heater, rectangular cavity)
    (round cavities in runs before 2026-12-01: '<D> mm dia')."""
    a, b = r.get('heater_cavity_a'), r.get('heater_cavity_b')
    if a and b and abs(a - b) > 1e-6:
        return f"{a * 1e3:.0f} x {b * 1e3:.0f} mm (hairpin, {r.get('heater_cavity_gap', float('nan')) * 1e3:.0f} mm to the wall)"
    if r.get('heater_cavity_side'):
        return f"{r['heater_cavity_side'] * 1e3:.0f} mm square"
    return f"{r['heater_cavity_D'] * 1e3:.0f} mm dia (round: run before the square heater cavities)"


def _plan2d(doc, p2, out_dir, opt):
    """2-D plan-view conduction of the optimum's full cycle (thermal/plan2d.py)."""
    from . import plan2d as P2
    i = p2['info']
    cap = float((opt.get('geometry') or {}).get('T_cap_C', 2500.0))
    doc.para(f"The 1-D model treats each cell's carbon block as a ring around a round cavity, so it cannot show how "
             f"evenly the block between the {'square and rectangular' if i.get('heater_cavity_ab') else 'square'} "
             f"cavities heats and cools, or whether their orientation "
             f"matters. This section solves transient conduction across one repeating cell of the "
             f"{i['pattern']} lattice (periodic: a cell deep inside the plant; square stick cavities "
             f"{i['S_cav'] * 1e3:.0f} mm and " + (
                 f"rectangular hairpin heater cavities {i['heater_cavity_ab'][0] * 1e3:.0f} x "
                 f"{i['heater_cavity_ab'][1] * 1e3:.0f} mm, each with two round legs"
                 if i.get('heater_cavity_ab') else
                 f"heater cavities {i['S_hcav'] * 1e3:.0f} mm, turned together") + "), averaged "
             f"over the block height and driven by the heat flows of the full-cycle run above. The stick takes the "
             f"1-D model's heat by radiation from its cavity wall to the shade-vane octagon, the heater element "
             f"puts the 1-D heater's heat in the same way: each wall face exchanges in proportion to its view of "
             f"the body (exact 2-D view factors, so corners see less than face centers) and to T^4, at the body "
             f"temperature that carries exactly the 1-D heat. The roof and floor losses are uniform sinks, and the "
             f"walls of each cavity exchange heat across it with the part of their view that is other wall "
             f"(h {i['h_rad']:,.0f} W/m2K at {i['T_ref_C']:.0f} C). One-way: the 1-D run is not corrected. Cell size "
             f"{list(p2['cases'].values())[0]['metrics']['dx'] * 1e3:.0f} mm, {i['dt']:g} s steps, {i['n_cycles']} "
             f"cycles (the last shown).")
    rows = []
    for rot, c in p2['cases'].items():
        mt = c['metrics']
        rows.append([f"{rot:g} deg" + (' (as built)' if abs(rot - i['rot_layout']) < 1e-6 else ''),
                     f"{min(mt['webs'].values()) * 1e3:.0f}", f"{mt['dT_end_charge']:.0f}",
                     f"{mt['dT_discharge_mean']:.0f}", f"{mt['dT_max']:.0f}", f"{mt['T_peak']:.0f}",
                     f"{mt['stick_wall_min_end']:.0f} ({mt['stick_wall_spread_end']:.0f})"])
    doc.table(['cavities', 'thinnest wall [mm]', 'spread end of charge [K]', 'spread through discharge [K]',
               'largest spread [K]', 'hottest block [C]', 'stick wall end of discharge, min (spread) [C]'], rows,
              widths=[1.1, 0.8, 0.9, 1.0, 0.8, 0.9, 1.4], size=8)
    c0 = list(p2['cases'].values())[0]['metrics']
    peak = max(c['metrics']['T_peak'] for c in p2['cases'].values())
    doc.bullets([
        f"The block is hottest at the heater cavity wall at the end of charge: {peak:.0f} C, "
        f"{peak - (i['T_start_C']):.0f} K above the block average at full charge ({i['T_start_C']:.0f} C). The "
        f"optimizer limits the block average (T_max <= {cap:.0f} C), not this local peak. The heater element "
        f"temperature that delivers the heat to these walls peaks at {c0['T_heater_implied_max']:.0f} C (1-D "
        f"model {c0['T_heater_1d_max']:.0f} C).",
        f"The 1-D cell at the end of discharge: block average {c0['one_d_T_avg_end']:.0f} C, cavity wall "
        f"{c0['one_d_wall_end']:.0f} C; the 2-D cell's average {c0['mean_end_discharge']:.0f} C, its stick-cavity "
        f"wall at least {c0['stick_wall_min_end']:.0f} C.",
        f"Mean view factor from the cavity walls to the shade octagon {c0['F_stick_mean']:.2f}, to the heater "
        f"element {c0['F_heater_mean']:.2f}. The lattice holds {c0['graphite_per_stick_m2']:.2f} m2 of block per "
        f"stick (plan), the 1-D cell {c0['one_d_graphite_per_stick_m2']:.2f} m2 (staircase cavities on the grid; "
        f"heat scaled x {c0['heat_scale_stick']:.3f} stick, x {c0['heat_scale_heater']:.3f} heater: the 1-D heater "
        "cell has N_ps / N_h of a stick cell's block, the bulk lattice one) so the 2-D average follows the "
        "1-D swing.",
    ] + ([f"Animation of the cycle: {os.path.basename(p2['animation'])} in the run folder."] if p2.get('animation') else [])
      + [n for c in p2['cases'].values() for n in c['metrics']['notes']])
    doc.figure(_png(P2.plot_maps(p2), out_dir, 'plan2d_maps'),
               "Graphite temperature across one periodic cell of the lattice at the end of charge and of discharge "
               "(last cycle), for each cavity orientation; shared color scale per column. Solid squares: stick "
               "cavities with the shade-vane octagon; dashed: heater cavities with the element.", 'Plan view')
    doc.figure(_png(P2.plot_series(p2), out_dir, 'plan2d_series'),
               "Over the last cycle: block average with its min-max band and the stick-cavity wall minimum "
               "(left; dotted / dash-dot: the 1-D cell's block average and cavity wall), and the spreads "
               "max - min (right).", 'Plan view over the cycle')


def _plant2d(doc, p, out_dir):
    """Whole-plant 2-D transient (thermal/plant2d.py): every stick and heater, edge effects."""
    from . import plant2d as PL
    i, mt, st, he = p['info'], p['metrics'], p['sticks'], p['heaters']
    cal = mt['calibration']
    doc.para(f"The 1-D cells are adiabatic, so every stick and heater in them behaves the same. This section solves "
             f"transient conduction across the whole plant in plan: all {i['N_ps']} sticks and {i['N_h']} heaters of "
             f"the {i['pattern']} layout (cavities at {i['rot']:g} deg), the carbon block filling the convex outline of their "
             f"lattice cells ({mt['graphite_m2']:.1f} m2 in plan, an octagon for a small checkerboard; the 1-D stick "
             f"cells hold {mt['graphite_1d_m2']:.1f} m2, the rest is passive block around the perimeter heaters), "
             f"Thermax in the rest of the hot-zone circle and in the side wall out to "
             f"r = {i['R_o']:.2f} m (k(T), {i['rho_ins']:g} kg/m3, cp {i['cp_ins']:g} J/kgK), and the shell to "
             f"{i['T_amb']:g} C. Averaged over the block height; the roof and floor losses act at each cell's own "
             f"temperature. Each stick has its own shades: it draws the 1-D stick model's heat for its own emitter "
             f"temperature (the target flux while the shades can hold it, fully open below that), and its DC power "
             f"and cell flux follow. The emitter temperature is the view-weighted T^4 mean of the cavity's wall "
             f"surface temperatures, i.e. the uniform wall that sends the shade octagon (taken at one temperature, "
             f"like the liner) the same radiation as the actual distribution around the perimeter; each wall face "
             f"then gives up heat in proportion to its view of the octagon and its own T^4. Each heater runs at the cycle's heater power ({i['P_heater_kW']:,.0f} kW, "
             f"within the element's temperature limit) until the block nearest to it reaches "
             f"{i['T_target_C']:.0f} C (the 1-D charge's end), so the charge time is an output. Cell size "
             f"{mt['dx'] * 1e3:.0f} mm, {i['dt']:g} s steps, {i['n_cycles']} cycles (the last shown; drift over it "
             f"{mt['cycle_drift']:+.1f} K).")
    rel = st['E_elec_kWh'] / st['E_elec_1d_kWh']
    ctr, edge = st['r'] <= st['r'].min() + 1e-6, st['r'] >= st['r'].max() - 1e-6
    opened = np.isfinite(st['t_shade_open_h'])
    doc.bullets([
        f"Sticks: DC per discharge {st['E_elec_kWh'].min():,.0f} - {st['E_elec_kWh'].max():,.0f} kWh against "
        f"{st['E_elec_1d_kWh']:,.0f} kWh for the 1-D cell; center {np.mean(rel[ctr]) * 100:.1f}%, outermost "
        f"{np.mean(rel[edge]) * 100:.1f}% of it. Plant DC per cycle {mt['E_dc_MWh']:,.2f} MWh "
        f"({(mt['E_dc_ratio'] - 1) * 100:+.1f}% vs {i['N_ps']} 1-D cells).",
        (f"{int(opened.sum())} stick(s) reach fully open shades (cell flux below the {mt['flux_target']:.2f} W_t/cm2 "
         f"target), the first after {np.nanmin(st['t_shade_open_h']):.1f} h; lowest cell flux "
         f"{np.nanmin(st['flux_min']):.2f} W_t/cm2." if opened.any() else
         f"Every stick holds the {mt['flux_target']:.2f} W_t/cm2 target to the end of the discharge."),
        f"Emitter temperature at the end of discharge: {np.nanmin(st['T_em_end_C']):.0f} - "
        f"{np.nanmax(st['T_em_end_C']):.0f} C (center {np.mean(st['T_em_end_C'][ctr]):.0f} C, outermost "
        f"{np.mean(st['T_em_end_C'][edge]):.0f} C); wall surface spread around one cavity up to "
        f"{np.nanmax(st['dT_perim_max']):.0f} K during the discharge ({np.nanmax(st['dT_perim_end']):.0f} K at the end).",
        f"Heaters: {he['E_kWh'].min():,.0f} - {he['E_kWh'].max():,.0f} kWh per charge, on for {he['t_on_h'].min():.1f} - "
        f"{he['t_on_h'].max():.1f} h; the plant charge takes {mt['t_charge_h']:.1f} h (1-D heater cell "
        f"{mt['t_charge_1d_h']:.1f} h: it holds N_ps / N_h of a stick cell's block, while a heater in the bulk "
        f"serves a whole stick's). Hottest element {np.nanmax(he['T_el_max_C']):.0f} C.",
        f"Losses per cycle: side wall {mt['E_side_MWh']:.2f} MWh (mean {mt['Q_side_mean_kW']:.0f} kW; shell face "
        f"{mt['T_ins_out_mean']:.0f} C), roof + floor {mt['E_roof_floor_MWh']:.2f} MWh. Graphite {mt['T_low']:.0f} - "
        f"{mt['T_peak']:.0f} C over the cycle.",
        f"Stick model table: offset {cal['offset_K']:+.0f} K from a uniform wall to the 1-D run's mean wall, block "
        f"heat x {cal['scale']:.3f} (the 1-D shades end the discharge {cal['s_end_1d'] / 2 * 100:.0f}% open).",
    ] + list(mt['notes']) + ([f"Animation: {os.path.basename(p['animation'])} in the run folder."] if p.get('animation') else []))
    o = np.argsort(st['r'])
    doc.table(['stick', 'from center [m]', 'DC per discharge [kWh]', '% of 1-D cell', 'shades fully open after [h]',
               'min cell flux [W_t/cm2]', 'emitter at end [C]', 'perimeter spread at end [K]'],
              [[f"S{j + 1}", f"{st['r'][j]:.2f}", f"{st['E_elec_kWh'][j]:,.0f}", f"{rel[j] * 100:.1f}",
                f"{st['t_shade_open_h'][j]:.1f}" if np.isfinite(st['t_shade_open_h'][j]) else 'never',
                f"{st['flux_min'][j]:.2f}", f"{st['T_em_end_C'][j]:.0f}", f"{st['dT_perim_end'][j]:.0f}"] for j in o],
              widths=[0.5, 0.8, 1.0, 0.8, 1.1, 0.9, 0.9, 0.9], size=8)
    o = np.argsort(he['r'])
    doc.table(['heater', 'from center [m]', 'energy per charge [kWh]', 'hours on', 'last off [h into charge]',
               'element max [C]', 'block around it at the end [C]'],
              [[f"H{j + 1}", f"{he['r'][j]:.2f}", f"{he['E_kWh'][j]:,.0f}", f"{he['t_on_h'][j]:.1f}",
                f"{he['t_off_h'][j]:.1f}", f"{he['T_el_max_C'][j]:.0f}", f"{he['T_region_end_C'][j]:.0f}"] for j in o],
              widths=[0.6, 0.9, 1.1, 0.8, 1.2, 1.0, 1.3], size=8)
    doc.figure(_png(PL.plot_maps(p), out_dir, 'plant2d_maps'),
               "Graphite and insulation temperature at the end of charge and of discharge (last cycle), "
               "one color scale. S: stick cavities (shade octagon), H: heater cavities (element); dotted circles: "
               "hot zone and insulation outer face.", 'Whole plant')
    doc.figure(_png(PL.plot_series(p), out_dir, 'plant2d_series'),
               "Every stick through the discharge (DC power, cell flux, emitter temperature) and every heater through the "
               "charge (power, mean graphite temperature around it); color = distance from the plant center. "
               "Bottom right: energy per stick and per heater vs distance from the center.", 'Whole plant over the cycle')


def _png(fig, out_dir, fname):
    """Render a report-made figure to PNG (also saved to <run dir>/figures) and close it."""
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    png = buf.getvalue()
    fdir = os.path.join(out_dir, 'figures')
    os.makedirs(fdir, exist_ok=True)
    with open(os.path.join(fdir, f"{fname}.png"), 'wb') as fh:
        fh.write(png)
    return png


def _rte_parts(b, cy):
    """RTE = delivery x eta_cell x out, with eta_cell = DC / absorbed by the active cells,
    delivery = absorbed / AC bought, out = net AC / DC (inverter + parasitic loads); for the life
    average (optimizer record, if it has the cell energies) and the clean full cycle.
    -> {label: dict}"""
    out = {}
    if b is not None and 'E_cell_abs_MWh' in b and np.isfinite(b.get('eta_cell', np.nan)):
        out['life average (optimizer, screening)'] = dict(
            RTE=b['RTE'], eta=b['eta_cell'], frac=b['RTE_frac_cell'],
            deliv=b['E_cell_abs_MWh'] / b['E_in_MWh'], out=b['E_net_MWh'] / b['E_dc_MWh'])
    if cy is not None and hasattr(cy, 'E_cell_abs'):
        out['clean cells, full cycle (detailed)'] = dict(
            RTE=cy.RTE, eta=cy.eta_cell, frac=cy.RTE_frac_cell,
            deliv=cy.E_cell_abs / getattr(cy, 'AC_in_cycle', cy.AC_in), out=getattr(cy, 'net_cycle', cy.net) / cy.DC)
    return out


def _liner_trajectory(cy):
    """Stick-in discharge steps of the full cycle: axial-mean liner inner-face temperature
    [C], instantaneous cell efficiency P_elec / Q_cell, DC energy per step [J]."""
    r = cy.r_dis
    on = np.asarray(r['ps_active'][1:], bool)
    dt = np.diff(np.asarray(r['time'], float))
    Q = np.asarray(r['Q_cell'][1:], float)
    P = np.asarray(r['P_elec'][1:], float)
    T = np.asarray(r['T_liner'][1:], float)[: len(Q)] - C2K
    ok = on & (Q > 0)
    return T[ok], P[ok] / Q[ok], (P * dt)[ok], np.asarray(r['time'][1:], float)[ok] / 3600


def _opt_cells(doc, case_name, cy, cfg, out_dir):
    """Cell-efficiency section of a run with bandgap-optimized cells (thermal/cells.py)."""
    import matplotlib.pyplot as plt
    from . import cells as CELLS
    case = None
    try:
        case = CELLS.case_from_cfg(cfg['powerstick']) if cfg is not None else None
    except Exception:                                  # noqa: BLE001
        case = None
    case = case or CELLS.get_case(case_name)
    info = None
    try:
        info = CELLS.design_from_cfg(cfg) if cy is not None else None
    except Exception:                                  # noqa: BLE001
        info = None
    doc.h2('Cell efficiency in this run')
    if CELLS.is_ss(case):
        p = case.table.params
        emit = 'blackbody emitter' if p.emissivity == 1.0 else f"gray emitter of emissivity {p.emissivity:g}"
        refl = (f", {(1 - p.a_above) * 100:.3g}% of the above-gap light reflected or shaded (back to the emitter)"
                if p.a_above < 1.0 else '')
        power = (f"a fixed fill factor of {p.ff:g} (P = Jsc x Voc x FF)" if p.ff
                 else f"an ideal diode (n = {p.n_ideal:g}) at its maximum power point")
        doc.para(f"This run uses the {case.name} cells: series-connected 2-junction tandems on the cell contractor's "
                 f"model ({case.source}; table {case.label}, thermal/ss_tandem.py), designed for one emitter (liner "
                 f"inner-face) temperature T_design. Her assumptions: {emit}, view factor 1{refl}, "
                 f"{p.R_sub * 100:g}% sub-gap reflectance, {p.f_parasitic * 100:.3g}% of the absorbed above-gap "
                 f"photons make no current (lost as heat in the cell), Voc = Eg/q - {p.W_oc:g} V at "
                 f"{p.T_ref_C:g} C and {p.dVoc_dT * 1e3:g} mV/C per junction, {power}, cells at a {p.T_sink_C:g} C "
                 f"sink + {p.R_th:g} K cm2/W. The "
                 f"bottom bandgap maximizes the total efficiency at T_design" + (f", lowered by {-case.dEg:.2f} eV for "
                 f"more power per cm2" if case.dEg else '') + f"; the top gap maximizes power for it. The bottom gap "
                 f"sets the cell bin edge; absorptance {case.abs_above:g} above the gap (the {p.f_parasitic * 100:.3g}% "
                 f"loss is inside the efficiency) and {case.abs_below:g} below it. The efficiency applies to the power "
                 f"absorbed ABOVE the gap, eta_inband(T_emitter, T_design), with both gaps fixed away from T_design; "
                 f"all below-gap absorption is heat. The 'DC / absorbed' efficiency in this report (eta_total) therefore "
                 f"includes the below-gap share, and x (1 - D_cell) for deposition wear.")
    else:
        doc.para(f"This run uses the {case.name} cells: bandgap-optimized monolithic series-connected "
                 f"{case.name[0]}-junction cells (thermal/cells.py), designed for one emitter (liner inner-face) "
                 f"temperature T_design. The bottom bandgap sets the cell bin edge; absorptance {case.abs_above:g} above "
                 f"the gap and {case.abs_below:g} below it. The efficiency applies to the power absorbed ABOVE the gap, "
                 f"eta_inband(T_emitter, T_design), with an off-design correction away from T_design; all below-gap "
                 f"absorption is heat. The 'DC / absorbed' efficiency in this report (eta_total) therefore includes the "
                 f"below-gap share, and x (1 - D_cell) for deposition wear.")
    if info:
        doc.kv([('Design emitter temperature', f"{info['T_design_K'] - C2K:.0f} C ({info['source']})"),
                ('Bottom bandgap / bin edge', f"{info['Eg_eV']:.3f} eV / {info['lam_g_um']:.3f} um")]
               + ([('Top bandgap', f"{info['Et_eV']:.3f} eV")] if info.get('Et_eV') is not None else []))
    T = np.array([])
    if cy is not None:
        T, eff, E, th = _liner_trajectory(cy)
    T_d = info['T_design_K'] - C2K if info else (float(np.median(T)) if len(T) else 1800.0)
    fig, axs = plt.subplots(1, 2 if len(T) else 1, figsize=(11, 4.4) if len(T) else (7, 4.4), squeeze=False)
    a = axs[0][0]
    TC = np.linspace(T_d - CELLS.OFF_DESIGN_MAX_C, T_d + CELLS.OFF_DESIGN_MAX_C, 300)
    a.plot(TC, case.eta_inband_pct(TC, T_d), c='#2f6aa8', lw=2, label=f"cells designed for {T_d:.0f} C")
    a.plot(TC, case.eta_inband_opt_pct(TC), c='#888888', lw=1.5, ls='--', label='cells redesigned for each T')
    a.axvline(T_d, c='#555555', lw=0.8, ls=':')
    a.set_xlabel('emitter (liner inner-face) temperature [C]')
    a.set_ylabel('efficiency per above-gap absorbed [%]')
    a.set_title(f"{case.name}: in-band efficiency", fontsize=10)
    a.legend(fontsize=8, loc='lower center')
    a.grid(alpha=.3)
    rows_t = []
    if len(T):
        a = axs[0][1]
        sc = a.scatter(T, eff * 100, c=th, s=14, cmap='plasma', lw=0)
        fig.colorbar(sc, ax=a, label='hours into discharge')
        a.set_xlabel('liner inner-face temperature [C]')
        a.set_ylabel('DC / absorbed by the active cells [%]')
        a.set_title('Optimum, clean discharge: step values (eta_total)', fontsize=10)
        a.grid(alpha=.3)
        Tm = float((T * E).sum() / E.sum())
        rows_t = [('Liner inner face during the discharge (axial mean)', f"{T.min():.0f} - {T.max():.0f} C, "
                                                                        f"output-weighted mean {Tm:.0f} C"),
                  ('Cell efficiency at the steps (DC / absorbed)', f"{eff.min() * 100:.1f} - {eff.max() * 100:.1f}%")]
    fig.tight_layout()
    if rows_t:
        doc.kv(rows_t)
    doc.figure(_png(fig, out_dir, 'cell_efficiency_vs_liner_T'),
               f"Left: {case.name} efficiency per above-gap absorbed power vs emitter temperature, for the design's "
               "cells and (dashed) for cells redesigned at each temperature. Right: the optimum's discharge steps, "
               "DC / all power absorbed by the active cells.", 'cell_efficiency_vs_liner_T')


def _cell_efficiency(doc, b, cy, rows, cfg, out_dir, fixed=None, case=None):
    import matplotlib.pyplot as plt
    from . import optimize as O
    from .properties import panel_efficiency, _PANEL_EFF_COEFFS
    doc.para("Average cell efficiency here = DC out / heat absorbed by the active cells, over the discharge. "
             "RTE / cell efficiency is the fraction of the cells' own efficiency that the plant keeps; it splits "
             "exactly into RTE = delivery x cell efficiency x output, with delivery = heat absorbed by the active "
             "cells / the RTE's AC in (heater supply, absorption on bare and inactive area; the insulation and "
             "heater-lead losses are in the standing loss, not here) and "
             "output = net AC / DC (inverter and parasitic loads: floor-cooling and heat-rejection fans, pumps).")
    parts = _rte_parts(b, cy)
    if not parts:
        doc.para("The optimizer record has no cell energies (run before they were logged) and no full cycle was "
                 "run, so this section is empty.", color=WARN)
        return
    cols = list(parts)
    lab = [('Net round-trip efficiency', 'RTE', '%'), ('Average cell efficiency, DC / absorbed', 'eta', '%'),
           ('RTE / cell efficiency', 'frac', '%'),
           ('  delivery: absorbed by active cells / AC bought', 'deliv', '%'),
           ('  output: net AC / DC (inverter + parasitic loads)', 'out', '%')]
    doc.table(['quantity'] + cols, [[(n, {'bold': True}) if k == 'frac' else n]
                                    + [(f"{parts[c][k] * 100:.1f}%", {'bold': True} if k == 'frac' else {})
                                       for c in cols] for n, k, _ in lab],
              widths=[2.8] + [(doc.width - 2.8) / len(cols)] * len(cols))
    if b is not None and 'E_cell_abs_MWh' not in b:
        doc.para("The optimizer record of this run has no cell energies (logged from 2026-11-23 on), so only the "
                 "full-cycle column is shown and the population statistics below are not available.",
                 size=9, color=DIM)

    pop = [r for r in rows if r.get('feasible') and 'E_cell_abs_MWh' in r and np.isfinite(r.get('eta_cell', np.nan))]
    if pop:
        top = sorted(pop, key=O.obj_rank)[:10]

        def st(rs, k):
            v = np.array([r[k] for r in rs]) * 100
            return f"{v.min():.1f} / {np.median(v):.1f} / {v.max():.1f}%"
        doc.h2('Across the run (feasible designs, life average)')
        doc.table(['quantity', f"all feasible (n = {len(pop):,}): min / median / max",
                   f"10 best: min / median / max"],
                  [[n, st(pop, k), st(top, k)] for n, k in
                   (('RTE / cell efficiency', 'RTE_frac_cell'), ('Average cell efficiency', 'eta_cell'),
                    ('Net RTE', 'RTE'))], widths=[2.0, 2.6, doc.width - 4.6])

    # figure 1: decomposition of the optimum + the run's designs on RTE vs cell efficiency
    key = cols[-1]
    p = parts[key]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    a = ax[0]
    steps = [('AC bought', 1.0), ('absorbed by active cells', p['deliv']), ('DC out', p['deliv'] * p['eta']),
             ('net AC out (= RTE)', p['RTE'])]
    y = np.arange(len(steps))[::-1]
    a.barh(y, [v * 100 for _, v in steps], color=['#9aa5b1', '#5b8fc7', '#2f6aa8', '#1f3f8f'], height=0.6)
    for yi, (n, v) in zip(y, steps):
        a.text(v * 100 + 1, yi, f"{v * 100:.1f}%", va='center', fontsize=9)
    for (yi, (_, v0)), (_, v1), f in zip(zip(y, steps), steps[1:], ('delivery', 'cell efficiency', 'inverter + parasitic loads')):
        a.annotate(f"x {v1 / v0:.3f} ({f})", xy=(102, yi - 0.5), fontsize=8, color='#555555', va='center')
    a.set_yticks(y, [n for n, _ in steps])
    a.set_xlim(0, 135)
    a.set_xlabel('% of AC bought')
    a.set_title(f"Optimum ({key.split(' (')[0]}): RTE = {p['frac'] * 100:.1f}% of cell efficiency", fontsize=10)
    a.grid(alpha=.3, axis='x')
    a = ax[1]
    if pop:
        e = np.array([r['eta_cell'] for r in pop]) * 100
        R = np.array([r['RTE'] for r in pop]) * 100
        c = np.array([O.obj_cost(r) for r in pop]) / 1e6
        sc = a.scatter(e, R, c=c, s=10, cmap='viridis_r', alpha=.7, lw=0)
        fig.colorbar(sc, ax=a, label='capex + O&M opex [$M]' if pop[0].get('objective_mode') in ('min_capex', 'max_rte')
                     else 'objective [$M]')
    pts = [(parts[k]['eta'] * 100, parts[k]['RTE'] * 100, k) for k in cols]
    for (xe, yr, k), mk in zip(pts, ('*', 'D')):
        a.plot(xe, yr, mk, ms=12 if mk == '*' else 7, mfc='#d43c2c' if mk == '*' else 'white', mec='#d43c2c',
               mew=1.5, ls='none', label=f"optimum: {k}")
    lo_x = min([x for x, _, _ in pts] + ([e.min()] if pop else [])) - 2
    hi_x = max([x for x, _, _ in pts] + ([e.max()] if pop else [])) + 2
    lo_y = min([y for _, y, _ in pts] + ([R.min()] if pop else [])) - 2
    hi_y = max([y for _, y, _ in pts] + ([R.max()] if pop else [])) + 2
    xs = np.array([lo_x, hi_x])
    for f in np.arange(0.50, 1.0, 0.05):
        if f * hi_x < lo_y or f * lo_x > hi_y:
            continue                                    # line not in view
        a.plot(xs, f * xs, ls=':', c='#888888', lw=1)
        xl, yl = (hi_x, f * hi_x) if f * hi_x <= hi_y else (hi_y / f, hi_y)    # where it leaves the box
        a.text(xl, yl, f"{f:.0%} ", fontsize=8, color='#666666', ha='right', va='top' if yl == hi_y else 'bottom')
    a.set_xlim(lo_x, hi_x)
    a.set_ylim(lo_y, hi_y)
    a.set_xlabel('average cell efficiency, DC / absorbed [%]')
    a.set_ylabel('net RTE [%]')
    a.set_title('Net RTE vs cell efficiency' + (' (feasible, life average)' if pop else ''), fontsize=10)
    a.legend(fontsize=8, loc='lower right')
    a.grid(alpha=.3)
    fig.tight_layout()
    doc.figure(_png(fig, out_dir, 'rte_vs_cell_efficiency'),
               "Left: the optimum's round trip as a chain, RTE = delivery x cell efficiency x output (inverter + parasitic loads). Right: net RTE "
               "against average cell efficiency; dotted lines = constant RTE / cell efficiency.", 'rte_vs_cell_efficiency')

    # figure 2: cell efficiency vs liner temperature (the fit the model uses)
    from .cells import get_case
    if fixed is None and get_case(case) is not None:
        _opt_cells(doc, case, cy, cfg, out_dir)
        return
    if fixed is not None:
        doc.h2('Cell efficiency in this run')
        doc.para(f"This run uses a flat {fixed * 100:.0f}% cell efficiency (optimizer input cells.efficiency, set by "
                 f"the cost scenario): no dependence on the emitter (liner) temperature or the flux; x (1 - D_cell) "
                 f"for deposition wear, so the average cell efficiency above is {fixed * 100:.0f}% x (1 - D_cell).")
        return
    bg = float(cfg['emissivity_tables'][0]['value'][0][0][1])
    _ce = _PANEL_EFF_COEFFS[bg]
    flux_t = float((b or {}).get('design', {}).get('avg_flux') or cfg['storage']['avg_flux'])
    T = np.array([])
    if cy is not None:
        T, eff, E, th = _liner_trajectory(cy)
    fig, axs = plt.subplots(1, 2 if len(T) else 1, figsize=(11, 4.4) if len(T) else (7, 4.4), squeeze=False)
    rows_t = []
    for i, a in enumerate(axs[0]):
        zoom = i == 1
        if zoom:
            pad = max(25.0, 0.3 * (T.max() - T.min()))
            TC = np.linspace(T.min() - pad, T.max() + pad, 200)
        else:
            TC = np.linspace(1000, 2600, 400)
        a.plot(TC, panel_efficiency(bg, TC + C2K) * 100, c='#555555', lw=2, label='fit, no flux derate')
        for fl, ls in ((flux_t, '-'), (2 * flux_t, '--')):
            a.plot(TC, panel_efficiency(bg, TC + C2K, flux=fl) * 100, c='#2f6aa8', lw=2, ls=ls,
                   label=f"fit at {fl:.1f} W_t/cm2" + (' (flux target)' if fl == flux_t else ''))
        if len(T):
            a.axvspan(T.min(), T.max(), color='#f2c14e', alpha=.2, lw=0, label='liner range, optimum discharge')
        if zoom:
            sc = a.scatter(T, eff * 100, c=th, s=14, cmap='plasma', zorder=3, lw=0,
                           label='optimum, clean discharge: step values')
            fig.colorbar(sc, ax=a, label='hours into discharge')
            a.set_title('Zoom on the operating range', fontsize=10)
        else:
            a.set_title(f"Fit used in the model (band gap {bg:g} um)", fontsize=10)
            a.legend(fontsize=8, loc='lower center')
        a.set_xlabel('liner inner-face (emitter) temperature [C]')
        a.set_ylabel('cell efficiency, DC / absorbed [%]')
        a.grid(alpha=.3)
    if len(T):
        Tm = float((T * E).sum() / E.sum())
        rows_t = [('Liner inner face during the discharge (axial mean)', f"{T.min():.0f} - {T.max():.0f} C, "
                                                                        f"output-weighted mean {Tm:.0f} C"),
                  ('Cell efficiency at the steps (DC / absorbed)', f"{eff.min() * 100:.1f} - {eff.max() * 100:.1f}%"),
                  ('Peak of the fit (no derate)', f"{-_ce[1] / (2 * _ce[0]) - C2K:.0f} C, "
                                                  f"{panel_efficiency(bg, -_ce[1] / (2 * _ce[0])) * 100:.1f}%")]
    fig.tight_layout()
    doc.h2('Cell efficiency vs liner temperature')
    doc.para(f"The model's cell efficiency is a quadratic fit in the emitter temperature (the liner inner face; "
             f"thermal.properties.panel_efficiency, band gap {bg:g} um), derated for flux: "
             f"eta = eta_0(T) x 0.998^(2 x flux x (1 - eta_0)), then x (1 - D_cell) for deposition wear. "
             f"The points are the optimum's clean discharge; they sit a little off the target-flux curve because "
             f"the flux and the liner temperature vary along the stick and over time.")
    if rows_t:
        doc.kv(rows_t)
    doc.figure(_png(fig, out_dir, 'cell_efficiency_vs_liner_T'),
               "Cell efficiency vs liner inner-face temperature: the fit used in this study (no derate, at the "
               "optimum's flux target and twice it) and the optimum's discharge steps.", 'cell_efficiency_vs_liner_T')


def _verified(doc, ver):
    rows = []
    for i, (r, rv) in enumerate(ver):
        rows.append([i + 1, f"{r['RTE'] * 100:.1f}%", f"{rv.get('RTE', np.nan) * 100:.1f}%", r['N_ps'],
                     rv.get('N_ps', '-'), f"{r['T_min_C']:.0f}", f"{rv.get('T_min_C', np.nan):.0f}",
                     'yes' if rv.get('feasible') else f"no {rv.get('violations')}"])
    doc.table(['rank', 'RTE (screening)', 'RTE (detailed)', 'sticks (screening)', 'sticks (detailed)',
               'T_min C (screening)', 'T_min C (detailed)', 'feasible (detailed)'], rows)


TRIM_TEXT = {
    'in band': 'the optimum is within the band at detailed settings',
    'not limiting': ('the target does not limit the design: no cheaper design was found that missed only the RTE '
                     'target, so the cheapest design already beats it (the flat part of a capex vs RTE curve)'),
    'cheaper above band': ('a design above the band was cheaper than every design found within it: the target is '
                           'not limiting there; the cheaper design is kept'),
    'not reached': ('no design within the band was found (the RTE steps with the stick count, for example); the '
                    'cheapest design at or above the target is kept'),
    'failed': 'no design at or above the target at detailed settings',
}


def _trim(doc, t):
    """RTE trim (thermal/rte_target.py): status, the optimizer's best at detailed settings, the line search."""
    bd = t.get('best_det') or {}
    row = t.get('row') or {}
    doc.para("The optimizer searches at screening settings and stops on a capex stall, so its best design can sit a "
             "little above the target, and screening and detailed settings differ by about 0.1 point of RTE. The "
             "optimum is brought to the band at detailed settings by a line search toward a nearby design (method in "
             "thermal/rte_target.py).")
    rows = [
        ('Target', f"{t['target'] * 100:.2f}% net RTE, band {t['target'] * 100:.2f} - {(t['target'] + t['tol']) * 100:.2f}%"),
        ('Status', f"{t.get('status')}: {TRIM_TEXT.get(t.get('status'), '')}"),
        ('Target limiting the design', 'yes' if t.get('limiting') else 'no'),
        ("Optimizer's best at detailed settings", f"RTE {bd.get('RTE', np.nan) * 100:.2f}%, capex + O&M opex "
                                                  f"{_M(bd.get('capex_total', np.nan))}"),
    ]
    if t.get('partner'):
        pa = t['partner']
        rows.append(('Line search toward', f"a design at RTE {pa['RTE'] * 100:.2f}% (screening), capex + O&M opex "
                                           f"{_M(pa['capex_total'])}, distance {pa['dist']:.3f} (normalized)"))
    if row:
        rows.append(('Result (the optimum in this report)', f"RTE {row['RTE'] * 100:.2f}%, capex + O&M opex "
                                                            f"{_M(row['capex_total'])}"))
    if t.get('in_band_alternative'):
        a = t['in_band_alternative']
        rows.append(('Cheapest design within the band', f"RTE {a['RTE'] * 100:.2f}%, capex + O&M opex {_M(a['capex_total'])}"))
    rows.append(('Detailed evaluations', f"{t.get('n_evals', '-')} in {t.get('wall_min', np.nan):.1f} min"))
    doc.kv(rows, w0=2.6)
    if t.get('points'):
        doc.table(['round', 'position on the line', 'RTE (detailed)', 'capex + O&M opex', 'feasible'],
                  [[pt['round'], f"{pt['t']:.3f}", f"{pt['RTE'] * 100:.2f}%" if pt.get('RTE') is not None else '-',
                    _M(pt['capex_total']) if pt.get('capex_total') is not None else '-',
                    'yes' if pt['feasible'] else f"no {pt.get('violations') or ''}"] for pt in t['points']], size=8)


def _top(doc, best, n=10):
    rows = []
    for i, r in enumerate(best[:n]):
        d = r['design']
        rows.append([i + 1, f"{r['RTE'] * 100:.1f}", r['N_ps'], f"{d['liner_side'] * 1e3:.0f}",
                     f"{d['ps_side'] * 1e3:.0f}", f"{d['L']:.2f}", f"{d['H_block']:.2f}", f"{d['avg_flux']:.1f}",
                     f"{d['shade_thickness'] / INCH:.3f}", f"{d['t_side']:.2f} / {d['t_top']:.2f}",
                     f"{d['T_max_C']:.0f}", f"{r['T_min_C']:.0f}"])
    doc.table(['rank', 'RTE %', 'sticks', 'liner mm', 'stick mm', 'L m', 'block H m', 'flux W_t/cm2', 'shade in',
               'insul. side / top m', 'T_max C', 'T_min C'], rows, size=8)


def _costs(doc, b, opt, opt_inputs, verified):
    from . import optimize as O
    soft = 1 + opt['economics']['soft_cost_frac']
    min_capex = O.objective_mode(opt) == 'min_capex'
    doc.h2('Cost results for the optimum')
    if min_capex:
        kv = [('Objective: capex + O&M opex', _M(b['capex_total']))]
    elif O.objective_mode(opt) == 'max_rte':
        kv = [('Objective: the highest net RTE', f"{b['RTE'] * 100:.2f}%"),
              ('Capex + O&M opex', _M(b['capex_total']))]
    else:
        kv = [('Objective: capex + opex (lifetime cost)', _M(b['lifetime_cost']))]
    kv += [('Capex (installed, incl. soft costs)', _M(_capex(b))),
           ('O&M opex over the life (cell replacements + cleanings)', _M(_om(b))
            + (f" present value at {b['discount_rate'] * 100:g}% ({_M(b['opex_om_nominal'])} undiscounted)"
               if b.get('discount_rate') else ''))]
    if O.capex_modes(opt):
        kv += [('Energy lost over the life (every loss of the design cycle)',
                f"{b.get('E_lost_life_MWh', np.nan):,.0f} MWh (not priced)")]
    else:
        kv += [('Electricity opex over the life (every loss of the design cycle)',
                f"{_M(b['loss_cost'])} at ${opt['economics']['elec_price']:.0f}/MWh"
                + (f", present value ({_M(b['opex_elec_nominal'])} undiscounted)" if b.get('discount_rate') else '')
                + (f"; of which standing losses {_M(b['opex_elec_standing'])}" if 'opex_elec_standing' in b else '')),
               ('Opex over the life (O&M + electricity)', _M(_om(b) + b['loss_cost']))]
    kv += [('Cell replacement', f"{b['n_rep']} x {_M(b['rep_cost'])}"),
           ('Bare-area cleaning', f"{b['n_clean']} x {_M(b['clean_cost'])}")]
    doc.kv(kv, w0=3.2)
    cl = sorted(b['capex_lines'].items(), key=lambda kv: -kv[1])
    tot = sum(v for _, v in cl)
    rows = [[k, _M(v * soft), f"{v / tot * 100:.1f}%"] for k, v in cl]
    rows.append([('capex (installed)', {'bold': True}), (_M(b['capex0']), {'bold': True}), ''])
    doc.h2('Capex breakdown (installed, incl. soft costs)')
    doc.table(['item', 'cost', 'share'], rows, widths=[4.0, 1.4, 1.0])
    if verified and O.objective_mode(opt) == 'max_rte':
        doc.h2('Detailed-settings check of the top designs: RTE and costs')
        doc.table(['rank', 'RTE (screening)', 'RTE (detailed)', 'capex + O&M (screening)', 'capex + O&M (detailed)'],
                  [[i + 1, f"{r['RTE'] * 100:.2f}%", f"{rv.get('RTE', np.nan) * 100:.2f}%", _M(r['capex_total']),
                    _M(rv.get('capex_total', np.nan))] for i, (r, rv) in enumerate(verified)])
    elif verified:
        doc.h2('Detailed-settings check of the top designs: costs')
        doc.table(['rank', 'objective (screening)', 'objective (detailed)', 'capex + O&M (screening)',
                   'capex + O&M (detailed)'],
                  [[i + 1, _M(O.obj_cost(r)), _M(O.obj_cost(rv) if O.obj_cost(rv) is not None else np.nan), _M(r['capex_total']),
                    _M(rv.get('capex_total', np.nan))] for i, (r, rv) in enumerate(verified)])
    doc.h2('Cost and economic assumptions')
    _input_tables(doc, opt, opt_inputs, include=COST_GROUPS)


def _input_tables(doc, opt, opt_inputs, include=None, exclude=()):
    flat = _flatten({k: v for k, v in opt.items() if not k.startswith('_') and k != 'design_vars'})
    given = set(_flatten(opt_inputs or {}))
    srcs = opt.get('_sources') or {}
    groups = {}
    for k, v in flat.items():
        g = k.split('.')[0] if '.' in k else 'plant'
        if (include and g not in include) or g in exclude:
            continue
        groups.setdefault(g, []).append((k, v))
    for g, items in groups.items():
        rows = []
        for k, v in items:
            unit, sc, desc = DESC.get(k, ('', 1, ''))
            vv = v * sc if isinstance(v, (int, float)) and not isinstance(v, bool) and sc != 1 else v
            est = 'placeholder' in desc.lower()
            rows.append([k.split('.', 1)[-1] if '.' in k else k, _fmt(vv), unit,
                         (desc.replace(' (placeholder)', '') + (' [estimate]' if est else ''),
                          {'color': WARN} if est else {}),
                         (srcs[k], {'color': WARN, 'italic': True}) if str(srcs.get(k, '')).startswith('scenario')
                         else '' if k in given else ('default', {'color': DIM, 'italic': True})])
        doc.para(g, size=10).runs[0].bold = True
        doc.table(['input', 'value', 'unit', 'description', ''], rows, widths=[1.7, 0.8, 0.7, 3.3, 0.6])


DESIGN_KEYS = {'storage.L', 'storage.block_height', 'storage.avg_flux', 'powerstick.liner_side_len',
               'powerstick.side_len', 'shade.thickness', 'tank.t_side', 'tank.t_top', 'tank.L_bot'}
SIZED_KEYS = {'storage.T_min', 'storage.block_temp_range', 'storage.volume_factor', 'heater.area_ratio',
              'heater.max_power'}


def as_run_cfg(base_cfg, best, opt):
    """Model config of the optimum as the optimizer ran it (optimize.design_cfg with the
    screening fidelity, plus the sizing outputs: T_min / swing / volume factor from the
    shade-open sizing, heater cavity and power from the heater search) and the source of
    every value. -> (cfg, {dotted key: source})"""
    from . import optimize as O
    d = dict(best['design'], T_min_guess_C=best['T_min_C'])
    cfg = O.design_cfg(base_cfg, d, opt)
    s, h = cfg['storage'], cfg['heater']
    s['T_min'] = best['T_min_C'] + C2K
    s['block_temp_range'] = best['swing']
    s['volume_factor'] = best['volume_factor']
    h['area_ratio'] = best['heater_area_ratio']
    P = (best.get('heater') or {}).get('P_heater')
    if P is not None:
        h['max_power'] = P
    base_flat = _flatten(base_cfg)
    src = {}
    for k, v in _flatten(cfg).items():
        if k in DESIGN_KEYS and not (k == 'tank.L_bot' and 'L_bot' not in best['design']):
            src[k] = 'design variable'
        elif k in SIZED_KEYS:
            src[k] = 'pinned (source optimum)' if opt.get('pinned') else 'sizing output'
        elif k not in base_flat or base_flat[k] != v:
            src[k] = 'optimizer input'
            o = (opt.get('_sources') or {})
            sk = ('costs.iso_graphite_per_kg' if k == 'tank.costs.column_graphite_per_kg'
                  else 'tank_costs.' + k.split('.')[-1] if k.startswith('tank.costs.') else None)
            if sk and str(o.get(sk, '')).startswith('scenario'):
                src[k] = o[sk]
            elif sk:
                src[k] = 'optimizer cost input'
        else:
            src[k] = 'YAML'
    return cfg, src


def _model_settings(doc, cfg, src=None):
    """Switches, emissivity table and every model setting; with src (as_run_cfg) the values
    are the optimum's as run, labeled by source."""
    src = src or {}
    flat = _flatten({k: v for k, v in cfg.items() if k != 'emissivity_tables'})
    lab = lambda k: (src.get(k, 'YAML'), {'color': DIM, 'italic': True}) if src else ''
    doc.h2('Switches')
    doc.table(['option', 'value', 'source'] if src else ['option', 'value'],
              [[k, (_fmt(v), {'bold': True})] + ([lab(k)] if src else []) for k, v in flat.items()
               if isinstance(v, bool)], widths=[3.5, 1.0, 1.6] if src else [3.5, 1.0])
    try:
        tab = cfg['emissivity_tables'][0]['value']
        doc.h2('Stick emissivity table')
        doc.table(['wavelength band [um]', 'active cells', 'bare', 'inactive'],
                  [[f"{r[0][0]:g} - {r[0][1]:g}", r[1], r[2], r[3]] for r in tab], widths=[1.8, 1.2, 1.2, 1.2])
    except Exception:
        pass
    if src:
        doc.h2('All model settings of the optimum, as run')
        doc.para("Sources: YAML = tinless_model_input.yaml; optimizer input = replaced by the optimizer for every "
                 "design (targets, screening mesh / rays / timestep limits); design variable = the optimum's value; "
                 "sizing output = from the shade-open sizing or the heater search. Temperatures in K (model) and C "
                 "(tank). heater.max_power is the searched heater power (the YAML gives max_power_per_m as the cap).",
                 size=9, color=DIM)
        doc.table(['key', 'value', 'source'],
                  [[k, _fmt(v), lab(k)] for k, v in flat.items() if not isinstance(v, bool)],
                  widths=[3.0, 2.3, 1.8], size=8)
    else:
        doc.h2('All model (YAML) settings')
        doc.table(['YAML key', 'value', ''],
                  [[k, _fmt(v), ('replaced per design by the optimizer', {'color': DIM, 'italic': True})
                    if k in SET_BY_OPTIMIZER else ''] for k, v in flat.items() if not isinstance(v, bool)],
                  widths=[3.0, 2.0, 2.1], size=8)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def _src_label(m):
    sc = m.get('source_scenario')
    return f"{sc.upper() if sc else 'source'} {float(m.get('source_P_rated') or 0) / 1e6:g} MW"


def _matched(doc, b, m, opt):
    """Matched case (thermal/matched.py): this plant beside the source optimum (re-evaluated) and, if given,
    the optimum of a comparison run (e.g. the Pilot optimization)."""
    from . import optimize as O
    ref, cmp_ = m.get('ref') or {}, m.get('compare_row')
    sc = (O.scenario_name(opt) or 'custom').upper()
    pin = opt.get('pinned') or {}
    free = pin.get('free_vars') or []
    ph = pin.get('heater') or {}
    doc.para(f"This {opt['P_rated'] / 1e6:g} MW plant is not optimized for its rating: it is built from the "
             f"optimum of {m['source_run']} ({_src_label(m)}) with the {sc} cost and performance assumptions "
             f"(costs, cell efficiency, inverter efficiency, parasitic loads) at {opt['P_rated'] / 1e6:g} MW. Kept "
             f"from the source: stick and liner size, stick length, stick cavity (liner + shade), block height, flux "
             f"target, shade thickness, block T_max and T_min, block per stick (so the stick-heater spacing), the "
             f"heater power and cavity size, and the layout pattern; "
             + (f"the heater element too, at the source's {ph.get('source_voltage', float('nan')):g} V supply. "
                if ph.get('voltage_from', 'case') == 'source' or ph.get('voltage') == ph.get('source_voltage') else
                f"the heater element is re-sized for that power at this plant's {ph.get('voltage', float('nan')):g} V "
                f"supply (source {ph.get('source_voltage', float('nan')):g} V). ")
             + f"The stick count follows from the rating (smallest feasible count of the pattern). "
             + (f"Optimized for this plant: {', '.join(free)}." if free else "Nothing was optimized for this plant.")
             + " The source optimum was re-evaluated with the current model first; those are the values below "
               "(its logged values may differ if the model changed since that run).")
    cols = [f"{_src_label(m)} optimum (re-evaluated)", f"this plant ({sc} {opt['P_rated'] / 1e6:g} MW, matched)"]
    if cmp_:
        cols.append(f"{(cmp_.get('_scenario') or '').upper()} {float(cmp_.get('_P_rated') or 0) / 1e6:g} MW optimum "
                    f"({os.path.basename(os.path.normpath(m.get('compare_run') or ''))})")
    recs = [ref, b] + ([cmp_] if cmp_ else [])
    P = [float(m.get('source_P_rated') or np.nan), float(opt['P_rated'])] + (
        [float(cmp_.get('_P_rated') or np.nan)] if cmp_ else [])

    def g(r, k, sc_=1.0, f='.2f', unit=''):
        v = r.get(k, (r.get('design') or {}).get(k))
        return '-' if v is None else format(float(v) * sc_, f) + unit

    def hp(r):
        h = r.get('heater') or {}
        el = h.get('element') or {}
        kind = (f", hairpin legs OD {el['D'] * 1e3:.0f} mm" if el.get('type') == 'hairpin' else f", tube OD {el['D'] * 1e3:.0f} mm")
        return (f"{h.get('P_heater', np.nan) / 1e3:,.0f} kW" + (kind if el.get('D') else '')
                + (f", {el['V']:g} V" if el.get('V') else ''))

    lines = [
        ('Cost scenario', [str(m.get('source_scenario') or '-').upper(), sc, (cmp_ or {}).get('_scenario', '-').upper()]),
        ('Rating', [f"{p / 1e6:g} MW" for p in P]),
        ('Sticks + heaters (layout)', [f"{r.get('N_ps')} + {r.get('N_h')} ({r.get('layout', '-')})" for r in recs]),
        ('Stick side x length', [f"{r['design']['ps_side'] * 1e3:.0f} mm x {r['design']['L']:.2f} m" for r in recs]),
        ('Liner side', [g(r, 'liner_side', 1e3, '.0f', ' mm') for r in recs]),
        ('Shade thickness', [g(r, 'shade_thickness', 1 / INCH, '.3f', ' in') for r in recs]),
        ('Flux target', [g(r, 'avg_flux', 1, '.1f', ' W_t/cm2') for r in recs]),
        ('Block height', [g(r, 'H_block', 1, '.2f', ' m') for r in recs]),
        ('Block T_min - T_max', [f"{r['T_min_C']:.0f} - {r['design']['T_max_C']:.0f} C" for r in recs]),
        ('Stick cavity', [f"{math.pi * r.get('r_in', np.nan) / 2 * 1e3:.0f} mm square" for r in recs]),
        ('1-D analysis cell outer radius', [f"{r.get('r_out', np.nan):.3f} m" for r in recs]),
        ('Heater cavity', [_hcav(r) if (r.get('heater_cavity_side') or r.get('heater_cavity_D')) else '-' for r in recs]),
        ('Stick-heater spacing', [g(r, 'pitch', 1, '.3f', ' m') for r in recs]),
        ('Thinnest block wall', [g(r, 'min_wall', 1e3, '.0f', ' mm') for r in recs]),
        ('Heater', [hp(r) for r in recs]),
        ('Charge time', [g(r, 't_charge_hr', 1, '.1f', ' h') for r in recs]),
        ('Insulation side / top / bottom stack', [f"{r['design']['t_side']:.2f} / {r['design']['t_top']:.2f} / "
                                                  f"{r['design'].get('L_bot', np.nan):.2f} m" for r in recs]),
        ('Tank', [f"{r.get('D_tank', np.nan):.1f} m dia x {r.get('H_tank', np.nan):.1f} m" for r in recs]),
        ('Insulation heat loss (cycle average)', [g(r, 'loss_pct_day', 1, '.2f', ' %/day') for r in recs]),
        ('Standing loss (insulation + leads)', [g(r, 'standing_pct_day', 1, '.2f', ' %/day') for r in recs]),
        ('Standing loss, grid electricity', [g(r, 'standing_MWh_day', 1, ',.1f', ' MWh/day') for r in recs]),
        ('Energy per stick per discharge (clean)', [g(r, 'E_stick_fresh_kWh', 1, ',.0f', ' kWh') for r in recs]),
        ('Average cell efficiency (life average)', [g(r, 'eta_cell', 100, '.1f', '%') for r in recs]),
        ('Net RTE (life average, conversion only)', [g(r, 'RTE', 100, '.2f', '%') for r in recs]),
        ('Grid interconnect', [g(r, 'interconnect_kW', 1e-3, '.2f', ' MW') for r in recs]),
        ('Capex (installed)', [g(r, 'capex0', 1e-6, ',.1f', ' $M') for r in recs]),
        ('Capex per kW rated', [f"${r['capex0'] / (p / 1e3):,.0f}/kW" if r.get('capex0') and p == p else '-'
                                for r, p in zip(recs, P)]),
        ('O&M opex (life)', [f"{_om(r) / 1e6:,.1f} $M" if r.get('capex_total') is not None else '-' for r in recs]),
        ('Electricity opex (life)', [g(r, 'loss_cost', 1e-6, ',.1f', ' $M') for r in recs]),
        ('Lifetime cost (capex + opex)', [g(r, 'lifetime_cost', 1e-6, ',.1f', ' $M') for r in recs]),
        ('Lifetime cost per kW rated', [f"${r['lifetime_cost'] / (p / 1e3):,.0f}/kW" if r.get('lifetime_cost') and p == p else '-'
                                        for r, p in zip(recs, P)]),
    ]
    doc.table(['quantity'] + cols, [[k] + v[:len(cols)] for k, v in lines],
              widths=[1.9] + [(7.0 - 1.9) / len(cols)] * len(cols), size=8)
    if not ref.get('feasible', True):
        doc.para(f"The source optimum is not feasible under the current model (violations {ref.get('violations')}); "
                 f"its sizing and heater were still used.", color=WARN)
    if cmp_:
        if not cmp_.get('heater_cavity_side'):
            doc.para("The comparison run was made before the square heater cavities (2026-12-01); re-run it for a "
                     "like-for-like comparison.", color=WARN)
        same_price = abs(float((opt.get('economics') or {}).get('elec_price') or 0) - float(cmp_.get('_elec_price') or -1)) < 1e-6
        dc, dl, dr = b['capex0'] - cmp_['capex0'], b['lifetime_cost'] - cmp_['lifetime_cost'], b['RTE'] - cmp_['RTE']
        doc.h2('Cost of building the pilot from the full-scale design')
        doc.bullets([
            f"Net RTE {b['RTE'] * 100:.2f}% vs {cmp_['RTE'] * 100:.2f}% for the best {sc} plant ({dr * 100:+.2f} points).",
            f"Capex (installed) ${b['capex0'] / 1e6:,.1f}M vs ${cmp_['capex0'] / 1e6:,.1f}M "
            f"({dc / 1e6:+,.1f}M, {dc / cmp_['capex0'] * 100:+.0f}%).",
            f"Lifetime cost (capex + opex) ${b['lifetime_cost'] / 1e6:,.1f}M vs ${cmp_['lifetime_cost'] / 1e6:,.1f}M "
            f"({dl / 1e6:+,.1f}M, {dl / cmp_['lifetime_cost'] * 100:+.0f}%)"
            + ('' if same_price else ' (the comparison run used a different electricity price: compare capex and RTE '
                                     'rather than lifetime cost)') + '.',
            f"Plant: {b['N_ps']} sticks + {b.get('N_h')} heaters vs {cmp_['N_ps']} + {cmp_.get('N_h')} "
            f"({cmp_.get('layout', '-')}); tank {b['D_tank']:.1f} m vs {cmp_['D_tank']:.1f} m diameter.",
        ])


def report_filename(opt, out_dir=None):
    """report_<SCENARIO>_<MW>MW_p<price>_<YYYYMMDD>.docx, e.g. report_NOAK_25MW_p250_20261201.docx (an RTE-target
    run: _rte<target x 1000> in place of _p<price>). The date is the run's (its folder name starts with
    YYYYMMDD_), else today; no cost scenario -> 'custom'."""
    import re
    from . import optimize as O
    sc = O.scenario_name(apply_scenario_safe(opt))
    mw = float(opt.get('P_rated') or O.OPT_DEFAULTS['P_rated']) / 1e6
    price = float((opt.get('economics') or {}).get('elec_price') or 0.0)
    m = re.match(r'(\d{8})_', os.path.basename(os.path.normpath(str(out_dir or ''))))
    date = m.group(1) if m else _dt.datetime.now().strftime('%Y%m%d')
    label = {'pilot': 'Pilot', 'foak': 'FOAK', 'noak': 'NOAK'}.get(sc, sc or 'custom')
    pin = (opt.get('pinned') or {})
    tag = f"_{pin.get('label', 'pinned')}" if pin else ''          # matched case: report_Pilot_1MW_p250_matched_<date>
    if O.objective_mode(opt) == 'min_capex':                       # RTE-target case: report_NOAK_25MW_rte300_<date>
        return f"report_{label}_{mw:g}MW_rte{O.rte_floor(opt) * 1000:.0f}{tag}_{date}.docx"
    if O.objective_mode(opt) == 'max_rte':                         # maximum-RTE case: report_NOAK_25MW_rtemax_<date>
        return f"report_{label}_{mw:g}MW_rtemax{tag}_{date}.docx"
    return f"report_{label}_{mw:g}MW_p{price:.0f}{tag}_{date}.docx"


def write_report(out_dir, ctx):
    """ctx keys: opt, opt_inputs, base_cfg, rows, best, figs (FigureStore), run (dict of DE
    settings), de (scipy result or None), verified [(screening row, detailed res)], cycle
    (thermal.cycle result or None), yaml_path, notebook; lead_detail (heater_leads.lead_for_design of
    best[0]; optimized here when missing or for another design and the run modeled the leads, with
    lead_inputs / lead_table_settings = the notebook's LEAD_INPUTS / LEAD_TABLE), volt_study (list of
    heater_leads.voltage_case results: heater supply voltage section). -> path of the report
    (report_filename: report_<SCENARIO>_<MW>MW_p<price>_<run date>.docx)"""
    from . import optimize as O
    os.makedirs(out_dir, exist_ok=True)
    opt, rows, best = ctx['opt'], ctx.get('rows') or [], ctx.get('best') or []
    ctx = dict(ctx)
    # heater lead design of the optimum: the lead-detail cell's result, else optimized here (~4 min); skipped when the
    # batch turned the lead detail off (ctx lead_detail_auto False, e.g. sensitivity-runner cases)
    if best and ctx.get('lead_detail_auto', True):
        ctx['lead_detail'] = ensure_lead_detail(ctx, best[0])
    figs = ctx.get('figs')
    run = ctx.get('run') or {}
    de = ctx.get('de')
    name = os.path.basename(os.path.normpath(out_dir))
    now = _dt.datetime.now().strftime('%Y-%m-%d %H:%M')
    n_ok = sum(1 for r in rows if r.get('feasible'))
    n_fail = sum(1 for r in rows if 'error' in r)
    cpu_h = sum(float(r.get('wall_s', 0) or 0) for r in rows) / 3600

    doc = _Doc()
    doc.title(f"Tinless system optimizer: run {name}",
              f"Report generated {now}. Model YAML {ctx.get('yaml_path', '')}; notebook {ctx.get('notebook', '')}; "
              f"code {_git()}.")
    doc.para(case_text(opt, run.get('BATCH_CASE')), bold_prefix='Case: ')
    sec = iter(range(1, 20))
    if best:
        doc.h1('Key results')
        _key_results(doc, best[0], ctx)
    else:
        doc.para('No feasible design in this run.', color=WARN)
    matched = ctx.get('matched')
    if matched is None and opt.get('pinned') and os.path.exists(os.path.join(out_dir, 'matched.json')):
        with open(os.path.join(out_dir, 'matched.json')) as fh:
            matched = json.load(fh)
    if best and matched:
        doc.h1(f"{next(sec)}. Built from the {_src_label(matched)} optimum")
        _matched(doc, best[0], matched, opt)

    doc.h1(f"{next(sec)}. What was optimized")
    if opt.get('pinned'):
        doc.para("Matched case: the design, sizing, heater and layout are pinned to the source optimum (previous "
                 "section); the optimizer searched only " + (', '.join((opt['pinned'].get('free_vars') or [])) or 'nothing')
                 + ". The rest of this section describes the model as for an optimization run.", color=WARN)
    doc.para(f"A {opt['P_rated'] / 1e6:g} MW, {opt['duration_hr']:.0f} h thermal battery: a "
             f"{STORAGE_NAME.get(O.storage_name(opt), 'carbon block').split(',')[0]} heated by "
             f"resistive heaters and discharged through thermophotovoltaic powersticks behind rotating RGF "
             f"shades, in an insulated steel tank. "
             + (f"The optimizer picks the design with the lowest capex + O&M opex (installed cost + cell replacements "
                f"+ cleanings) whose net round-trip efficiency (conversion only) reaches {O.rte_floor(opt) * 100:.2f}%"
                + (f" and whose standing loss is at most {opt['objective']['standing_max']:.2f} %/day"
                   if (opt.get('objective') or {}).get('standing_max') else '') + "; "
                f"no electricity price "
                f"enters the design (the heater leads are picked along the lead table's capex vs loss range by the "
                f"design variable lead_w). The optimum is then trimmed at detailed settings to RTE within "
                f"+{float(opt['objective'].get('rte_tol') or 0.001) * 100:.2f} point of the target (RTE target section)."
                if O.objective_mode(opt) == 'min_capex' else
                "The optimizer picks the design with the highest net round-trip efficiency that meets every other "
                f"constraint, with a very weak capex weight (${1 / O.MAX_RTE_CAPEX_W / 1e6:,.0f}M = 1 point of RTE) so "
                "that a design a hair below the very top but far cheaper is reported instead of it. The cheapest "
                "designs within 0.2 point of the highest RTE found are re-run at detailed settings and the best by "
                "that objective is the optimum. An RTE target of this setup was out of reach, so this is the right "
                "end of its capex vs RTE curve. "
                "No electricity price enters the design (heater leads by lead_w, as in the RTE-target cases). The "
                "result is checked at detailed settings (Key results give the highest RTE found and its capex)."
                if O.objective_mode(opt) == 'max_rte' else
                "The optimizer picks the design with the lowest lifetime cost: capex (installed) + opex (cell "
                "replacements, cleanings and the electricity lost at the price), which pushes toward high round-trip "
                "efficiency."))
    doc.h2('Method and assumptions')
    if (opt.get('leads') or {}).get('table'):
        doc.bullets([a.replace('roof penetrations (sticks, heaters, shade axles)',
                               'roof penetrations (sticks, shade axles; the heater leads are modeled)')
                     for a in ASSUMPTIONS] + [
            "Heater current leads: every design's leads (graphite / tungsten / copper through the top insulation, "
            + ('copper water-cooled' if ((lead_table_settings(opt) or {}).get('cooled', True)) else
               'copper passive with a water-cooled terminal clamp')
            + ", graphite joint opened when the heater is off) are costed from a lead table of optimal "
            "leads built with the run's costs before the run; their Joule heat, the heat they draw from the storage "
            "and the heat they reject are in the energy ledger, the RTE and the objective (Heaters and "
            "current leads section)."])
    else:
        doc.bullets(ASSUMPTIONS)
    doc.h2('Run')
    doc.kv([
        ('Search', 'scipy differential evolution (Sobol initialization, deferred updating, integer shade thickness)'),
        ('Settings', ', '.join(f"{k} {v}" for k, v in run.items())),
        ('Designs evaluated', f"{len(rows):,} ({n_ok:,} feasible, {n_fail} failed); {cpu_h:,.1f} CPU-hours"),
        ('DE result', f"{getattr(de, 'nit', '-')} generations, {getattr(de, 'nfev', '-')} evaluations: "
                      f"{getattr(de, 'message', '-')}" if de is not None else 'not run in this session (log reloaded)'),
    ])

    if best:
        b = best[0]
        doc.h1(f"{next(sec)}. Optimized variables: ranges and optimum")
        _variables(doc, b, opt)
        doc.h1(f"{next(sec)}. Optimal design")
        _design(doc, b)
        doc.h1(f"{next(sec)}. Support columns")
        _columns(doc, b, ctx.get('cycle'), out_dir, opt)
        doc.h1(f"{next(sec)}. Heaters and current leads")
        _heaters(doc, b, ctx, out_dir)
        if ctx.get('volt_study'):
            _voltage_study(doc, ctx['volt_study'], opt)
        cy = ctx.get('cycle')
        if cy is not None:
            doc.h1(f"{next(sec)}. Full charge - hold - discharge cycle of the optimum")
            doc.para("Re-run of the optimal design at detailed settings (finer rings, more rays, full timestep), "
                     "sized the same way, clean cells. The optimizer's efficiency is the life average (clean and "
                     "worn cells), so it is a little lower.")
            if b.get('leads') and getattr(cy, 'lead', None) is None:
                doc.para("This full-cycle run was made without the heater-lead losses (run before the lead "
                         "accounting was added to thermal/cycle.py, or without the lead table): its efficiency is "
                         "higher than the optimizer's for that reason too. Re-run the full-cycle cell.", color=WARN)
            _cycle(doc, cy)
        if ctx.get('plan2d'):
            doc.h1(f"{next(sec)}. Plan-view temperature distribution (2-D)")
            _plan2d(doc, ctx['plan2d'], out_dir, opt)
        if ctx.get('plant2d'):
            doc.h1(f"{next(sec)}. Whole plant in 2-D: center vs edge sticks and heaters")
            _plant2d(doc, ctx['plant2d'], out_dir)
        doc.h1(f"{next(sec)}. Round-trip efficiency vs cell efficiency")
        _cell_efficiency(doc, b, cy, rows, cy.cfg if cy is not None else ctx['base_cfg'], out_dir,
                         fixed=(opt.get('cells') or {}).get('efficiency'), case=(opt.get('cells') or {}).get('case'))
        if ctx.get('verified'):
            doc.h1(f"{next(sec)}. Detailed-settings check of the top designs")
            _verified(doc, ctx['verified'])
        if ctx.get('trim'):
            doc.h1(f"{next(sec)}. RTE target: trim at detailed settings")
            _trim(doc, ctx['trim'])
        doc.h1(f"{next(sec)}. Best designs of the run")
        _top(doc, best)

    if figs is not None and len(figs):
        doc.h1(f"{next(sec)}. Figures")
        fdir = os.path.join(out_dir, 'figures')
        os.makedirs(fdir, exist_ok=True)
        for fname, it in figs.items.items():
            with open(os.path.join(fdir, f"{fname}.png"), 'wb') as fh:
                fh.write(it['png'])
            doc.figure(it['png'], it['caption'], fname)

    if best:
        doc.h1(f"{next(sec)}. Costs")
        _costs(doc, best[0], opt, ctx.get('opt_inputs'), ctx.get('verified'))
    doc.h1(f"{next(sec)}. Other inputs (not optimized)")
    doc.para("'default' = value from thermal/optimize.py OPT_DEFAULTS, not set in the notebook's OPT_INPUTS.",
             size=9, color=DIM)
    _input_tables(doc, opt, ctx.get('opt_inputs'), exclude=COST_GROUPS)
    if best:
        doc.h1(f"{next(sec)}. Model settings of the optimum (as run)")
        _model_settings(doc, *as_run_cfg(ctx['base_cfg'], best[0], opt))
    else:
        doc.h1(f"{next(sec)}. Model settings (YAML)")
        _model_settings(doc, ctx['base_cfg'])
    if best:
        doc.h1('Appendix: optimum, full text summary')
        doc.mono(O.summary(best[0]))

    path = os.path.join(out_dir, report_filename(opt, out_dir))
    try:
        doc.save(path)
    except PermissionError:                     # the report is open in Word: save beside it
        locked = os.path.basename(path)
        path = path[:-len('.docx')] + f"_{_dt.datetime.now():%H%M%S}.docx"
        doc.save(path)
        print(f"{locked} is open (locked by Word?); saved as {os.path.basename(path)} instead")
    with open(os.path.join(out_dir, 'report_inputs.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(generated=now, code=_git(), run=run, opt=opt, opt_inputs=ctx.get('opt_inputs'),
                       base_yaml=ctx['base_cfg'], best=best[0] if best else None), fh, indent=1, default=str)
    return path
