import numpy as np


def Sn_rho(temp):
    #return liquid Tin density, Stankus
    return 6982.2 - 0.75643 * (temp - 505) + 1.074e-4 * (temp - 505) ** 2 - 2.194e-8 * (temp - 505) ** 3

def Sn_tcx(temp):
    #return liquid Tin thermal conductivity [W/mK] fix this one?
    return 13.9 + 0.02868 * temp

def Sn_mu(temp):
    #return liquid Tin viscosity [Pas]
    return 3.908e-4 * np.exp(790.7 / temp)

def Sn_cp(temp):
    #return liquid Tin cp [J/kgK]
    #set constant cp for now, need to tract enthalpy instead of temp if using varying cp
    return 300
    #return 182.7 + 0.05177 * temp + 1.086e7 * temp ** (-2)

def Sn_Pr(temp):
    #return Prandtl number
    return Sn_cp(temp) * Sn_mu(temp) / Sn_tcx(temp)

def gr_cp(temp):
    #return graphite CP, from Entegris [J/kgK]
    return (0.44391 + 0.30795e-4 * temp - 0.61257e5 * temp ** (-2) + 0.10795e8 * temp ** (-3)) * 4184

def gr_rho(temp):
    #return graphite density [kg/m^3] fix
    return 1860

def tac_emis_temp(temp):
    #return Tac thermal emissivity
    return 0.0238 + 1.084e-4 * temp

def tac_emis_wavelength_temp(wavelength, temp):
    #return Tac thermal emissivity as a function of wavelength and temperature
    return -0.0351 + 8.15e-5 * temp + (0.3008 - 4.46e-5 * temp) / (1e6 * wavelength)

def tac_emis_binned_1eV(temp):
    #return Tac thermal emissivity as a function of temperature, binned to above and below 1.24 um
    return np.array([0.204 + 7.18e-5 * temp, 0.0685 + 7.58e-5 * temp])


def zrc_emis_temp(temp: float) -> float:
    """ZrC total hemispherical emissivity vs temperature [K].

    Fit to Table A.6 of Shabalin 'Ultra-High Temperature Materials II':
    εT ≈ 0.68 @ 1000 K, 0.59 @ 2000 K, 0.55 @ 2500 K, 0.50 @ 3000 K.
    """
    return float(np.clip(0.77 - 9e-5 * temp, 0.35, 1.0))


def zrc_emis_wavelength_temp(wavelength: float, temp: float) -> float:
    """ZrC spectral emissivity vs wavelength [µm] and temperature [K].

    ZrC is near-gray with a slight increase toward longer wavelengths (the integral
    emissivity exceeds the monochromatic value at 0.665 µm at all temperatures).
    Calibrated to Table A.6: ε(0.665 µm) ≈ 0.60 @ 1000 K, 0.48 @ 2000 K,
    0.42 @ 2500 K, 0.40 @ 3000 K. Shabalin 'Ultra-High Temperature Materials II'.
    """
    return float(np.clip(0.70 - 1e-4 * temp + 0.02 * (wavelength - 0.665), 0.0, 1.0))


def gr_emis(temp: float) -> float:
    """
    Calculate the emissivity of graphite as a function of temperature.
    Gray, linear in T (source not recorded): graphite_emissivity 'linear'. The models since
    2026-12-04 use the IG210 data below instead (graphite_emissivity(cfg)).

    Parameters:
    temp (float): Temperature (K).

    Returns:
    float: Emissivity of graphite.
    """
    return 0.679 + 6e-5 * temp
    #return 0.8


# ---- Isotropic graphite IG210 (Toyo Tanso), sandblasted and annealed: measured spectral emissivity ----------
# Anhalt, Urban, Manara, Arduini, Stark, "Spectral emissivity of isotropic graphite from 1290 K to 2300 K",
# Zenodo record 6033315 (EMPIR 17IND11 Hi-TRACE), CC BY 4.0; also Urban et al., High Temp.-High Press. 53, 255
# (2024), doi:10.32908/hthp.v53.1619. ZAE integrating-sphere / FTIR values averaged over 1473, 1673 and 2073 K
# (they agree within ~0.01, so the model is temperature-independent). Near-normal directional data used as
# hemispherical (the rough sandblasted surface is treated as near-diffuse).
GRAPHITE_IG210_LAM_UM = [
    1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0,
    5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5,
    14.0, 14.5, 15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 19.5, 20.0]
GRAPHITE_IG210_EPS = [
    0.948, 0.940, 0.931, 0.922, 0.916, 0.905, 0.895, 0.884, 0.876, 0.868, 0.861, 0.850, 0.840,
    0.834, 0.822, 0.813, 0.806, 0.790, 0.774, 0.759, 0.741, 0.725, 0.710, 0.695, 0.682, 0.671,
    0.661, 0.652, 0.641, 0.631, 0.622, 0.615, 0.607, 0.600, 0.593, 0.586, 0.579, 0.573, 0.566,
    0.561, 0.555, 0.551, 0.546, 0.541, 0.535, 0.531, 0.526]


def eps_graphite_IG210(lam_um, T_K=None):
    """Spectral hemispherical emissivity of bare isotropic graphite (IG210), T-independent.
    Linear interpolation in wavelength [um]; held flat outside 1-20 um (0.948 below, 0.526 above)."""
    return np.interp(lam_um, GRAPHITE_IG210_LAM_UM, GRAPHITE_IG210_EPS)


# Gray-body (total hemispherical) emissivity of IG210: the Planck-weighted mean of eps_graphite_IG210 at the
# surface's own temperature, integral of eps E_b over 0.1-200 um / sigma T^4 (0.845 / 0.881 / 0.902 / 0.913 /
# 0.917 at 1000 / 1500 / 2000 / 2400 / 2600 C), fitted as a quadratic in u = 1000 / T[K] over 800-3400 K
# (max error 0.0011); held flat outside that range.
_IG210_GRAY_FIT = (0.98006, -0.18704, 0.01972)
_IG210_GRAY_T = (800.0, 3400.0)


def gr_emis_IG210(temp):
    """Gray emissivity of IG210 graphite at T [K] (Planck mean of the measured spectrum, see above)."""
    u = 1000.0 / np.clip(np.asarray(temp, float), *_IG210_GRAY_T)
    a, b, c = _IG210_GRAY_FIT
    return a + b * u + c * u ** 2


# graphite_emissivity (YAML): which model each graphite surface uses
#   gray:    every gray graphite surface (stick-cavity block wall, liner outer face, heater cavity wall, heater
#            element when heater.emissivity is null, whole-plant 2-D models): IG210_gray | linear
#   emitter: the liner (shield) inner face the cells see (and the liner-bottom plate's inner face):
#            IG210_spectral (eps_graphite_IG210) | IG210_gray | linear
# Default (keys absent): IG210_spectral emitter, IG210_gray elsewhere (Nate 2026-12-04; 'linear' = before).
GRAPHITE_GRAY_MODELS = {'linear': gr_emis, 'IG210_gray': gr_emis_IG210}
GRAPHITE_EMITTER_MODELS = ('IG210_spectral', 'IG210_gray', 'linear')
GRAPHITE_EMISSIVITY_DEFAULT = {'emitter': 'IG210_spectral', 'gray': 'IG210_gray'}


def graphite_emissivity(cfg=None):
    """The graphite emissivity models of a config -> SimpleNamespace(gray=f(T) -> eps,
    emitter=f(wl_um, T) -> spectral eps broadcast over (T, wl), names=dict)."""
    from types import SimpleNamespace
    sel = dict(GRAPHITE_EMISSIVITY_DEFAULT, **{k: v for k, v in ((cfg or {}).get('graphite_emissivity') or {}).items()
                                               if v is not None})
    g, e = str(sel['gray']), str(sel['emitter'])
    if g not in GRAPHITE_GRAY_MODELS:
        raise ValueError(f"graphite_emissivity.gray must be one of {sorted(GRAPHITE_GRAY_MODELS)}, got {g!r}")
    if not _emitter_ok(e):
        raise ValueError(f"graphite_emissivity.emitter must be one of {list(GRAPHITE_EMITTER_MODELS)}, "
                         f"'gray_const:<eps>' or 'IG210_scaled:<edge_um>:<factor>', got {e!r}")
    return SimpleNamespace(gray=GRAPHITE_GRAY_MODELS[g], emitter=emitter_function(e), names=dict(gray=g, emitter=e))


def _emitter_parse(name):
    """('gray_const', eps) / ('IG210_scaled', edge_um, factor) for the parametric emitter options (sensitivity
    study, 2026-12-25), else None."""
    parts = str(name).split(':')
    try:
        if parts[0] == 'gray_const' and len(parts) == 2:
            return ('gray_const', float(parts[1]))
        if parts[0] == 'IG210_scaled' and len(parts) == 3:
            return ('IG210_scaled', float(parts[1]), float(parts[2]))
    except ValueError:
        return None
    return None


def _emitter_ok(name):
    return name in GRAPHITE_EMITTER_MODELS or _emitter_parse(name) is not None


def emitter_function(name):
    """Spectral emissivity f(wl_um, T) of a graphite emitter model, broadcast over T and wl. Besides
    GRAPHITE_EMITTER_MODELS: 'gray_const:<eps>' = a flat gray emitter at eps; 'IG210_scaled:<edge_um>:<factor>' =
    the IG-210 spectrum with every value at wavelengths beyond edge_um multiplied by factor (capped at 1)."""
    par = _emitter_parse(name)
    if par and par[0] == 'gray_const':
        eps = par[1]

        def f(wl_um, T):
            sh = np.broadcast(np.asarray(T, float), np.asarray(wl_um, float)).shape
            return np.broadcast_to(np.float64(eps), sh)
    elif par and par[0] == 'IG210_scaled':
        edge, fac = par[1], par[2]

        def f(wl_um, T):
            wl = np.asarray(wl_um, float)
            e = eps_graphite_IG210(wl)
            e = np.where(wl > edge, np.minimum(e * fac, 1.0), e)
            return np.broadcast_to(e, np.broadcast(np.asarray(T, float), e).shape)
    elif name == 'IG210_spectral':
        def f(wl_um, T):
            e = eps_graphite_IG210(np.asarray(wl_um, float))
            return np.broadcast_to(e, np.broadcast(np.asarray(T, float), e).shape)
    else:
        gray = GRAPHITE_GRAY_MODELS[name]

        def f(wl_um, T):
            e = np.asarray(gray(T), float)
            return np.broadcast_to(e, np.broadcast(e, np.asarray(wl_um, float)).shape)
    f.model = name
    return f

def wc_emis_gray(temp: float) -> float:
    """
    Calculate the emissivity of tungsten as a function of temperature.

    Parameters:
    temp (float): Temperature (K).

    Returns:
    float: Emissivity of tungsten.
    """
    return 0.4


def w_emis_total(temp: float) -> float:
    """
    Planck-weighted total hemispherical emissivity of tungsten.

    Degree-5 polynomial fit in t = T/1000 to the Planck-weighted integral
    of the spectral emissivity table in w_emis_spectral:

        ε_total(T) = ∫ ε(λ,T) · B(λ,T) dλ  /  ∫ B(λ,T) dλ

    Fit range 200–3100 K; max error ±0.004, rms 0.001.
    Both numerator and denominator integrated over the w_emis_spectral table range (0.01–999 um).
    Clamped at the table boundaries outside that range.
    """
    t = float(np.clip(temp, 200.0, 3100.0)) / 1000.0
    return float(np.polyval([
         5.7075219580e-03,
        -3.5937520870e-02,
         4.0250389734e-02,
         1.1090626888e-01,
        -9.8495584433e-02,
         6.8779609057e-02,
    ], t))

def w_emis_spectral_vec(temperature: float, wavelengths_um: np.ndarray) -> np.ndarray:
    """
    Vectorized W spectral emissivity for a scalar temperature and array of wavelengths.

    wavelengths_um : wavelengths in microns (numpy array)
    Returns        : emissivity array, same shape as wavelengths_um
    Out-of-range wavelengths are clamped to the table boundary values.
    """
    _T  = np.array([0., 700., 1600., 2600., 3100.])
    _WL = np.array([0., 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.65, 0.7,
                    0.75, 0.8, 0.85, 0.9, 0.95, 1., 1.5, 2., 2.5, 3.,
                    3.5, 4., 4.5, 5., 1000.])
    _EV = np.array([
        [0.539, 0.539, 0.539, 0.541, 0.542, 0.54,  0.533, 0.508, 0.497, 0.486,
         0.474, 0.463, 0.452, 0.441, 0.43,  0.419, 0.262, 0.141, 0.101, 0.082,
         0.069, 0.062, 0.056, 0.05,  0.05],   # T=0
        [0.539, 0.539, 0.539, 0.541, 0.542, 0.54,  0.533, 0.508, 0.497, 0.486,
         0.474, 0.463, 0.452, 0.441, 0.43,  0.419, 0.262, 0.141, 0.101, 0.082,
         0.069, 0.062, 0.056, 0.05,  0.05],   # T=700
        [0.557, 0.557, 0.573, 0.578, 0.564, 0.546, 0.532, 0.507, 0.495, 0.485,
         0.474, 0.462, 0.451, 0.44,  0.429, 0.417, 0.299, 0.219, 0.171, 0.137,
         0.114, 0.096, 0.08,  0.071, 0.071],  # T=1600
        [0.383, 0.383, 0.453, 0.465, 0.467, 0.466, 0.461, 0.448, 0.44,  0.433,
         0.425, 0.417, 0.409, 0.4,   0.39,  0.383, 0.314, 0.265, 0.23,  0.211,
         0.197, 0.187, 0.183, 0.183, 0.183], # T=2600
        [0.41,  0.41,  0.456, 0.461, 0.46,  0.456, 0.451, 0.436, 0.428, 0.42,
         0.413, 0.405, 0.398, 0.39,  0.384, 0.378, 0.32,  0.291, 0.276, 0.26,
         0.25,  0.24,  0.24,  0.24,  0.24],  # T=3100
    ])
    T_c   = float(np.clip(temperature, _T[0], _T[-1]))
    ti    = int(np.clip(np.searchsorted(_T, T_c, side='right') - 1, 0, len(_T) - 2))
    t_frac = (T_c - _T[ti]) / (_T[ti + 1] - _T[ti])
    row_lo = np.interp(wavelengths_um, _WL, _EV[ti])
    row_hi = np.interp(wavelengths_um, _WL, _EV[ti + 1])
    return row_lo + t_frac * (row_hi - row_lo)


def w_emis_spectral(temperature: float, wavelength: float) -> float:
    """
    Calculate the emissivity of tungsten as a function of temperature and wavelength.

    Parameters:
    temperature (float): Temperature (K).
    wavelength(float): wavelength (micron)

    Returns:
    float: Emissivity of tungsten.
    """
    et = [
        [0, 0.0, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 1000],
        [0, 0.539, 0.539, 0.539, 0.541, 0.542, 0.54, 0.533, 0.508, 0.497, 0.486, 0.474, 0.463, 0.452, 0.441,
         0.43, 0.419, 0.262, 0.141, 0.101, 0.082, 0.069, 0.062, 0.056, 0.05, 0.05],
        [700, 0.539, 0.539, 0.539, 0.541, 0.542, 0.54, 0.533, 0.508, 0.497, 0.486, 0.474, 0.463, 0.452, 0.441,
         0.43, 0.419, 0.262, 0.141, 0.101, 0.082, 0.069, 0.062, 0.056, 0.05, 0.05],
        [1600, 0.557, 0.557, 0.573, 0.578, 0.564, 0.546, 0.532, 0.507, 0.495, 0.485, 0.474, 0.462, 0.451, 0.44,
         0.429, 0.417, 0.299, 0.219, 0.171, 0.137, 0.114, 0.096, 0.08, 0.071, 0.071],
        [2600, 0.383, 0.383, 0.453, 0.465, 0.467, 0.466, 0.461, 0.448, 0.44, 0.433, 0.425, 0.417, 0.409, 0.4, 0.39,
         0.383, 0.314, 0.265, 0.23, 0.211, 0.197, 0.187, 0.183, 0.183, 0.183],
        [3100, 0.41, 0.41, 0.456, 0.461, 0.46, 0.456, 0.451, 0.436, 0.428, 0.42, 0.413, 0.405, 0.398, 0.39, 0.384,
         0.378, 0.32, 0.291, 0.276, 0.26, 0.25, 0.24, 0.24, 0.24, 0.24]
    ]
    temperatures = np.array([row[0] for row in et[1:]])
    wavelengths = np.array(et[0][1:])
    ev = np.array([row[1:] for row in et[1:]])
    if not (min(temperatures) <= temperature <= max(temperatures)):
        print("temp:", temperature)
        raise ValueError("Temperature out of range.")
    if not (min(wavelengths) <= wavelength <= max(wavelengths)):
        raise ValueError("Wavelength out of range.")

    temp_idx = np.searchsorted(temperatures, temperature) - 1
    wl_idx = np.searchsorted(wavelengths, wavelength) - 1

    T1, T2 = temperatures[temp_idx], temperatures[temp_idx + 1]
    WL1, WL2 = wavelengths[wl_idx], wavelengths[wl_idx + 1]
    Q11 = ev[temp_idx, wl_idx]
    Q12 = ev[temp_idx, wl_idx + 1]
    Q21 = ev[temp_idx + 1, wl_idx]
    Q22 = ev[temp_idx + 1, wl_idx + 1]

    interpolated_emissivity = (
        Q11 * (T2 - temperature) * (WL2 - wavelength) +
        Q21 * (temperature - T1) * (WL2 - wavelength) +
        Q12 * (T2 - temperature) * (wavelength - WL1) +
        Q22 * (temperature - T1) * (wavelength - WL1)
    ) / ((T2 - T1) * (WL2 - WL1))

    return interpolated_emissivity

def gr_tcx(temp: float) -> float:
    """
    Calculate the thermal conductivity of graphite as a function of temperature.

    Parameters:
    temp (float): Temperature (K).

    Returns:
    float: Thermal conductivity of graphite (W/mK).
    """
    tcx_arr = np.array([[20,	115],
    [200,	100],
    [400,	85],
    [600,	73],
    [800,	62],
    [1000,	54],
    [1200,	49],
    [1400,	45],
    [1600,	42],
    [1800,	40],
    [2000,	39],
    [2200,	37],
    [2400,	34]]
                     )
    return np.interp(temp, tcx_arr[:,0], tcx_arr[:,1])


# Liner materials with constant properties: gray emissivity on both faces and a constant
# through-thickness conductivity [W/mK]. Others: graphite outer face + gr_tcx (tac / zrc /
# graphite inner faces as in the liner models).
#   grafoil: flexible graphite foil walls (typ. 0.5 mm), CFC floor
LINER_GRAY = {
    'grafoil': dict(eps=0.5, k=4.0),
}


def liner_eps_out(material, temp, gray=None):
    """Emissivity of the liner outer (block-facing) face. gray: the graphite gray model (default gr_emis)."""
    p = LINER_GRAY.get(str(material).lower())
    return np.full(np.shape(temp), p['eps'], float) if p else (gray or gr_emis)(temp)


def liner_eps_in(material, wl_um, temp, emitter=None):
    """Spectral emissivity of the liner inner (stick-facing) face at wavelengths wl_um [um] and T [K], broadcast
    over (T, wl); floored at 1e-9. TaC / ZrC: their spectral fits; LINER_GRAY materials: constant; graphite:
    emitter(wl_um, T) (properties.graphite_emissivity(cfg).emitter; default the linear gray gr_emis)."""
    T, wl = np.asarray(temp, float), np.asarray(wl_um, float)
    m = str(material).lower()
    if m == 'tac':
        e = np.clip(-0.0351 + 8.15e-5 * T + (0.3008 - 4.46e-5 * T) / wl, 0.0, 1.0)
    elif m == 'zrc':
        e = np.clip(0.70 - 1e-4 * T + 0.02 * (wl - 0.665), 0.0, 1.0)
    elif m in LINER_GRAY:
        e = np.full(np.broadcast(T, wl).shape, LINER_GRAY[m]['eps'])
    elif emitter is not None:
        e = emitter(wl, T)
    else:
        e = np.broadcast_to(gr_emis(T), np.broadcast(T, wl).shape)
    return np.maximum(e, 1e-9)


def liner_k(material, temp):
    """Through-thickness conductivity of the liner wall [W/mK]."""
    p = LINER_GRAY.get(str(material).lower())
    return np.full(np.shape(temp), p['k'], float) if p else gr_tcx(temp)


def w_tcx(temp: float) -> float:
    """
    Calculate the thermal conductivity of tungsten as a function of temperature.

    Parameters:
    temp (float): Temperature (K).

    Returns:
    float: Thermal conductivity of tungsten (W/mK).
    """
    if temp < 300:
        return 173
    elif temp < 1000:
        return 173 - 0.03 * (temp - 300)
    else:
        return 152 - 0.01 * (temp - 1000)

# Material property overrides (sensitivity runner, 2026-12-25): optimizer input opt['properties'], applied in
# every process by optimize.case_cfg -> apply_overrides. Keys: storage_rho [kg/m3], storage_cp [J/kgK],
# storage_k [W/mK] (the carbon block's constants) and thermax_k_mult (multiplier on thermax_tcx). Empty = the
# code's own values.
PROPERTY_OVERRIDE_KEYS = ('storage_rho', 'storage_cp', 'storage_k', 'thermax_k_mult')
_OVR = {}


def apply_overrides(d=None):
    """Set the material property overrides of this process to d (a dict of PROPERTY_OVERRIDE_KEYS); None or {}
    resets them to the code defaults."""
    bad = set(d or {}) - set(PROPERTY_OVERRIDE_KEYS)
    if bad:
        raise ValueError(f"properties overrides: unknown keys {sorted(bad)} (allowed: {list(PROPERTY_OVERRIDE_KEYS)})")
    _OVR.clear()
    _OVR.update({k: float(v) for k, v in (d or {}).items() if v is not None})


def overrides():
    """The material property overrides in force (a copy)."""
    return dict(_OVR)


def thermax_k_mult():
    """Multiplier on the Thermax conductivity (1 unless overridden)."""
    return _OVR.get('thermax_k_mult', 1.0)


def storage_rho(temp):
    #storage graphite density
    #return 1743
    return _OVR.get('storage_rho', 1450)

def storage_cp(temp):
    #storage graphite specific heat
    #replaced with fixed cp until better enthalpy handling implemented
    cp_arr = np.array([1.27, 1.92, 1.99, 2.13])
    temp_C = np.array([300, 750, 1200, 1995])
    temp_C = np.append(temp_C, 2400)
    cp_arr = np.append(cp_arr, 2.13)
    temp_C_interp = np.minimum(temp - 273.15, 2400)   # array-safe clamp
    return _OVR.get('storage_cp', 2000)
    #return np.interp(temp_C_interp, temp_C, cp_arr) * 1000

# Heater graphite electrical resistivity vs temperature, Mersen 2020 data (Nate, 2026-11-24):
# temperature [C], resistivity [milli-ohm cm] (1 milli-ohm cm = 1e-5 ohm m).
_HEATER_RHO_T_C = np.array([
    18, 33, 47, 75, 93, 118, 140, 162, 180, 206, 237, 268, 304, 341, 383, 428, 465, 503, 538, 578,
    620, 660, 693, 728, 759, 788, 812, 846, 879, 910, 949, 994, 1031, 1078, 1113, 1153, 1213, 1272, 1332,
    1387, 1445, 1493, 1531, 1577, 1608, 1646, 1697, 1743, 1792, 1834, 1896, 1938, 1964, 2002], dtype=float)
_HEATER_RHO_MOHM_CM = np.array([
    1.6486, 1.6167, 1.5848, 1.5289, 1.4890, 1.4372, 1.3933, 1.3614, 1.3294, 1.2975, 1.2615, 1.2335, 1.2095,
    1.1855, 1.1614, 1.1453, 1.1293, 1.1172, 1.0972, 1.0811, 1.0809, 1.0688, 1.0568, 1.0487, 1.0486, 1.0485,
    1.0364, 1.0403, 1.0362, 1.0361, 1.0240, 1.0318, 1.0317, 1.0275, 1.0393, 1.0312, 1.0310, 1.0427, 1.0465,
    1.0543, 1.0620, 1.0658, 1.0657, 1.0695, 1.0694, 1.0892, 1.0850, 1.0928, 1.1006, 1.1084, 1.1201, 1.1160,
    1.1199, 1.1357])
# above the data (heater max 2600 C): from the last point at the slope of a straight-line fit to
# the points from 1500 C up (continuous at 2002 C)
_HEATER_RHO_SLOPE = np.polyfit(_HEATER_RHO_T_C[_HEATER_RHO_T_C >= 1500],
                               _HEATER_RHO_MOHM_CM[_HEATER_RHO_T_C >= 1500], 1)[0]     # milli-ohm cm per K


def heater_graphite_resistivity(temp):
    """Electrical resistivity [ohm m] of the heater-element graphite at temp [K].
    Mersen 2020 data, 18-2002 C (linear interpolation; constant below 18 C). Above 2002 C:
    extrapolated from the last point at the slope of the data from 1500 C up (1.40e-4 milli-ohm
    cm per K; ~1.22 milli-ohm cm at 2600 C, the heater max): an extrapolation, not data. Minimum ~1.02 milli-ohm cm near
    950 C. Array-safe."""
    T_C = np.asarray(temp, dtype=float) - 273.15
    rho = np.where(T_C <= _HEATER_RHO_T_C[-1],
                   np.interp(T_C, _HEATER_RHO_T_C, _HEATER_RHO_MOHM_CM),
                   _HEATER_RHO_MOHM_CM[-1] + _HEATER_RHO_SLOPE * (T_C - _HEATER_RHO_T_C[-1]))
    return (rho * 1e-5)[()]


def storage_tcx(temp):
    #storage graphite conductivity
    temp_C = np.array([300, 750, 1200, 1995])
    conductivity = np.array([31.5, 28.7, 24.8, 23.1])
    temp_C = np.append(temp_C, 2400)
    conductivity = np.append(conductivity, conductivity[-1] + (conductivity[-1] - conductivity[-2]) / (temp_C[-2] - temp_C[-3]) * (temp_C[-1] - temp_C[-2]))
    temp_C_interp = np.minimum(temp - 273.15, 2400)   # array-safe clamp
    return _OVR.get('storage_k', 20)
    #return np.interp(temp_C_interp, temp_C, conductivity)

def _vprop_any(fn, T):
    """fn(T) as an array shaped like T (property functions here may return a constant)."""
    T = np.asarray(T, float)
    return np.asarray(fn(T), float) * np.ones_like(T)


# Storage media (cfg storage.material; optimizer opt['storage']['material']). 'carbon_block' = the baseline solid
# carbon block (storage_rho / storage_cp / storage_tcx above). Petcoke particulate beds (thermal/bed.py, Nate 2026-12-08):
# particles with the baseline block's density, cp and conductivity; bulk density = solid fraction x particle
# density; effective conductivity from particle size and temperature (bed.bed_k); each stick and heater cavity
# lined with an iso-graphite plate box sized per design (bed.wall_design). 'iso_graphite' (Nate 2026-12-09): a solid
# block of isostatic graphite, with the iso graphite properties used elsewhere in the model (gr_rho 1860 kg/m3, gr_cp
# Entegris temperature-dependent, gr_tcx 115 -> 34 W/mK) at the iso graphite price (optimizer costs.iso_graphite_per_kg).
# The baseline was called 'graphite' before 2026-12-11 (Nate: 'carbon block'); that name and 'carbon block' are
# still accepted (storage_key), so older inputs and run folders keep working.
STORAGE_MATERIALS = ('carbon_block', 'petcoke_25mm', 'petcoke_mix', 'iso_graphite')
BASE_STORAGE = 'carbon_block'
STORAGE_ALIASES = {'graphite': 'carbon_block', 'carbon block': 'carbon_block', 'carbonblock': 'carbon_block'}


def storage_key(name):
    """The STORAGE_MATERIALS name for a storage medium name (None -> the baseline carbon block; old 'graphite'
    accepted)."""
    n = str(name or BASE_STORAGE).strip().lower()
    return STORAGE_ALIASES.get(n, n)



class StorageMaterial:
    """A storage medium: rho(T) [kg/m3, bulk], cp(T) [J/kgK], k(T) [W/mK, effective]; bulk True for a
    particulate bed (needs cavity-wall plates); fill = solid fraction (1 for the solid block)."""

    def __init__(self, name, rho, cp, k, bulk=False, fill=1.0, label=None):
        self.name, self.rho, self.cp, self.k = name, rho, cp, k
        self.bulk, self.fill = bool(bulk), float(fill)
        self.label = label or name

    def __repr__(self):
        return f"StorageMaterial({self.name!r})"


_STORAGE_CACHE = {}


def storage_material(spec=None):
    """The StorageMaterial for spec: None (the carbon block), a material name (STORAGE_MATERIALS), a model cfg
    dict (its storage.material) or a StorageMaterial."""
    if isinstance(spec, StorageMaterial):
        return spec
    if isinstance(spec, dict):
        spec = (spec.get('storage') or {}).get('material')
    name = storage_key(spec)
    if name not in STORAGE_MATERIALS:
        raise ValueError(f"storage.material must be one of {STORAGE_MATERIALS}, not {spec!r}")
    if name not in _STORAGE_CACHE:
        if name == BASE_STORAGE:
            mat = StorageMaterial(BASE_STORAGE, storage_rho, storage_cp, storage_tcx, label='carbon block')
        elif name == 'iso_graphite':
            mat = StorageMaterial('iso_graphite', lambda T: _vprop_any(gr_rho, T)[()], gr_cp, gr_tcx,
                                  label='iso graphite block')
        else:
            from . import bed
            m = bed.MATERIALS[name]
            fill = m['fill']
            mat = StorageMaterial(name, lambda T, f=fill: f * _vprop_any(storage_rho, T)[()], storage_cp,
                                  bed.bed_k_fn(name), bulk=True, fill=fill, label=m['label'])
        _STORAGE_CACHE[name] = mat
    return _STORAGE_CACHE[name]


# Thermax (640 kg/m3), measured: k = K0 * exp(B * T[C])  [W/m-K]
THERMAX_K0 = 0.04916
THERMAX_B = 0.0011


def thermax_tcx(temp):
    """Thermax thermal conductivity [W/m-K], temp in K."""
    return thermax_k_mult() * THERMAX_K0 * np.exp(THERMAX_B * (np.asarray(temp, float) - 273.15))


def thermax_tcx_integral(T_lo, T_hi):
    """Exact Kirchhoff integral of thermax_tcx from T_lo to T_hi [W/m], temps in K."""
    return thermax_k_mult() * THERMAX_K0 / THERMAX_B * (np.exp(THERMAX_B * (np.asarray(T_hi, float) - 273.15))
                                     - np.exp(THERMAX_B * (np.asarray(T_lo, float) - 273.15)))


def ins_tcx(temp):
    #Carbon insulation thermal conductivity in Argon
    temps = np.array([0, 400, 800, 1000, 2000, 2500])
    tcx = np.array([0.09, 0.09, 0.176, 0.35, 0.94, 0.94 + (0.94 - 0.35) * 500 / 1000])
    temp_C = temp - 273.15
    return np.interp(temp_C, temps, tcx)

# Parabolic fit coefficients: η = a·T² + b·T + c  (T in K, η dimensionless)
# Columns: (a, b, c) for bandgap wavelengths 1.24, 1.38, 1.55 μm
_PANEL_EFF_COEFFS = {
    1.55: (-2.4659e-7,  8.7159e-4, -0.33288),
    1.38: (-2.7235e-7,  1.0632e-3, -0.57389),
    1.24: (-2.9534e-7,  1.2511e-3, -0.83965),
}

def panel_efficiency(bandgap: float, T_emitter: float, flux: float = None) -> float:
    """
    Return TPV panel efficiency as a parabolic function of emitter temperature,
    with an optional flux-dependent degradation factor accounting for cell
    heating at high irradiance:

        η = η_0(T) · 0.998^(2 · flux · η_0)

    Parameters
    ----------
    bandgap   : PV cell bandgap wavelength [μm] — must be 1.24, 1.38, or 1.55
    T_emitter : emitter temperature [K]
    flux      : incident cell flux [W/cm²] — degradation applied when provided

    Returns
    -------
    float : panel efficiency η (dimensionless)

    Raises
    ------
    ValueError if bandgap is not one of the three supported values.
    """
    coeffs = _PANEL_EFF_COEFFS.get(bandgap)
    if coeffs is None:
        raise ValueError(
            f"Invalid bandgap {bandgap} μm — must be one of "
            f"{sorted(_PANEL_EFF_COEFFS)}."
        )
    a, b, c = coeffs
    eta_0 = a * T_emitter**2 + b * T_emitter + c
    if flux is not None:
        return eta_0 * (0.998 ** (2 * flux * (1-eta_0)))
    return eta_0


def cell_efficiency(bandgap, T_emitter, flux=None, fixed=None):
    """TPV cell efficiency used by the model: the quadratic fit panel_efficiency(bandgap, T_emitter,
    flux), or with `fixed` (a number, e.g. 0.55: YAML powerstick.cell_efficiency, set per design by
    the optimizer's cells.efficiency / the NOAK cost scenario) that flat value, with no emitter-
    temperature or flux dependence. Wear (1 - D_cell) is applied by the callers in both cases."""
    if fixed is not None:
        return np.full_like(np.asarray(T_emitter, dtype=float), float(fixed))[()]
    return panel_efficiency(bandgap, T_emitter, flux=flux)
