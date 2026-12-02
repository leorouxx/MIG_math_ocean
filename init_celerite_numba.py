import os
import gsw
import numpy as np
from scipy.interpolate import CubicSpline

FICHIER = "profil_krigeage.npz"
TAILLE_BLOC = 2000  # nombre de profondeurs traitées à la fois (limite la mémoire)


# ---------------------------------------------------------------------------
# 1. Covariables X(z) de la partie déterministe mu(z) = X(z) @ beta
#    /!\ DOIT ÊTRE IDENTIQUE à build_design_matrix du code d'interpolation
#    (le code d'interpolation vérifie l'accord après l'export)
# ---------------------------------------------------------------------------
#@njit
def build_design_matrix(z: np.ndarray, z_mean: float) -> np.ndarray:
    """Construit la matrice des covariables X(z) de taille (n, p)."""
    return np.column_stack([ #covariables
        np.ones_like(z),
        np.log((z)/110),
        z/z_mean,
        np.exp(-(z-150)**2/3200),
    ])


# ---------------------------------------------------------------------------
# 2. Lecture du fichier exporté par le code d'interpolation
# ---------------------------------------------------------------------------
_d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), FICHIER))

_beta = _d["beta"]        # coefficients de la tendance
_z_train = _d["z_train"]  # profondeurs des données d'entraînement
_alpha = _d["alpha"]      # sigma2 * V_DD^{-1} (y - X_D beta), précalculé
_inv_l = float(_d["inv_l"])    # sqrt(5) / phi, précalculé
_z_mean = float(_d["z_mean"])

C = float(_d["C"])           # conductivité constante (mS/cm)
LAT = float(_d["lat"])       # latitude constante
LON = float(_d["lon"])       # longitude constante
COEF_P = float(_d["coef_p"]) # p(z) = COEF_P * z, en dbar

Z_MIN, Z_MAX = float(_z_train.min()), float(_z_train.max())

if not np.isclose(float(_d["nu"]), 2.5):
    raise ValueError("Ce module ne gère que le noyau de Matérn nu = 2.5")


# ---------------------------------------------------------------------------
# 3. Krigeage de la température
#    t(z) = X(z) @ beta + Sigma(z, z_train) @ V_DD^{-1} (y - X_D beta)
#    Matérn 5/2 : Sigma = sigma2 (1 + s + s²/3) exp(-s),  s = sqrt(5)|h|/phi
#    (sigma2 et sqrt(5)/phi sont déjà intégrés dans _alpha et _inv_l)
# ---------------------------------------------------------------------------
#@njit
def temperature(z):
    """Température krigée t(z) en °C (float ou array, même forme que z)."""
    z = np.asarray(z, dtype=float)
    forme = z.shape
    z = z.ravel()

    t = build_design_matrix(z, _z_mean) @ _beta
    for i in range(0, z.size, TAILLE_BLOC):
        s = _inv_l * np.abs(z[i:i + TAILLE_BLOC, None] - _z_train[None, :])
        t[i:i + TAILLE_BLOC] += ((1.0 + s + s * s / 3.0) * np.exp(-s)) @ _alpha

    t = t.reshape(forme)
    return float(t) if t.ndim == 0 else t


# ---------------------------------------------------------------------------
# 4. Célérité avec gsw : SP_from_C -> SA_from_SP -> sound_speed_t_exact
# ---------------------------------------------------------------------------
def c(z):
    """Célérité du son c(z) en m/s (float ou array, même forme que z)."""
    z = np.asarray(z, dtype=float)
    t = np.asarray(temperature(z))
    p = COEF_P * z                         # pression de mer (dbar)
    SP = gsw.SP_from_C(C, t, p)            # salinité pratique
    SA = gsw.SA_from_SP(SP, p, LON, LAT)   # salinité absolue (g/kg)
    cel = np.asarray(gsw.sound_speed_t_exact(SA, t, p))
    return float(cel) if cel.ndim == 0 else cel

def build_spline_adaptatif(f, z0, z1, z_init=None, tol=1e-6, n0=64,
                           min_h=1e-3, max_iter=40, max_knots=500_000):
    zk = np.linspace(z0, z1, n0)
    if z_init is not None:
        zi = np.asarray(z_init, float)
        zk = np.unique(np.concatenate([zk, zi[(zi >= z0) & (zi <= z1)]]))
    fk = f(zk)
    fr = np.array([0.25, 0.5, 0.75])
    for it in range(max_iter):
        cs = CubicSpline(zk, fk)
        a, b = zk[:-1], zk[1:]
        zq = a[:, None] + fr[None, :] * (b - a)[:, None]
        fq = f(zq.ravel()).reshape(zq.shape)
        err = np.abs(cs(zq) - fq).max(axis=1)
        bad = (err > tol) & ((b - a) > 2 * min_h)
        print(f"iter {it}: {zk.size} noeuds, err max {err.max():.2e}, {bad.sum()} à couper")
        if not bad.any() or zk.size + bad.sum() > max_knots:
            break
        zk = np.concatenate([zk, zq[bad, 1]])
        fk = np.concatenate([fk, fq[bad, 1]])
        o = np.argsort(zk)
        zk, fk = zk[o], fk[o]
    return zk, CubicSpline(zk, fk)


zk, cs = build_spline_adaptatif(c, Z_MIN, Z_MAX, z_init=_z_train, tol=1e-6)
np.savez("profil_spline.npz", zk=zk, coef=np.ascontiguousarray(cs.c))