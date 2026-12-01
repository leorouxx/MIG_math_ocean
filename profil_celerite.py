"""
Module de lecture : profil de célérité du son c(z).

Utilisation (le fichier profil_krigeage.npz doit être dans le même dossier) :

    from profil_celerite import c
    c(500.0)                       # -> float, en m/s
    c(np.linspace(30, 2000, 100))  # -> array numpy de même forme que z

z est la profondeur en mètres (positive vers le bas, z > 0).
Le modèle n'est fiable que dans la plage de profondeurs des mesures (affichée
par Z_MIN, Z_MAX).

Principe : la température t(z) est obtenue par krigeage (paramètres lus dans
le fichier), puis c est reconstruite avec le module gsw (TEOS-10) :
    SP_from_C -> SA_from_SP -> sound_speed_t_exact
avec conductivité, latitude et longitude constantes et p(z) = coef_p * z.
"""

import os
import numpy as np
import gsw
from numba import njit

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


Z_TAB = np.linspace(Z_MIN, Z_MAX, 10000)
C_TAB = c(Z_TAB)

@njit
def c_interp(z):
    return np.interp(z, Z_TAB, C_TAB)