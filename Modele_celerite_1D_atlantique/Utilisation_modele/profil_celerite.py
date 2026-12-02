"""
Module de lecture : profil de célérité du son c(z) obtenu par krigeage
(noyau de Matérn nu = 5/2).

Utilisation (profil_krigeage.npz doit être dans le même dossier que ce module) :

    from profil_celerite import c
    c(500.0)                       # -> float, en m/s
    c(np.linspace(30, 2000, 100))  # -> array numpy de même forme que z

z est la profondeur en mètres (z > 0). Le modèle n'est fiable que dans la
plage des mesures : Z_MIN <= z <= Z_MAX.
Seul numpy est nécessaire : aucun paramètre n'est recalculé, aucune
décomposition de Cholesky n'est refaite.
"""

import os
import numpy as np

FICHIER = "profil_krigeage.npz"
TAILLE_BLOC = 2000  # nombre de profondeurs traitées à la fois (limite la mémoire)


# ==========================================
# 1. COVARIABLES (tendance mu(z) = X(z) @ beta)
# ==========================================
# /!\ DOIT ÊTRE IDENTIQUE à get_covariables du code d'interpolation
def get_covariables(z):
    """z de dimension (n, 1) -> X de dimension (n, p)."""
    ones = np.ones((z.shape[0], 1))
    X = np.hstack([ones, z/100, np.log(z/110), np.exp(-((z-400)/1000)**2)])
    return X


# ==========================================
# 2. LECTURE DU FICHIER EXPORTÉ
# ==========================================
_d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), FICHIER))

_beta = _d["beta"]           # coefficients de la tendance
_z_obs = _d["z_obs"]         # profondeurs d'entraînement
_alpha = _d["alpha"]         # sigma^2 * V_DD^{-1} (y - X_D beta), précalculé
_inv_l = float(_d["inv_l"])  # sqrt(5) / phi, précalculé

Z_MIN, Z_MAX = float(_z_obs.min()), float(_z_obs.max())


# ==========================================
# 3. KRIGEAGE
#    c(z) = X(z) @ beta + Sigma(z, z_obs) @ V_DD^{-1} (y - X_D beta)
#    Matérn 5/2 : Sigma = sigma^2 (1 + s + s^2/3) exp(-s),  s = sqrt(5)|h|/phi
#    (sigma^2 et sqrt(5)/phi sont déjà intégrés dans _alpha et _inv_l)
# ==========================================
def c(z):
    """Célérité du son c(z) en m/s (float ou array, même forme que z)."""
    z = np.asarray(z, dtype=float)
    forme = z.shape
    z = z.ravel()

    cel = get_covariables(z[:, np.newaxis]) @ _beta
    for i in range(0, z.size, TAILLE_BLOC):
        s = _inv_l * np.abs(z[i:i + TAILLE_BLOC, None] - _z_obs[None, :])
        cel[i:i + TAILLE_BLOC] += ((1.0 + s + s * s / 3.0) * np.exp(-s)) @ _alpha

    cel = cel.reshape(forme)
    return float(cel) if cel.ndim == 0 else cel
