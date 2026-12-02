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

import numpy as np
from numba import njit





_d = np.load("profil_spline.npz")
ZK, COEF = _d["zk"], np.ascontiguousarray(_d["coef"])


@njit(cache=True)
def _find(z, zk):
    """Indice i de l'intervalle [zk[i], zk[i+1]] contenant z, borné à [0, n-2]."""
    lo = 0
    hi = zk.size - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if zk[mid] <= z:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=True, fastmath=True)
def c_core(z, zk, coef):
    i = _find(z, zk)
    dx = z - zk[i]
    return ((coef[0, i] * dx + coef[1, i]) * dx + coef[2, i]) * dx + coef[3, i]


@njit(cache=True, fastmath=True)
def dcdz_core(z, zk, coef):
    i = _find(z, zk)
    dx = z - zk[i]
    return (3.0 * coef[0, i] * dx + 2.0 * coef[1, i]) * dx + coef[2, i]


@njit(parallel=True, cache=True, fastmath=True)
def c_array(z, zk, coef):
    """Version vectorisée : z doit être un tableau 1D (utiliser .ravel() si besoin)."""
    out = np.empty(z.size)
    for k in range(z.size):
        out[k] = c_core(z[k], zk, coef)
    return out


@njit
def c_nb(z):
    
    """Scalaire uniquement, pour tes fonctions @njit."""
    #return 1500
    return c_core(z, ZK, COEF)

