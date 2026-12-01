"""
Code d'interpolation (à exécuter une seule fois).

Krige la température t(z) et exporte dans profil_krigeage.npz tout ce dont le
module de lecture profil_celerite.py a besoin pour calculer c(z).
Les trois fichiers (ce code, Preparation_data.py, profil_celerite.py) doivent
être dans le même dossier, et le code doit être lancé depuis ce dossier.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


# ===========================================================================
# 0. PARAMÈTRES À RENSEIGNER (hypothèses pour gsw)
# ===========================================================================
COEF_P = 1.016 # coefficient directeur de la pression : p(z) = COEF_P * z en dbar/m
               # À REMPLACER par ta régression. gsw veut des dbar :
               # si ta pression est en bar, multiplie ton coefficient par 10.

C_MOY = None   # conductivité constante en mS/cm  (None -> moyenne des données)
LAT = 40.     # latitude constante               (None -> moyenne des données)
LON = 12.     # longitude constante              (None -> moyenne des données)


# ===========================================================================
# 1. RÉCUPÉRATION DES DONNÉES
# ===========================================================================
dir = '/home/mig26/MIG_OCEAN_2026_ifremer_ulyx_data/mig_ocean_plongees_ulyx/Sensors_final'

dem03 = pd.read_csv(dir+'/sensors_ctd_data_DEMO-ULYX_2024_PL03.csv')
dem13 = pd.read_csv(dir+'/sensors_ctd_data_DEMO-ULYX_2024_PL13.csv')
dem14 = pd.read_csv(dir+'/sensors_ctd_data_DEMO-ULYX_2024_PL14.csv')
dem15 = pd.read_csv(dir+'/sensors_ctd_data_DEMO-ULYX_2024_PL15.csv')
dem16 = pd.read_csv(dir+'/sensors_ctd_data_DEMO-ULYX_2024_PL16.csv')

# ===========================================================================
# 2. PRÉPARATION DES DONNÉES (sortie de prepa_data : dep, tem)
# ===========================================================================
def prepa_data(df):

    # ==================================================
    # PARAMÈTRES MODIFIABLES
    # ==================================================

    z_min = 30            # Profondeur minimale (m) : on ignore les 30 premiers mètres

    df = df[df["depth"] > z_min].copy()

    dep = df["depth"].tolist()
    tem = df["temperature"].tolist()

    return dep, tem

dep_dem03, tem_dem03 = prepa_data(dem03)
dep_dem13, tem_dem13 = prepa_data(dem13)
dep_dem14, tem_dem14 = prepa_data(dem14)
dep_dem15, tem_dem15 = prepa_data(dem15)
dep_dem16, tem_dem16 = prepa_data(dem16)

deptrain = dep_dem03 + dep_dem16
temtrain = tem_dem03 + tem_dem16

#deptest = dep_dem03 + dep_dem16
#temtest = tem_dem03 + tem_dem16 

deptest  = dep_dem15
temtest  = tem_dem15

#deptest  = dep_dem13 + dep_dem14 + dep_dem15
#temtest  = tem_dem13 + tem_dem14 + tem_dem15

##########################################################################################
A=[(10,80,150),(80,110,100),(110,2500,500),(2500,3000,50),(3000,3500,50)]
def echantilloner_donnees(x, y, A):
    """Échantillonne x et y par intervalles spécifiés dans A.

    Paramètres :
    - x : liste ou tableau des abscisses
    - y : liste ou tableau des ordonnées
    - A : liste de tuples de la forme (a, b, n)

    Retourne :
    - x_echantillonne, y_echantillonne : listes filtrées et rééchantillonnées
    """
    x = np.asarray(x)
    y = np.asarray(y)

    x_res = []
    y_res = []

    for a, b, n in A:
        # 1. Trouver les indices des points compris dans l'intervalle [a, b]
        mask = (x >= a) & (x <= b)
        indices = np.where(mask)[0]

        if len(indices) == 0 or n <= 0:
            continue

        # 2. Si on a moins de points que demandé, on prend tout, sinon on sous-échantillonne
        if len(indices) <= n:
            selected_indices = indices
        else:
        # Sélectionne n indices régulièrement espacés dans l'intervalle
            selected_indices = indices[
                np.linspace(0, len(indices) - 1, n, dtype=int)
            ]

        # 3. Ajouter les points sélectionnés aux résultats finaux
        x_res.extend(x[selected_indices])
        y_res.extend(y[selected_indices])

    return list(x_res), list(y_res)
##########################################################################################

deptrain, temtrain = echantilloner_donnees(deptrain, temtrain, A)

print(f"{len(deptrain)} points d'entraînement, {len(deptest)} points de test")
#plt.scatter(deptrain, temtrain, s=0.8)
#plt.show()

# ===========================================================================
# 3. CONSTANTES POUR GSW (moyennes sur les plongées d'entraînement si None)
# ===========================================================================
ctd_train  = [dem03, dem16]
usbl_train = [dem03, dem16]

if C_MOY is None:
    # moyenne sous 30 m, la zone utilisée pour le krigeage
    C_MOY = np.mean([df["conductivity"][df["depth"] > 30].mean() for df in ctd_train])
    if C_MOY < 10.0:      # valeur en S/m -> conversion en mS/cm (unité de gsw)
        C_MOY = 10.0 * C_MOY
if LAT is None:
    LAT = np.mean([df["latitude"].mean() for df in usbl_train])
if LON is None:
    LON = np.mean([df["longitude"].mean() for df in usbl_train])

print(f"C = {C_MOY:.4f} mS/cm, lat = {LAT:.5f}, lon = {LON:.5f}, coef_p = {COEF_P} dbar/m")


# ---------------------------------------------------------------------------
# 4. Chargement et tri des données
# ---------------------------------------------------------------------------
data = {
    "profondeur": deptrain,   # en mètres (z)
    "temperature": temtrain,  # en °C (y)
}
df3 = pd.DataFrame(data).sort_values("profondeur").reset_index(drop=True) #tri par profondeur

z_train = df3["profondeur"].to_numpy(dtype=float)
y_train = df3["temperature"].to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# 5. Choix des covariables X(z) pour la partie déterministe mu(z) = X(z) @ beta
#    /!\ Toute modification doit être recopiée dans profil_celerite.py
# ---------------------------------------------------------------------------
z_mean = z_train.mean()
z_std = z_train.std() if z_train.std() > 0 else 1.0


def build_design_matrix(z: np.ndarray) -> np.ndarray:
    """Construit la matrice des covariables X(z) de taille (n, p)."""
    #zn = (z - z_mean) / z_std #normalisation
    return np.column_stack([ #covariables
        np.ones_like(z),
        np.log((z)/110),
        z/z_mean,
        np.exp(-(z-150)**2/3200),
    ])


X_D = build_design_matrix(z_train)
n, p = X_D.shape


# ---------------------------------------------------------------------------
# 6. Noyau de Matérn C_Z(z, z') paramétré par theta = (sigma^2, phi)
#    C(h) = (sigma^2 / (2^(nu-1) * Gamma(nu))) * (||h|| / phi)^nu * K_nu(||h|| / phi)
#    phi : longueur caractéristique d'évolution
#    sigma : écart type pour une mesure en un point
# ---------------------------------------------------------------------------

def matern_cov_matrix(z1: np.ndarray, z2: np.ndarray, sigma2: float, phi: float, nu: float = 2.5) -> np.ndarray:
    """Calcule la matrice de covariance Sigma de taille (len(z1), len(z2))."""
    r = np.abs(z1[:, None] - z2[None, :])
    if np.isclose(nu, 2.5):
        scaled = np.sqrt(5.0) * r / phi
        return sigma2 * (1.0 + scaled + (scaled ** 2) / 3.0) * np.exp(-scaled)


# ---------------------------------------------------------------------------
# 7. Inférence par Maximum de Vraisemblance (profilée) ou REML
#    Optimisation sur log(sigma^2), log(phi), log(tau^2) (slides 57-63)
# ---------------------------------------------------------------------------
def fit_geostat_model(
    X: np.ndarray, #covariables
    z: np.ndarray, #ztrain (profondeur)
    y: np.ndarray, #ytrain (température)
    nu: float = 2.5, #pour le noyau de Matérn
    method: str = "ML",  # "ML" (log-vraisemblance profilée) ou "REML"
    n_restarts: int = 10, #nombre d'essai optimisation
    seed: int = 42, #seed méthode stochastique
):

    rng = np.random.default_rng(seed)

    #fonction log paramètre de sigma², phi et tau²

    def neg_objective(log_params: np.ndarray) -> float:
        sigma2 = np.exp(log_params[0])
        phi = np.exp(log_params[1])
        tau2 = np.exp(log_params[2])

        Sigma_DD = matern_cov_matrix(z, z, sigma2=sigma2, phi=phi, nu=nu) #matrice de covariance, 2ème paramètre de Z
        V_DD = Sigma_DD + tau2 * np.eye(len(y)) #à laquelle on ajoute le bruit de mesure

        # Décomposition de Cholesky V_DD = L L^T (slide 75)
        try:
            c_fac, lower = cho_factor(V_DD, lower=True) #calcul L tq V_DD = L*Lt (paramètre lower pour avoir L triangulaire inférieure)
        except np.linalg.LinAlgError:
            return 1e12

        L_diag = np.diag(c_fac)
        if np.any(L_diag <= 0):
            return 1e12

        log_det_V = 2.0 * np.sum(np.log(L_diag))

        # Résolution GLS de beta_hat(theta, tau^2) = (X^T V^{-1} X)^{-1} X^T V^{-1} y (slides 57-59)
        V_inv_X = cho_solve((c_fac, lower), X)
        V_inv_y = cho_solve((c_fac, lower), y)

        Xt_Vinv_X = X.T @ V_inv_X
        Xt_Vinv_y = X.T @ V_inv_y

        try:
            beta_hat = np.linalg.solve(Xt_Vinv_X, Xt_Vinv_y)
        except np.linalg.LinAlgError:
            return 1e12

        resid = y - X @ beta_hat
        V_inv_resid = cho_solve((c_fac, lower), resid)
        quad_form = float(resid.T @ V_inv_resid)

        if method.upper() == "ML":
            # -L_p(theta, tau^2) à constante additive près (slide 59)
            n_obs = len(y)
            nll = 0.5 * (n_obs * np.log(2.0 * np.pi) + log_det_V + quad_form) #opposée de la fonction log à maximiser
        elif method.upper() == "REML":
            # -L_REML(theta, tau^2) à constante additive près (slide 62)
            n_obs, n_cov = X.shape
            sign, log_det_XtVX = np.linalg.slogdet(Xt_Vinv_X)
            if sign <= 0:
                return 1e12
            nll = 0.5 * (
                (n_obs - n_cov) * np.log(2.0 * np.pi)
                + log_det_V
                + log_det_XtVX
                + quad_form
            )
        else:
            raise ValueError("method doit être 'ML' ou 'REML'")

        return nll if np.isfinite(nll) else 1e12

    # Point initial raisonnable calibré sur la variance et l'étendue de profondeur
    y_var = max(np.var(y), 1e-2)
    z_span = max(np.ptp(z), 1.0)
    init_theta = np.array([ #theta = [sigma², phi, tau²] -> point de départ de l'optimisation
        np.log(0.5 * y_var),
        np.log(0.2 * z_span),
        np.log(0.05 * y_var),
    ])

    bounds = [ #log theta
        (np.log(1e-6), np.log(1e8)),        # log(sigma^2)
        (np.log(1e-2), np.log(10.0 * z_span)),  # log(phi)
        (np.log(1e-8), np.log(1e6)),        # log(tau^2)
    ]

    best_res = None
    starting_points = [init_theta]

    for _ in range(n_restarts): #liste les points de départ de thêta pour l'optimisation
        perturbation = rng.normal(loc=0.0, scale=1.0, size=3)
        start_k = np.clip(init_theta + perturbation, [b[0] for b in bounds], [b[1] for b in bounds]) #tire un point de départ autour de theta_init, bornés par bound
        starting_points.append(start_k)

    for x0 in starting_points: #minimisation (local) avec les différents points de départ de thêta -> trouve le meilleur minimum
        res = minimize(
            neg_objective,
            x0=x0,
            method="L-BFGS-B", #quasi-Newton avec bornes
            bounds=bounds, #contraint où les différents paramètres peuvent évoluer
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    #résultats de l'optimisation
    sigma2_hat = float(np.exp(best_res.x[0]))
    phi_hat = float(np.exp(best_res.x[1]))
    tau2_hat = float(np.exp(best_res.x[2]))

    # Calcul final de beta_hat et des quantités précalculées pour V_DD
    Sigma_DD = matern_cov_matrix(z, z, sigma2=sigma2_hat, phi=phi_hat, nu=nu) #matrice de covariance de Z
    V_DD = Sigma_DD + tau2_hat * np.eye(len(y)) #ajout de celle de tau*eps.i
    c_fac, lower = cho_factor(V_DD, lower=True)

    V_inv_X = cho_solve((c_fac, lower), X)
    V_inv_y = cho_solve((c_fac, lower), y)
    beta_hat = np.linalg.solve(X.T @ V_inv_X, X.T @ V_inv_y)

    # Vecteur dual V_DD^{-1} (y - X_D beta_hat) utilisé dans Y^K(y) (slide 69)
    alpha_gls = cho_solve((c_fac, lower), y - X @ beta_hat)

    return {
        "beta": beta_hat,
        "sigma2": sigma2_hat,
        "phi": phi_hat,
        "tau2": tau2_hat,
        "nu": nu,
        "z_train": z,
        "c_fac": c_fac,
        "lower": lower,
        "alpha_gls": alpha_gls,
        "opt_result": best_res,
    }


model = fit_geostat_model(
    X=X_D,
    z=z_train,
    y=y_train,
    nu=2.5,
    method="ML",        # Passe à "REML"pour corriger le biais sur sigma^2 et tau^2 (slide 60-63)
    n_restarts=10,
    seed=42,
)

print(model['beta'])
print(f"sigma2_hat = {model['sigma2']:.6g}")
print(f"phi_hat    = {model['phi']:.6g}")
print(f"tau2_hat   = {model['tau2']:.6g}")


# ===========================================================================
# 8. EXPORT DU MODÈLE (fichier à transmettre avec profil_celerite.py)
#    On ne garde que ce qui sert à calculer t(z), avec les produits précalculés :
#      alpha = sigma2 * V_DD^{-1} (y - X_D beta)   et   inv_l = sqrt(5) / phi
# ===========================================================================
np.savez(
    "profil_krigeage.npz",
    beta=model["beta"],
    z_train=model["z_train"],
    alpha=model["sigma2"] * model["alpha_gls"],
    inv_l=np.sqrt(5.0) / model["phi"],
    z_mean=z_mean,
    nu=model["nu"],
    C=C_MOY, lat=LAT, lon=LON, coef_p=COEF_P,
    sigma2=model["sigma2"], phi=model["phi"], tau2=model["tau2"],  # pour information
)
print("Modèle exporté dans profil_krigeage.npz")


# ===========================================================================
# 9. VÉRIFICATIONS AVEC LE MODULE DE LECTURE
# ===========================================================================
import profil_celerite as pc

# a) Les covariables des deux fichiers doivent être identiques
t_direct = X_D @ model["beta"] + matern_cov_matrix(
    z_train, z_train, model["sigma2"], model["phi"]) @ model["alpha_gls"]
ecart = np.max(np.abs(pc.temperature(z_train) - t_direct))
assert ecart < 1e-6, ("build_design_matrix diffère entre ce code et profil_celerite.py "
                      f"(écart {ecart:.2g} °C)")

# b) Erreur sur les plongées de test
z_test = np.array(deptest)
erreur = pc.temperature(z_test) - np.array(temtest)
print(f"Test : erreur RMS sur t = {np.sqrt(np.mean(erreur**2)):.4f} °C, "
      f"max = {np.max(np.abs(erreur)):.4f} °C")
print(f"c({z_test.min():.0f} m) = {pc.c(z_test.min()):.2f} m/s, "
      f"c({z_test.max():.0f} m) = {pc.c(z_test.max()):.2f} m/s")

z = np.linspace(pc.Z_MIN, pc.Z_MAX, 1000)
plt.scatter(deptest, temtest, s=1, c="k"); plt.plot(z, pc.temperature(z))
plt.show()