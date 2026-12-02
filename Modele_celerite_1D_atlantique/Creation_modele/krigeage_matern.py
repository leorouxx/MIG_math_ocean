import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt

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

A=[(0,2000,100),(2000,3000,30),(3000,4000,30),(4000,5700,100),(5700,6200,30)]

# ==========================================
# 1. PRÉPARATION DES DONNÉES D'ENTRAÎNEMENT
# ==========================================
# Remplacez ces données par votre propre DataFrame contenant 'profondeur' et 'celerite'
# Exemple fictif :
np.random.seed(42)
z_train = np.linspace(0, 100, 30)  # Profondeur (m)
# Vraie fonction + tendance + bruit
c_train = 1500 + 5 * z_train + 50 * np.sin(z_train / 10) + np.random.normal(0, 2, len(z_train))

dir = 'C:/Users/remif/Mines/MIG/Data/Sensors_ctd'
df = pd.read_csv(dir+'/sensors_ctd_data_ESSULYX_26_PL07.csv')
df=df[df['depth']>30]
x=df['depth']
y=df['sound_velocity']
# Extraction des vecteurs d'entraînement
z_list = echantilloner_donnees(x, y, A)[0]
c_list = echantilloner_donnees(x, y, A)[1]

# Conversion directe en tableaux numpy au format attendu (n, 1) pour z et (n,) pour y
z_obs = np.array(z_list)[:, np.newaxis]
y_obs = np.array(c_list)


# ==========================================
# 2. CHOIX DES COVARIABLES (Tendance / Trend)
# ==========================================
def get_covariables(z):
    """
    Définit les covariables X(z) pour la tendance mu(z) = X(z) * beta.
    Exemple ici : [1, z, z^2] (tendance polynomiale d'ordre 2).
    Vous pouvez modifier cette fonction pour ajouter d'autres covariables (ex: température, pression, etc.).
    """
    # z est de dimension (n, 1)
    ones = np.ones((z.shape[0], 1))
    # Vous pouvez empiler d'autres colonnes ici, ex: np.hstack([ones, z, z**2, autre_variable])
    X = np.hstack([ones, z/100, np.log(z/110), np.exp(-((z-400)/1000)**2)])
    return X

X_D = get_covariables(z_obs)
p = X_D.shape[1] # Nombre de paramètres de tendance


# ==========================================
# 3. FONCTION DE COVARIANCE (Noyau / Kernel)
# ==========================================
def matern_covariance(z1, z2, sigma2, phi):
    """
    Modèle de covariance de Matérn nu = 5/2 (isotrope) :
    C(h) = sigma^2 * (1 + s + s^2/3) * exp(-s),  avec s = sqrt(5) * ||h|| / phi
    """
    # Matrice des distances euclidiennes entre z1 et z2
    dist_matrix = np.abs(z1 - z2.T)
    s = np.sqrt(5.0) * dist_matrix / phi
    return sigma2 * (1.0 + s + s**2 / 3.0) * np.exp(-s)


# ==========================================
# 4. MAXIMUM LIKELIHOOD ESTIMATION (MLE)
# ==========================================
def negative_profile_log_likelihood(params, z_obs, y_obs, X_D):
    """
    Calcule l'opposé de la log-vraisemblance profilée (Slide 59 du document).
    params = [log_sigma2, log_phi, log_tau2] (on optimise sur le log pour garder les paramètres positifs)
    """
    sigma2 = np.exp(params[0])
    phi = np.exp(params[1])
    tau2 = np.exp(params[2])

    n = len(y_obs)
    p = X_D.shape[1]

    # Matrice de covariance de Z + bruit de mesure V_DD = Sigma_DD + tau^2 * I_n (Slide 55)
    Sigma_DD = matern_covariance(z_obs, z_obs, sigma2, phi)
    V_DD = Sigma_DD + tau2 * np.eye(n)

    try:
        # Résolution stable via la décomposition de Cholesky (Slide 75)
        L = np.linalg.cholesky(V_DD)
    except np.linalg.LinAlgError:
        return 1e10  # En cas de matrice non définie positive

    # Résolutions triangulaires pour éviter d'inverser explicitement la matrice
    # beta_MLE = (X^T V^{-1} X)^{-1} X^T V^{-1} y (Slide 57)
    invL_X = np.linalg.solve(L, X_D)
    invL_y = np.linalg.solve(L, y_obs)

    Xt_V_inv_X = invL_X.T @ invL_X
    Xt_V_inv_y = invL_X.T @ invL_y

    try:
        beta = np.linalg.solve(Xt_V_inv_X, Xt_V_inv_y)
    except np.linalg.LinAlgError:
        return 1e10

    # Résidus normalisés
    residuals = invL_y - invL_X @ beta
    quad_form = np.sum(residuals**2)

    # Log-déterminant de V_DD via Cholesky (Slide 75)
    log_det_V = 2.0 * np.sum(np.log(np.diagonal(L)))

    # Log-vraisemblance profilée (Slide 59)
    # L_p = -0.5 * n * log(2pi) - 0.5 * log_det(V_DD) - 0.5 * (y - X*beta)^T V_DD^{-1} (y - X*beta)
    log_lik = -0.5 * n * np.log(2 * np.pi) - 0.5 * log_det_V - 0.5 * quad_form

    return -log_lik  # On retourne l'opposé car on utilise un minimiseur (`minimize`)

# Optimisation des hyperparamètres par MLE
# Valeurs initiales pour [log(sigma^2), log(phi), log(tau^2)]
initial_params = np.log([100.0, 10.0, 1.0])
bounds = [(None, None), (None, None), (None, None)]

result = minimize(
    negative_profile_log_likelihood,
    initial_params,
    args=(z_obs, y_obs, X_D),
    method='L-BFGS-B'
)

# Récupération des paramètres optimaux
opt_sigma2 = np.exp(result.x[0])
opt_phi = np.exp(result.x[1])
opt_tau2 = np.exp(result.x[2])

print("--- Paramètres optimisés par MLE ---")
print(f"Variance du champ (sigma^2) : {opt_sigma2:.4f}")
print(f"Portée (phi)               : {opt_phi:.4f}")
print(f"Variance du bruit (tau^2)  : {opt_tau2:.4f}")

# Recalcul de beta optimal avec les paramètres convergés (Slide 57)
n = len(y_obs)
Sigma_DD = matern_covariance(z_obs, z_obs, opt_sigma2, opt_phi)
V_DD = Sigma_DD + opt_tau2 * np.eye(n)
L = np.linalg.cholesky(V_DD)
invL_X = np.linalg.solve(L, X_D)
invL_y = np.linalg.solve(L, y_obs)
beta_mle = np.linalg.solve(invL_X.T @ invL_X, invL_X.T @ invL_y)
print(f"Coefficients de tendance (beta) : {beta_mle}")


# ==========================================
# 5. PRÉDICTION (KRIGING / KERNEL REGRESSION)
# ==========================================
def predict_kriging(z_new, z_obs, y_obs, X_D, beta, opt_sigma2, opt_phi, opt_tau2):
    """
    Effectue la prédiction par Krigeage (Espérance conditionnelle, Slide 69 et 71)
    Y^K(y) = X_T * beta + Sigma_TD * V_DD^{-1} * (y - X_D * beta)
    """
    z_new = z_new[:, np.newaxis]
    X_T = get_covariables(z_new)

    n = len(y_obs)
    Sigma_DD = matern_covariance(z_obs, z_obs, opt_sigma2, opt_phi)
    V_DD = Sigma_DD + opt_tau2 * np.eye(n)

    # Covariances entre les points de prédiction et d'observation (Slide 68)
    Sigma_TD = matern_covariance(z_new, z_obs, opt_sigma2, opt_phi)
    Sigma_TT = matern_covariance(z_new, z_new, opt_sigma2, opt_phi)

    # Résolution de V_DD^{-1} * (y - X_D * beta)
    residual_y = y_obs - X_D @ beta
    V_inv_residual = np.linalg.solve(V_DD, residual_y)

    # Espérance conditionnelle / Prédiction Y^K (Slide 69)
    y_pred = X_T @ beta + Sigma_TD @ V_inv_residual

    # Variance de prédiction / Kriging variance (Slide 35 et 69)
    V_inv_Sigma_DT = np.linalg.solve(V_DD, Sigma_TD.T)
    var_pred = np.diagonal(Sigma_TT - Sigma_TD @ V_inv_Sigma_DT)

    return y_pred, var_pred

# Grille de profondeurs pour tracer la courbe lissée
z_new = np.linspace(z_obs.min(), z_obs.max(), 200)
c_pred, var_pred = predict_kriging(z_new, z_obs, y_obs, X_D, beta_mle, opt_sigma2, opt_phi, opt_tau2)
sigma_pred = np.sqrt(np.maximum(0, var_pred))


# ==========================================
# 6. EXPORT DU MODÈLE (fichier à transmettre avec profil_celerite.py)
# ==========================================
# On ne garde que ce qui sert à calculer c(z), avec les produits précalculés :
#   alpha = sigma^2 * V_DD^{-1} (y - X_D beta)   (une seule résolution de Cholesky, faite ici)
#   inv_l = sqrt(5) / phi
# /!\ get_covariables doit être recopiée à l'identique dans profil_celerite.py
alpha = opt_sigma2 * np.linalg.solve(L.T, np.linalg.solve(L, y_obs - X_D @ beta_mle))

np.savez(
    "profil_krigeage.npz",
    beta=beta_mle,
    z_obs=z_obs.flatten(),
    alpha=alpha,
    inv_l=np.sqrt(5.0) / opt_phi,
    sigma2=opt_sigma2, phi=opt_phi, tau2=opt_tau2,  # pour information
)
print("Modèle exporté dans profil_krigeage.npz")

# Vérification : le module de lecture redonne la même prédiction que predict_kriging
import profil_celerite
ecart = np.max(np.abs(profil_celerite.c(z_new) - c_pred))
assert ecart < 1e-6, f"profil_celerite.py diffère de ce code (écart {ecart:.2g} m/s) : vérifier get_covariables"
print(f"Module de lecture vérifié (écart max {ecart:.1e} m/s)")


# ==========================================
# 7. AFFICHAGE DU GRAPHIQUE (PLOT)
# ==========================================
plt.figure(figsize=(8, 6))

# Tracé des points d'entraînement mesurés
plt.scatter(y_obs, z_obs.flatten(), color='red', label='Observations ($c_z$, $z$)', zorder=5)

# Tracé de la courbe de prédiction (Kriging)
plt.plot(c_pred, z_new, color='blue', label='Interpolation Kriging (Espérance)', linewidth=2)

# Tracé de l'enveloppe d'incertitude à ± 2 écarts-types (intervalle de confiance à ~95%)
plt.fill_betweenx(z_new, c_pred - 2 * sigma_pred, c_pred + 2 * sigma_pred, color='blue', alpha=0.15, label='Incertitude $/m 2/sigma$')

# Habillage du graphique (axe de la profondeur inversé géologiquement si besoin, ou standard)
plt.xlabel('Célérité $c(z)$ (m/s)')
plt.ylabel('Profondeur $z$ (m)')
plt.title('Modélisation par Processus Gaussien (Kriging)')
plt.legend()
plt.gca().invert_yaxis()
plt.grid(True, linestyle='--', alpha=0.6)

# Inverser l'axe Y si vous préférez voir la profondeur croître vers le bas :
# plt.gca().invert_yaxis()

plt.show()