import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. Récupération et préparation des données
# ---------------------------------------------------------------------------

dir_ctd    = "Sensors_ctd"
dir_usbl   = "Sensors_usbl"
dir_fusion = "Sensors_fusion"

plongees = ["03","14","16"]
ctd_data = {
    p: pd.read_csv(f"{dir_ctd}/sensors_ctd_data_DEMO-ULYX_2024_PL{p}.csv")
    for p in plongees
}
usbl_data = {
    p: pd.read_csv(f"{dir_usbl}/sensors_usbl_vehicle_DEMO-ULYX_2024_PL{p}.csv")
    for p in plongees
}
fusion_data = {
    p: pd.read_csv(f"{dir_fusion}/sensors_fusiond_data_DEMO-ULYX_2024_PL{p}.csv")
    for p in plongees
}


def extraire_profil_profondeur(
    df: pd.DataFrame,
    colonne_profondeur: str = "depth",
    seuil_debut: float = 30.0,
    seuil_pic: float = 1000.0,
    seuil_fin: float = 500.0,
    inclure_ligne_arret: bool = False,
    exiger_pic_atteint: bool = True,
) -> pd.DataFrame:
    """
    Extrait d'un DataFrame la portion partant du premier dépassement de `seuil_debut`,
    passant par au moins `seuil_pic`, et s'arrêtant dès que la profondeur passe sous `seuil_fin`
    après avoir atteint `seuil_pic`.
    """
    if colonne_profondeur not in df.columns:
        raise ValueError(
            f"Colonne '{colonne_profondeur}' introuvable. "
            f"Colonnes disponibles : {list(df.columns)}"
        )

    prof = pd.to_numeric(df[colonne_profondeur], errors="coerce")

    started = False
    reached_pic = False
    indices_gardes: list = []

    for idx, val in prof.items():
        if pd.isna(val):
            if started:
                indices_gardes.append(idx)
            continue

        if not started:
            if val > seuil_debut:
                started = True
            else:
                continue

        if val >= seuil_pic:
            reached_pic = True

        if reached_pic and val < seuil_fin:
            if inclure_ligne_arret:
                indices_gardes.append(idx)
            break

        indices_gardes.append(idx)

    if exiger_pic_atteint and not reached_pic:
        raise ValueError(
            f"Le seuil de {seuil_pic} m n'a jamais été atteint après le départ (> {seuil_debut} m)."
        )

    return df.loc[indices_gardes].copy()

for cle in fusion_data :
    fusion_data[cle] = extraire_profil_profondeur(fusion_data[cle],"depth")
    # print(len(fusion_data[cle]))



def preparer_df_sous_echantillonne(
    csv_dict: dict[str, pd.DataFrame],
    cles: list[str],
    nb_pts: int,
) -> pd.DataFrame:
    """
    Concatène les DataFrames correspondant à `cles` dans `csv_dict`,
    trie par `timestamp` croissant, puis sous-échantillonne avec un pas
    `len(df) // nb_pts` pour conserver au plus `nb_pts` lignes.
    """
    if nb_pts <= 0:
        raise ValueError("`nb_pts` doit être strictement positif.")

    dfs = [csv_dict[k] for k in cles if k in csv_dict and csv_dict[k] is not None]
    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)
    if df.empty:
        return df

    df = df.sort_values("timestamp", ascending=True, kind="mergesort").reset_index(drop=True)

    n = len(df)
    if n > nb_pts:
        pas = max(1, n // nb_pts)
        df = df.iloc[::pas].iloc[:nb_pts].reset_index(drop=True)

    return df

csv_train = preparer_df_sous_echantillonne(fusion_data,["16"],1000)
csv_test = preparer_df_sous_echantillonne(fusion_data,["16"],1000)

temp_test = csv_test["temperature"]
dep_test = csv_test["depth"]
lon_test = csv_test["longitude"]
lat_test = csv_test["latitude"]
cson_test = csv_test["sound_velocity"]

temp_train = csv_train["temperature"]
dep_train = csv_train["depth"]
lon_train = csv_train["longitude"]
lat_train = csv_train["latitude"]
cson_train = csv_train["sound_velocity"]

print("Préparation des données : OK")

# ---------------------------------------------------------------------------
# 1. Conversion (lon, lat) -> (x, y) en mètres et tri des données 3D
# ---------------------------------------------------------------------------
def lonlat_to_xy_meters(lon, lat, lon0=None, lat0=None): #origine à la moyenne des longitude/latitude
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if lon0 is None:
        lon0 = float(np.mean(lon))
    if lat0 is None:
        lat0 = float(np.mean(lat))

    R_earth = 6_371_000.0
    lat0_rad = np.deg2rad(lat0)
    x = R_earth * np.cos(lat0_rad) * np.deg2rad(lon - lon0)
    y = R_earth * np.deg2rad(lat - lat0)
    return x, y, lon0, lat0


def make_3d_dataset(lon_vals, lat_vals, z_vals, y_vals_obs, lon0=None, lat0=None): #met x,y,z,valeur_observée dans un dataframe
    x_m, y_m, lon0, lat0 = lonlat_to_xy_meters(lon_vals, lat_vals, lon0=lon0, lat0=lat0)
    df = pd.DataFrame({
        "x": x_m,
        "y": y_m,
        "z": np.asarray(z_vals, dtype=float),
        "val": np.asarray(y_vals_obs, dtype=float),
    }).sort_values("z").reset_index(drop=True)
    coords = df[["x", "y", "z"]].to_numpy(dtype=float)
    vals = df["val"].to_numpy(dtype=float)
    return coords, vals, lon0, lat0


coords_obs, y_obs, lon0, lat0 = make_3d_dataset(
    lon_vals=lon_test,
    lat_vals=lat_test,
    z_vals=dep_test,
    y_vals_obs=temp_test,
)


# ---------------------------------------------------------------------------
# 2. Covariables X(x, y, z) à dimension constante
# ---------------------------------------------------------------------------
def build_design_matrix_3d( #construction de la matrice X
    coords: np.ndarray,
    z_ref: float,
    x_ref: float = 0.0,
    y_ref: float = 0.0,
    l_xy: float = 300.0,
) -> np.ndarray:
    x = coords[:, 0]
    y = coords[:, 1]
    z = np.maximum(coords[:, 2], 1.0)

    return np.column_stack([
        np.ones_like(z),
        z / z_ref,
        (z / z_ref) ** 2,
        np.log(z / 110.0)
    ])


# ---------------------------------------------------------------------------
# 3. Noyau de Matérn 3/2 anisotrope en (xy) et (z)
# ---------------------------------------------------------------------------
def matern52_1d(r: np.ndarray, length_scale: float) -> np.ndarray: #noyau de matérn 1D avec nu = 5/2
    r_abs = np.abs(r)
    scaled = np.sqrt(5.0) * r_abs / length_scale
    return (1.0 + scaled + (scaled ** 2) / 3.0) * np.exp(-scaled)


def matern32_aniso_cov_matrix(
    P1: np.ndarray,
    P2: np.ndarray,
    sigma2: float,
    l_z: float,
) -> np.ndarray:

    P1 = P1.reshape((len(P1) ,1,  -1))
    P2 = P2.reshape((1, len(P1), -1))

    d = np.linalg.norm(P1 - P2, axis=2)

    return sigma2 * matern52_1d(d, l_z) #produit des deux noyaux de Matérn avec des longueurs caractéristiques différentes


# ---------------------------------------------------------------------------
# 4. Inférence par ML / REML avec l_xy fixé, l_z optimisé et plancher tau2_min
# ---------------------------------------------------------------------------
def fit_geostat_model_3d(
    coords: np.ndarray,
    y: np.ndarray,
    l_xy: float = 300.0,
    method: str = "ML",
    n_restarts: int = 10,
    seed: int = 42,
    lz_bounds: tuple[float, float] | None = (2.0, 200.0), #bornes pour lz
    tau2_min: float = 1e-3, #minimum pour tau²
):
    rng = np.random.default_rng(seed)
    z = coords[:, 2]
    x_ref = float(np.mean(coords[:, 0])) #coordonnées selon x
    y_ref = float(np.mean(coords[:, 1]))
    z_ref = max(float(np.mean(z)), 1.0)
    X = build_design_matrix_3d(coords, z_ref=z_ref, x_ref=x_ref, y_ref=y_ref, l_xy=l_xy) #matrice X
    n_obs, n_cov = X.shape

    y_var = max(float(np.var(y)), 1e-2)
    z_span = max(float(np.ptp(z)), 1.0) #zmax - zmin

    if lz_bounds is None:
        lz_min, lz_max = 2.0, max(200.0, 2.0 * z_span)
    else:
        lz_min, lz_max = lz_bounds

    tau2_floor = max(float(tau2_min), 1e-10)
    tau2_ceil = max(1e6, 10.0 * y_var)

    def neg_objective(log_params: np.ndarray) -> float: #définition de la fonction de vraisemblance (selon la méthode)
        sigma2 = np.exp(log_params[0])
        l_z = np.exp(log_params[1])
        tau2 = np.exp(log_params[2])

        Sigma_DD = matern32_aniso_cov_matrix(coords, coords, sigma2=sigma2, l_z=l_z)
        V_DD = Sigma_DD + tau2 * np.eye(n_obs)

        try:
            c_fac, lower = cho_factor(V_DD, lower=True)
        except np.linalg.LinAlgError:
            return 1e12

        L_diag = np.diag(c_fac)
        if np.any(L_diag <= 0):
            return 1e12

        log_det_V = 2.0 * np.sum(np.log(L_diag))

        V_inv_X = cho_solve((c_fac, lower), X)
        V_inv_y = cho_solve((c_fac, lower), y)

        Xt_Vinv_X = X.T @ V_inv_X + 1e-8 * np.eye(n_cov)
        Xt_Vinv_y = X.T @ V_inv_y

        try:
            beta_hat = np.linalg.solve(Xt_Vinv_X, Xt_Vinv_y)
        except np.linalg.LinAlgError:
            return 1e12

        resid = y - X @ beta_hat
        V_inv_resid = cho_solve((c_fac, lower), resid)
        quad_form = float(resid.T @ V_inv_resid)

        if method.upper() == "ML":
            nll = 0.5 * (n_obs * np.log(2.0 * np.pi) + log_det_V + quad_form)
        elif method.upper() == "REML":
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

    init_lz = np.clip(25.0, lz_min, lz_max)
    init_tau2 = np.clip(0.05 * y_var, tau2_floor, tau2_ceil)
    init_theta = np.array([
        np.log(0.5 * y_var),
        np.log(init_lz),
        np.log(init_tau2),
    ])

    bounds = [
        (np.log(1e-6), np.log(1e8)),
        (np.log(lz_min), np.log(lz_max)),
        (np.log(tau2_floor), np.log(tau2_ceil)),
    ]

    best_res = None
    starting_points = [init_theta]
    for _ in range(n_restarts):
        perturbation = rng.normal(loc=0.0, scale=0.8, size=3)
        start_k = np.clip(
            init_theta + perturbation,
            [b[0] for b in bounds],
            [b[1] for b in bounds],
        )
        starting_points.append(start_k)

    for x0 in starting_points:
        res = minimize(neg_objective, x0=x0, method="L-BFGS-B", bounds=bounds)
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    sigma2_hat = float(np.exp(best_res.x[0]))
    l_z_hat = float(np.exp(best_res.x[1]))
    tau2_hat = float(np.exp(best_res.x[2]))

    Sigma_DD = matern32_aniso_cov_matrix(coords, coords, sigma2=sigma2_hat, l_z=l_z_hat)
    V_DD = Sigma_DD + tau2_hat * np.eye(n_obs)
    c_fac, lower = cho_factor(V_DD, lower=True)

    V_inv_X = cho_solve((c_fac, lower), X)
    V_inv_y = cho_solve((c_fac, lower), y)
    beta_hat = np.linalg.solve(X.T @ V_inv_X + 1e-8 * np.eye(n_cov), X.T @ V_inv_y)
    alpha_gls = cho_solve((c_fac, lower), y - X @ beta_hat)

    return {
        "beta": beta_hat,
        "sigma2": sigma2_hat,
        "l_xy": l_xy,
        "l_z": l_z_hat,
        "tau2": tau2_hat,
        "x_ref": x_ref,
        "y_ref": y_ref,
        "z_ref": z_ref,
        "coords_train": coords,
        "c_fac": c_fac,
        "lower": lower,
        "alpha_gls": alpha_gls,
        "opt_result": best_res,
    }


# ---------------------------------------------------------------------------
# 5. Prédiction conditionnelle par blocs (le batch)
# ---------------------------------------------------------------------------
def predict_kriging_3d(model: dict, coords_target: np.ndarray, batch_size: int = 1000):
    n_target = len(coords_target)
    y_pred = np.empty(n_target, dtype=float)
    std_pred = np.empty(n_target, dtype=float)
    coords_D = model["coords_train"]

    for start in range(0, n_target, batch_size):
        end = min(start + batch_size, n_target)
        P_batch = coords_target[start:end]

        X_T = build_design_matrix_3d(
            P_batch,
            z_ref=model["z_ref"],
            x_ref=model["x_ref"],
            y_ref=model["y_ref"],
            l_xy=model["l_xy"],
        )
        Sigma_TD = matern32_aniso_cov_matrix(
            P_batch, coords_D,
            sigma2=model["sigma2"], l_z=model["l_z"],
        )
        y_pred[start:end] = X_T @ model["beta"] + Sigma_TD @ model["alpha_gls"]

###optimisation à faire (fin du diapo)


        V_inv_Sigma_DT = cho_solve((model["c_fac"], model["lower"]), Sigma_TD.T)
        var_cond = model["sigma2"] - np.sum(Sigma_TD.T * V_inv_Sigma_DT, axis=0)
        std_pred[start:end] = np.sqrt(np.maximum(var_cond, 0.0))

    return y_pred, std_pred


def predict_kriging_3d_single_point(model: dict, target: np.ndarray):
    """
    target.shape = (3,)
    """
    coords_D = model["coords_train"]

    X_T = build_design_matrix_3d(
        target,
        z_ref=model["z_ref"],
        x_ref=model["x_ref"],
        y_ref=model["y_ref"],
        l_xy=model["l_xy"],
    )
    
    Sigma_TD = matern32_aniso_cov_matrix(
        target, coords_D,
        sigma2=model["sigma2"], l_z=model["l_z"],
    )
    y_pred = X_T @ model["beta"] + Sigma_TD @ model["alpha_gls"]


    V_inv_Sigma_DT = cho_solve((model["c_fac"], model["lower"]), Sigma_TD.T)
    var_cond = model["sigma2"] - np.sum(Sigma_TD.T * V_inv_Sigma_DT, axis=0)

    std_pred = np.sqrt(np.maximum(var_cond, 0.0))

    return y_pred, std_pred


# ---------------------------------------------------------------------------
# 6. Étape 1 : estimation tendance + covariance sur données réelles, puis
#    génération sur grille avec espérance + N(0, sigma)
#    Étape 2 : vrai krigeage depuis cette grille vers le champ dense
# ---------------------------------------------------------------------------
def make_coarse_grid_adaptive_z( #grille de points espacés non uniformément en z
    x_center: float = 0.0,
    y_center: float = 0.0,
    nx: int = 7, #nombre de points selon l'axe Ox
    ny: int = 7, #nombre de points selon l'axe Oy
) -> np.ndarray:
    xs = np.linspace(x_center - 1000.0, x_center + 1000.0, nx) #cube de 2km de côté
    ys = np.linspace(y_center - 1000.0, y_center + 1000.0, ny)

    z_upper = np.linspace(5.0, 250.0, 3) #zone peu profonde
    z_lower = np.linspace(250.0, 3000.0, 4) #zone profonde
    zs = np.unique(np.concatenate([z_upper, z_lower]))

    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])


def make_regular_grid_1km_3km( #grille de points espacés uniformément
    domain_width: float,
    domain_height: float,
    z_min: float = 1.0,
    nx: int = 21,
    ny: int = 21,
    nz: int = 61
) -> np.ndarray:
    xs = np.linspace(- domain_width/2, domain_width/2, nx)
    ys = np.linspace(- domain_width/2, domain_width/2, ny)
    zs = np.linspace(z_min, domain_height, nz)
    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])


def sample_grid_from_trend_and_sigma( #Évalue l'espérance conditionnelle sur `coords_grid` et ajoute un bruit gaussien N(0, sigma) avec sigma = sqrt(sigma2_hat)
    model_1: dict,
    coords_grid: np.ndarray,
    seed: int = 42
) -> np.ndarray:

    rng = np.random.default_rng(seed)

    beta = model_1["beta"]
    X = build_design_matrix_3d(coords_grid, model_1["z_ref"])

    mu_grid =  X @ beta

    Sigma_DD = matern32_aniso_cov_matrix(coords_grid, coords_grid, sigma2=model_1["sigma2"], l_z=model_1["l_z"])

    eps = rng.multivariate_normal(np.zeros((len(coords_grid),)), Sigma_DD, method="cholesky")

    print(f"{eps.shape = }")

    return mu_grid + eps


# # --- Étape 1 : estimation de la tendance déterministe et de la covariance sur les données réelles
# print("ETAPE 1 : INFERENCE")
# model_1 = fit_geostat_model_3d(
#    coords=coords_obs,
#    y=y_obs,
#    l_xy=300.0,
#    method="ML",
#    n_restarts=10,
#    seed=42,
#    lz_bounds=(2.0, 200.0),
#    tau2_min=1e-3,
# )
# print(f"[Étape 1] beta_hat   = {model_1['beta']}")
# print(f"[Étape 1] sigma2_hat = {model_1['sigma2']:.6g} (sigma = {np.sqrt(model_1['sigma2']):.6g})")
# print(f"[Étape 1] l_xy       = {model_1['l_xy']:.6g} m (fixé)")
# print(f"[Étape 1] l_z_hat    = {model_1['l_z']:.6g} m (MLE)")
# print(f"[Étape 1] tau2_hat   = {model_1['tau2']:.6g}")

import json

def write_dict_to_json(data: dict, filename: str):
    """Write a dictionary containing NumPy arrays to a JSON file."""

    def numpy_encoder(obj):
        if isinstance(obj, np.ndarray):
            return {
                "__numpy_array__": True,
                "data": obj.tolist(),
                "dtype": str(obj.dtype)
            }
        else:
            return {}
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(filename, "w") as f:
        json.dump(data, f, default=numpy_encoder, indent=4)


def read_dict_from_json(filename: str) -> dict:
    """Read a JSON file and reconstruct NumPy arrays."""

    def numpy_decoder(obj):
        if "__numpy_array__" in obj:
            return np.array(obj["data"], dtype=obj["dtype"])
        return obj

    with open(filename, "r") as f:
        data = json.load(f, object_hook=numpy_decoder)

    return data

# write_dict_to_json(model_1, "model_1.json")


model_1 = read_dict_from_json('model_1.json')


# Création de la grille et valeur = espérance + N(0, sigma)


DOMAIN_WIDTH = 3000

CARAC_DIST = 100

nx = DOMAIN_WIDTH // CARAC_DIST
ny = DOMAIN_WIDTH // CARAC_DIST 


xs = np.linspace(- DOMAIN_WIDTH/2, DOMAIN_WIDTH/2, 15)
ys = np.linspace(- DOMAIN_WIDTH/2, DOMAIN_WIDTH/2, 15)

zs_upper = np.linspace( 10,  200, 10)
zs_lower = np.linspace(210, 3000, 10)


XX_upper, YY_upper, ZZ_upper = np.meshgrid(xs, ys, zs_upper, indexing="ij")
XX_lower, YY_lower, ZZ_lower = np.meshgrid(xs, ys, zs_lower, indexing="ij")

coords_upper = np.column_stack([XX_upper.ravel(), YY_upper.ravel(), ZZ_upper.ravel()])
coords_lower = np.column_stack([XX_lower.ravel(), YY_lower.ravel(), ZZ_lower.ravel()])


print(f"upper prediction {coords_upper.shape} points")
y_upper = sample_grid_from_trend_and_sigma(
    model_1 = model_1,
    coords_grid=coords_upper,
    seed=42
)

model_1["sigma2"] /= 10

print(f"lower prediction {coords_lower.shape} points")
y_lower = sample_grid_from_trend_and_sigma(
    model_1 = model_1,
    coords_grid=coords_lower,
    seed=42
)


random_field = {
    "coords" : np.concatenate((coords_upper, coords_lower), axis=0),
    "values" : np.concatenate((y_upper, y_lower), axis=0),
}

write_dict_to_json(random_field, "sea_grid.json")

print("ON A FINI LA GRILLE")
raise SystemExit
# --- Étape 2 : vrai krigeage à partir des points de la grille vers le champ dense (ajout des données initiales ?)

y_coarse_var = max(float(np.var(y_coarse)), 1e-2) #paliers minimums pour les variances sigma et tau
tau2_floor_step2 = max(0.05 * y_coarse_var, 1e-2)

#model_2 = fit_geostat_model_3d(
#    coords=coords_coarse,
#    y=y_coarse,
#    l_xy=300.0,
#    method="ML",
#    n_restarts=10,
#    seed=42,
#    lz_bounds=(2.0, 200.0),
#    tau2_min=tau2_floor_step2,
#)
#print(f"[Étape 2] sigma2_hat = {model_2['sigma2']:.6g}")
#print(f"[Étape 2] l_z_hat    = {model_2['l_z']:.6g} m (MLE)")
#print(f"[Étape 2] tau2_hat   = {model_2['tau2']:.6g}")

coords_dense = make_regular_grid_1km_3km(
    x_center=float(np.mean(coords_obs[:, 0])),
    y_center=float(np.mean(coords_obs[:, 1])),
    z_min=1.0,
    z_max=3000.0,
    nx=21,
    ny=21,
    nz=61,
)

print("Starting kriging")

#y_dense, std_dense = predict_kriging_3d(model_1, coords_dense, batch_size=1000)
y, std = predict_kriging_3d_single_point(model_1, np.array([[-500,300,2700]]))
print(f"{y = }")
print(f"{std = }")

# ---------------------------------------------------------------------------
# 7. Visualisation de contrôle profil vertical (comparaison aux données train)
# ---------------------------------------------------------------------------
x_train_m, y_train_m, _, _ = lonlat_to_xy_meters(lon_train, lat_train, lon0=lon0, lat0=lat0)

coords_eval = np.column_stack([
    x_train_m,
    y_train_m,
    np.asarray(dep_train, dtype=float),
])

y_exp_sorted_idx = np.argsort(coords_eval[:, 2]) #indices des données expérimentales triées par profondeur croissante
z_sorted = coords_eval[y_exp_sorted_idx, 2]
y_exp_sorted = np.asarray(temp_train, dtype=float)[y_exp_sorted_idx]

y_pred_2, std_pred_2 = predict_kriging_3d(model_1, coords_eval, batch_size=1000) #estimation à partir du modèle estimé avec la grille

y_pred_2_s = y_pred_2[y_exp_sorted_idx]
std_pred_2_s = std_pred_2[y_exp_sorted_idx]

k_95 = norm.ppf(0.975)

plt.figure(figsize=(8, 6))
plt.scatter(z_sorted, y_exp_sorted, color="blue", s=3, zorder=5, label="Observations (train)")
plt.plot(z_sorted, y_pred_2_s, color="red", lw=1.5, zorder=4, label="Étape 2 (vrai krigeage depuis grille)")
plt.fill_between(
    z_sorted,
    y_pred_2_s - k_95 * std_pred_2_s,
    y_pred_2_s + k_95 * std_pred_2_s,
    color="red",
    alpha=0.12,
    zorder=2,
    label="Enveloppe 95 % (Étape 2)",
)

plt.gca().invert_yaxis()
plt.xlabel("Profondeur (m)")
plt.ylabel("Température (en °C)")
plt.title("Double krigeage 3D")
plt.legend(loc="lower left")
plt.grid(True)
plt.show()


# ---------------------------------------------------------------------------
# 8. Cartes 2D à profondeurs fixées
# ---------------------------------------------------------------------------
def plot_2d_sound_velocity_maps(
    model_c: dict,
    z_levels: list[float] = [50.0,70,90,110,130,150],
    x_span: tuple[float, float] = (-1000.0, 1000.0),
    y_span: tuple[float, float] = (-1000.0, 1000.0),
    x_center: float | None = None,
    y_center: float | None = None,
    n_xy: int = 60,
    coords_traj: np.ndarray | None = None,
    tol_z_traj: float = 25.0,
    batch_size: int = 2000,
    cmap: str = "viridis",
    robust_percentiles: tuple[float, float] | None = None,
):
    if x_center is None:
        x_center = float(np.mean(model_c["coords_train"][:, 0]))
    if y_center is None:
        y_center = float(np.mean(model_c["coords_train"][:, 1]))

    xs = np.linspace(x_center + x_span[0], x_center + x_span[1], n_xy)
    ys = np.linspace(y_center + y_span[0], y_center + y_span[1], n_xy)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    xy_flat = np.column_stack([XX.ravel(), YY.ravel()])

    n_plots = len(z_levels)
    ncols = min(2, n_plots)
    nrows = int(np.ceil(n_plots / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.8 * ncols, 5.4 * nrows),
        squeeze=False,
    )

    for idx, z_val in enumerate(z_levels):
        r_idx, c_idx = divmod(idx, ncols)
        ax = axes[r_idx][c_idx]

        P_slice = np.column_stack([
            xy_flat[:, 0],
            xy_flat[:, 1],
            np.full(len(xy_flat), float(z_val), dtype=float),
        ])
        c_slice, _ = predict_kriging_3d(model_c, P_slice, batch_size=batch_size)
        C2D = c_slice.reshape((n_xy, n_xy))

        if robust_percentiles is not None:
            vmin_z, vmax_z = np.percentile(C2D, robust_percentiles)
        else:
            vmin_z, vmax_z = float(np.min(C2D)), float(np.max(C2D))

        if np.isclose(vmin_z, vmax_z):
            vmin_z -= 1e-3
            vmax_z += 1e-3

        im = ax.pcolormesh(
            XX,
            YY,
            C2D,
            shading="auto",
            cmap=cmap,
            vmin=vmin_z,
            vmax=vmax_z,
        )

        span_z = vmax_z - vmin_z
        fmt = "%.4f" if span_z < 0.05 else ("%.3f" if span_z < 0.5 else "%.2f")
        cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.03, format=fmt)
        cbar.set_label("Valeur (m/s ou °C)", fontsize=9)

        try:
            levels_local = np.linspace(vmin_z, vmax_z, 7)
            ax.contour(
                XX,
                YY,
                C2D,
                levels=levels_local,
                colors="white",
                linewidths=0.75,
                alpha=0.7,
            )
        except ValueError:
            pass

        if coords_traj is not None and len(coords_traj) > 0:
            near_z = np.abs(coords_traj[:, 2] - z_val) <= tol_z_traj
            if np.any(near_z):
                ax.scatter(
                    coords_traj[near_z, 0],
                    coords_traj[near_z, 1],
                    s=12,
                    c="crimson",
                    edgecolors="white",
                    linewidths=0.4,
                    label=f"|z - {z_val:.0f}| <= {tol_z_traj:.0f} m",
                )
                ax.legend(loc="upper right", fontsize=8)

        ax.set_title(f"Champ à z = {z_val:.0f} m (Δ = {vmax_z - vmin_z:.3g})")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", alpha=0.35)

    for idx in range(n_plots, nrows * ncols):
        r_idx, c_idx = divmod(idx, ncols)
        axes[r_idx][c_idx].set_visible(False)

    fig.suptitle(
        "Cartes 2D à profondeurs fixées — Échelle adaptée à chaque profondeur",
        fontsize=13,
    )
    plt.tight_layout()
    plt.show()


plot_2d_sound_velocity_maps(model_1)