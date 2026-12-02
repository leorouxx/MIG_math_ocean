import json

import numpy as np
from scipy.linalg import cho_solve, cho_factor
import gsw_stripped as gsw


def read_dict_from_json(filename: str) -> dict:
    """Read a JSON file and reconstruct NumPy arrays."""

    def numpy_decoder(obj):
        if "__numpy_array__" in obj:
            return np.array(obj["data"], dtype=obj["dtype"])
        return obj

    with open(filename, "r") as f:
        data = json.load(f, object_hook=numpy_decoder)

    return data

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

    with open(filename, "w") as f:
        json.dump(data, f, default=numpy_encoder, indent=4)



class ChampCelerite:
    CONDUCTIVITY: float = 5
    LONGITUDE: float = 12.56
    LATITUDE : float = 40.028
    COEFF_P: float = 0.1017

    model: dict
    grid : dict
    _kriging_fixed: np.ndarray

    def __init__(self, model_path: str, grid_path: str):
        self.model = read_dict_from_json(model_path)
        self.grid = read_dict_from_json(grid_path)

        self._precompute_kriging()

    def _precompute_kriging(self):
        try:
            with open("_preprocess_kriging.json","r"):
                pass

            res = read_dict_from_json("_preprocess_kriging.json")
            self._kriging_fixed = res["_kriging_fixed"]
            return

        except FileNotFoundError:
            pass

        sigma2 = self.model["sigma2"]
        l_z = self.model["l_z"]
        l_xy = self.model["l_xy"]
        tau2 = self.model["tau2"]

        X = self._build_design_matrix(self.grid["coords"], z_ref=self.model["z_ref"])
        n_obs, n_cov = X.shape
    
        Sigma_DD = self._matern32_aniso_cov_matrix(self.grid["coords"], self.grid["coords"], sigma2=sigma2, l_xy=l_xy, l_z=l_z)
        V_DD = Sigma_DD + tau2 * np.eye(n_obs)
        c_fac, lower = cho_factor(V_DD, lower=True)

        
        y = self.grid["values"]

        V_inv_X = cho_solve((c_fac, lower), X)
        V_inv_y = cho_solve((c_fac, lower), y)
        beta_hat = np.linalg.solve(X.T @ V_inv_X + 1e-8 * np.eye(n_cov), X.T @ V_inv_y)

        self._kriging_fixed = cho_solve((c_fac, lower), y - X @ beta_hat)
        write_dict_to_json({"_kriging_fixed" : self._kriging_fixed},"_preprocess_kriging.json" )

    def _build_design_matrix(
            self,
            coords: np.ndarray,
            z_ref: float,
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
    
    def _matern52_1d(self, r: np.ndarray, length_scale: float) -> np.ndarray: #noyau de matérn 1D avec nu = 5/2
        r_abs = np.abs(r)
        scaled = np.sqrt(5.0) * r_abs / length_scale
        return (1.0 + scaled + (scaled ** 2) / 3.0) * np.exp(-scaled)

    def _matern32_aniso_cov_matrix(
        self,
        P1: np.ndarray,
        P2: np.ndarray,
        sigma2: float,
        l_xy: float,
        l_z: float,
    ) -> np.ndarray:
        dx = P1[:, 0:1] - P2[:, 0:1].T
        dy = P1[:, 1:2] - P2[:, 1:2].T
        dz = P1[:, 2:3] - P2[:, 2:3].T
        d_xy = np.hypot(dx, dy) #distance euclidienne
        return sigma2 * self._matern52_1d(d_xy, l_xy) * self._matern52_1d(dz, l_z) #produit des deux noyaux de Matérn avec des longueurs caractéristiques différentes

    def _predict_kriging(self, target):
        coords_D = self.grid["coords"]

        X_T = self._build_design_matrix(
            target,
            z_ref = self.model["z_ref"],
        )
        
        Sigma_TD = self._matern32_aniso_cov_matrix(
            target, coords_D,
            sigma2=self.model["sigma2"], l_xy=self.model["l_xy"], l_z=self.model["l_z"],
        )
        y_pred = X_T @ self.model["beta"] + Sigma_TD @ self._kriging_fixed

        return y_pred
    
    def get_celerite(self, pos):
        t =  self._predict_kriging(np.array([pos]))
        z = pos[2]
        p = self.COEFF_P * z                                              # pression de mer (dbar)

        SP = gsw.SP_from_C(self.CONDUCTIVITY, t, p)                       # salinité pratique
        SA = gsw.SA_from_SP(SP, p, self.LONGITUDE, self.LATITUDE)         # salinité absolue (g/kg)

        return gsw.sound_speed_t_exact(SA, t, p)
