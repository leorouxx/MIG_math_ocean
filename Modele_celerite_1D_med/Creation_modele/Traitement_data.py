from pathlib import Path
import numpy as np
import pandas as pd

# --- Paramètres à régler ---
Z_SEUIL = 2500.0
TEMPS_MAX_PROFONDEUR = [13000, 40000]
NB_PTS = 7
NB_POINTS_PROFOND = 25

COLONNES_SORTIE = [
    "timestamp",
    "temperature",
    "conductivity",
    "pressure",
    "depth",
    "sound_velocity",
    "density",
    "longitude",
    "latitude",
]
chemin1 = '/home/mig26/MIG_OCEAN_2026_ifremer_ulyx_data/mig_ocean_plongees_ulyx/Sensors_ctd/sensors_ctd_data_DEMO-ULYX_2024_PL03.csv'
chemin2 = '/home/mig26/MIG_OCEAN_2026_ifremer_ulyx_data/mig_ocean_plongees_ulyx/Sensors_final/sensors_ctd_data_DEMO-ULYX_2024_PL03.csv'

def _extraire_temps_relatif_sec(df: pd.DataFrame, time_col: str) -> np.ndarray:
    """Retourne le temps écoulé depuis le début de la série (t - t0) en secondes."""
    s = df[time_col]

    if (
        pd.api.types.is_timedelta64_dtype(s)
        or pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
    ):
        try:
            td = pd.to_timedelta(s)
            return (td - td.iloc[0]).dt.total_seconds().to_numpy(dtype=float)
        except (ValueError, TypeError):
            pass

        dt = pd.to_datetime(s, format="mixed")
        return (dt - dt.iloc[0]).dt.total_seconds().to_numpy(dtype=float)

    if pd.api.types.is_datetime64_any_dtype(s):
        dt = pd.to_datetime(s)
        return (dt - dt.iloc[0]).dt.total_seconds().to_numpy(dtype=float)

    t = s.to_numpy(dtype=float)
    return t - t[0]


def _temps_relatifs_vers_indices(
    t_rel: np.ndarray,
    target_times: list[float] | None,
) -> list[int]:
    """Convertit une liste de temps relatifs (t - t0, en secondes) vers les indices
    positionnels les plus proches dans `t_rel`.
    """
    if not target_times or len(t_rel) == 0:
        return []
    indices: list[int] = []
    for dt_target in target_times:
        idx = int(np.argmin(np.abs(t_rel - float(dt_target))))
        indices.append(idx)
    return sorted(set(indices))


def _separer_segments_descente_remontee(
    df: pd.DataFrame,
    max_idx_sorted: list[int],
    min_idx_sorted: list[int],
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Découpe le DataFrame en segments alternés de descente et de remontée."""
    n = len(df)
    segments_descente: list[pd.DataFrame] = []
    segments_remontee: list[pd.DataFrame] = []

    start_descent = 0
    for i, idx_max in enumerate(max_idx_sorted):
        if idx_max > start_descent:
            segments_descente.append(df.iloc[start_descent : idx_max + 1])

        next_max = max_idx_sorted[i + 1] if i + 1 < len(max_idx_sorted) else n
        mins_after = [m for m in min_idx_sorted if idx_max < m < next_max]
        if mins_after:
            end_ascent = mins_after[0] + 1
            start_descent = mins_after[0]
        else:
            end_ascent = next_max
            start_descent = next_max

        if end_ascent > idx_max:
            segments_remontee.append(df.iloc[idx_max:end_ascent])

    return segments_descente, segments_remontee


def _agreger_colonne_sur_groupe(serie: pd.Series, groupes: np.ndarray) -> np.ndarray:
    """Agrège une série par `groupes` : moyenne numérique si possible, sinon première valeur."""
    if pd.api.types.is_numeric_dtype(serie):
        return serie.groupby(groupes).mean().to_numpy(dtype=float)
    return serie.groupby(groupes).first().to_numpy()


def _paliers_profondeur_par_nb_points(
    segments: list[pd.DataFrame],
    depth_col: str,
    var_cols: list[str],
    aux_cols: list[str],
    nb_pts: int,
    z_seuil: float,
    garder_reste: bool = False,
) -> pd.DataFrame:
    """Filtre les points avec `depth <= z_seuil`, les trie par profondeur croissante,
    puis les regroupe en paliers consécutifs de `nb_pts` points.
    """
    if nb_pts < 1:
        raise ValueError("nb_pts doit être supérieur ou égal à 1.")
    cols_sortie = ["depth_moy", "nb_pts_effectif", *var_cols, *aux_cols]
    if not segments:
        return pd.DataFrame(columns=cols_sortie)

    sub = pd.concat(segments, ignore_index=True).dropna(subset=[depth_col])
    sub = sub[sub[depth_col] <= z_seuil]
    sub = sub.sort_values(depth_col, kind="mergesort").reset_index(drop=True)

    n_total = len(sub)
    if n_total == 0:
        return pd.DataFrame(columns=cols_sortie)

    n_paliers_complets = n_total // nb_pts
    n_utilises = n_total if garder_reste else n_paliers_complets * nb_pts
    if n_utilises == 0:
        return pd.DataFrame(columns=cols_sortie)

    sub_trim = sub.iloc[:n_utilises].copy()
    palier_id = np.arange(n_utilises) // nb_pts

    out = pd.DataFrame(
        {
            "depth_moy": sub_trim.groupby(palier_id)[depth_col].mean().to_numpy(dtype=float),
            "nb_pts_effectif": sub_trim.groupby(palier_id)[depth_col].count().to_numpy(dtype=int),
        }
    )
    for col in var_cols:
        out[col] = sub_trim.groupby(palier_id)[col].mean().to_numpy(dtype=float)
    for col in aux_cols:
        if col in sub_trim.columns and col not in out.columns:
            out[col] = _agreger_colonne_sur_groupe(sub_trim[col], palier_id)

    return out


def _interpoler_sur_grille(
    df_palier: pd.DataFrame,
    z_grid: np.ndarray,
    var_cols: list[str],
    aux_num_cols: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Interpole linéairement les variables numériques d'une branche sur une grille `z_grid`."""
    cols_a_interpoler = list(var_cols) + [c for c in (aux_num_cols or []) if c not in var_cols]
    res: dict[str, np.ndarray] = {}
    if df_palier.empty or len(z_grid) == 0:
        for col in cols_a_interpoler:
            res[col] = np.full(len(z_grid), np.nan, dtype=float)
        return res

    z_src = df_palier["depth_moy"].to_numpy(dtype=float)
    z_src, unique_idx = np.unique(z_src, return_index=True)

    for col in cols_a_interpoler:
        if col not in df_palier.columns:
            res[col] = np.full(len(z_grid), np.nan, dtype=float)
            continue
        y_src = df_palier[col].to_numpy(dtype=float)[unique_idx]
        valid = np.isfinite(z_src) & np.isfinite(y_src)
        if np.sum(valid) < 2:
            res[col] = np.full(len(z_grid), np.nan, dtype=float)
            continue
        res[col] = np.interp(z_grid, z_src[valid], y_src[valid], left=np.nan, right=np.nan)

    return res


def _moyennage_temporel_zone_profonde(
    df: pd.DataFrame,
    t_rel: np.ndarray,
    depth_col: str,
    var_cols: list[str],
    aux_cols: list[str],
    nb_points_profond: int,
    z_seuil: float,
    garder_reste: bool = False,
) -> pd.DataFrame:
    """Pour les points de profondeur strictement supérieure à `z_seuil`, regroupe
    chronologiquement par blocs de `nb_points_profond` points et moyenne les variables.
    """
    if nb_points_profond < 1:
        raise ValueError("nb_points_profond doit être supérieur ou égal à 1.")

    work = df.copy()
    work["_t_rel_sec"] = t_rel
    work = work.dropna(subset=[depth_col])
    work = work[work[depth_col] > z_seuil].sort_values("_t_rel_sec", kind="mergesort").reset_index(drop=True)

    n_total = len(work)
    if n_total == 0:
        return pd.DataFrame()

    n_blocs_complets = n_total // nb_points_profond
    n_utilises = n_total if garder_reste else n_blocs_complets * nb_points_profond
    if n_utilises == 0:
        return pd.DataFrame()

    sub = work.iloc[:n_utilises].copy()
    bloc_id = np.arange(n_utilises) // nb_points_profond

    data: dict[str, np.ndarray] = {
        "t_rel_moy": sub.groupby(bloc_id)["_t_rel_sec"].mean().to_numpy(dtype=float),
        depth_col: sub.groupby(bloc_id)[depth_col].mean().to_numpy(dtype=float),
    }

    for col in var_cols:
        data[col] = sub.groupby(bloc_id)[col].mean().to_numpy(dtype=float)

    for col in aux_cols:
        if col in sub.columns and col not in data:
            data[col] = _agreger_colonne_sur_groupe(sub[col], bloc_id)

    return pd.DataFrame(data)


def _formater_colonnes_sortie(
    df_part: pd.DataFrame,
    colonnes_sortie: list[str] = COLONNES_SORTIE,
) -> pd.DataFrame:
    """Aligne un DataFrame sur la liste exacte des colonnes demandées pour l'export CSV."""
    if df_part.empty:
        return pd.DataFrame(columns=colonnes_sortie)

    out = pd.DataFrame(index=df_part.index)
    for col in colonnes_sortie:
        if col in df_part.columns:
            out[col] = df_part[col]
        else:
            out[col] = np.nan
    return out[colonnes_sortie]


def moyenne_hybride_seuil(
    df: pd.DataFrame,
    max_times: list[float],
    z_seuil: float,
    nb_pts: int,
    nb_points_profond: int,
    var_cols: list[str] | None = None,
    depth_col: str = "depth",
    temp_col: str = "temperature",
    time_col: str = "time",
    min_times: list[float] | None = None,
    garder_reste: bool = False,
    colonnes_sortie: list[str] = COLONNES_SORTIE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Combine :
    - pour `depth <= z_seuil` : moyennage par paliers de `nb_pts` points ;
    - pour `depth > z_seuil` : moyennage temporel par blocs de `nb_points_profond` points.
    """
    n = len(df)
    if n == 0:
        raise ValueError("Le DataFrame est vide.")
    if not max_times:
        raise ValueError("La liste max_times ne peut pas être vide.")

    colonnes_cibles = list(var_cols) if var_cols is not None else [temp_col]
    colonnes_absentes = [c for c in colonnes_cibles if c not in df.columns]
    if colonnes_absentes:
        raise KeyError(
            f"Colonnes absentes du DataFrame : {colonnes_absentes}. "
            f"Colonnes disponibles : {list(df.columns)}"
        )

    aux_cols = [c for c in colonnes_sortie if c in df.columns and c != depth_col and c not in colonnes_cibles]
    aux_num_cols = [c for c in aux_cols if pd.api.types.is_numeric_dtype(df[c])]

    t_rel = _extraire_temps_relatif_sec(df, time_col)
    max_idx_sorted = _temps_relatifs_vers_indices(t_rel, max_times)
    min_idx_sorted = _temps_relatifs_vers_indices(t_rel, min_times)
    if not max_idx_sorted:
        raise ValueError("Aucun instant de maximum de profondeur valide.")

    segments_descente, segments_remontee = _separer_segments_descente_remontee(
        df, max_idx_sorted, min_idx_sorted
    )
    paliers_desc = _paliers_profondeur_par_nb_points(
        segments_descente,
        depth_col,
        colonnes_cibles,
        aux_cols=aux_cols,
        nb_pts=nb_pts,
        z_seuil=z_seuil,
        garder_reste=garder_reste,
    )
    paliers_rem = _paliers_profondeur_par_nb_points(
        segments_remontee,
        depth_col,
        colonnes_cibles,
        aux_cols=aux_cols,
        nb_pts=nb_pts,
        z_seuil=z_seuil,
        garder_reste=garder_reste,
    )

    z_desc = paliers_desc["depth_moy"].to_numpy(dtype=float) if not paliers_desc.empty else np.array([])
    z_rem = paliers_rem["depth_moy"].to_numpy(dtype=float) if not paliers_rem.empty else np.array([])
    z_ref = np.sort(np.unique(np.concatenate([z_desc, z_rem])))
    z_ref = z_ref[np.isfinite(z_ref) & (z_ref <= z_seuil)]

    if len(z_ref) > 0:
        interp_desc = _interpoler_sur_grille(paliers_desc, z_ref, colonnes_cibles, aux_num_cols=aux_num_cols)
        interp_rem = _interpoler_sur_grille(paliers_rem, z_ref, colonnes_cibles, aux_num_cols=aux_num_cols)
        data_peu: dict[str, np.ndarray] = {depth_col: z_ref}
        for col in colonnes_cibles:
            data_peu[col] = np.nanmean(np.vstack([interp_desc[col], interp_rem[col]]), axis=0)
        for col in aux_num_cols:
            data_peu[col] = np.nanmean(np.vstack([interp_desc[col], interp_rem[col]]), axis=0)
        df_peu_profond = _formater_colonnes_sortie(pd.DataFrame(data_peu), colonnes_sortie)
    else:
        df_peu_profond = pd.DataFrame(columns=colonnes_sortie)

    prof_raw = _moyennage_temporel_zone_profonde(
        df=df,
        t_rel=t_rel,
        depth_col=depth_col,
        var_cols=colonnes_cibles,
        aux_cols=aux_cols,
        nb_points_profond=nb_points_profond,
        z_seuil=z_seuil,
        garder_reste=garder_reste,
    )
    df_profond = _formater_colonnes_sortie(prof_raw, colonnes_sortie)

    df_combine = pd.concat([df_peu_profond, df_profond], ignore_index=True)[colonnes_sortie]
    paliers_desc_rem = pd.concat(
        [paliers_desc.assign(branche="descente"), paliers_rem.assign(branche="remontee")],
        ignore_index=True,
    )
    return df_combine, df_peu_profond, df_profond, paliers_desc_rem


def exporter_profil_csv(
    df_combine: pd.DataFrame,
    chemin_csv: str | Path,
    colonnes_sortie: list[str] = COLONNES_SORTIE,
) -> Path:
    """Exporte le DataFrame combiné avec exactement les colonnes demandées vers un CSV."""
    out_path = Path(chemin_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_export = _formater_colonnes_sortie(df_combine, colonnes_sortie)
    df_export.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    chemin_entree = Path(
        chemin1
    )
    df_plongee = pd.read_csv(chemin_entree)

    col_temps = "time"
    col_profondeur = "depth"
    col_temp = "temperature"
    col_cond = "conductivity"
    col_cel = "sound_velocity" if "sound_velocity" in df_plongee.columns else "sound_speed"

    variables_a_corriger = [
        c for c in [col_temp, col_cond, col_cel] if c in df_plongee.columns
    ]

    df_combine, _, _, _ = moyenne_hybride_seuil(
        df=df_plongee,
        max_times=TEMPS_MAX_PROFONDEUR,
        z_seuil=Z_SEUIL,
        nb_pts=NB_PTS,
        nb_points_profond=NB_POINTS_PROFOND,
        var_cols=variables_a_corriger,
        depth_col=col_profondeur,
        temp_col=col_temp,
        time_col=col_temps,
        garder_reste=False,
        colonnes_sortie=COLONNES_SORTIE,
    )

    

    exporter_profil_csv(df_combine, chemin2, colonnes_sortie=COLONNES_SORTIE)
    print(f"CSV exporté vers : {chemin2}")



    print(df_combine.iloc[1300:1320])
    import matplotlib.pyplot as plt

    plt.scatter(df_combine[df_combine["depth"]>30]["depth"], df_combine[df_combine["depth"]>30]["temperature"], s=0.8)
    plt.show()