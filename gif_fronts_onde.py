"""
Génère un GIF animé des fronts d'onde (colorés par l'amplitude).

Utilisation en ligne de commande :
    python gif_fronts_onde.py data/data20 --images 60 --fps 12 --sortie fronts.gif

Ou depuis ton code :
    from gif_fronts_onde import gif_fronts_onde
    gif_fronts_onde(X, Y, Z, Temps, A, fichier="fronts.gif")

Dépendances : numpy, scipy, matplotlib, pillow, tqdm
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # pas de fenêtre : rendu direct en fichier
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from scipy.spatial import ConvexHull, Delaunay
from tqdm import tqdm


# ----------------------------------------------------------------------------
# Lecture (même format que ta fonction `lecture`)
# ----------------------------------------------------------------------------
def lire_rayons(fichier, pas_lecture=1):
    X, Y, Z, Temps, A = [], [], [], [], []
    with open(fichier, "r") as f:
        for ligne in f:
            points = ligne.split(";")[:-1]
            if not points:
                continue
            vals = np.array([list(map(float, p.split(" ")[:5]))
                             for p in points[::pas_lecture]])
            X.append(vals[:, 0]); Y.append(vals[:, 1]); Z.append(vals[:, 2])
            Temps.append(vals[:, 3]); A.append(vals[:, 4])
    return X, Y, Z, Temps, A


# ----------------------------------------------------------------------------
# Connectivité entre rayons voisins (calculée une seule fois)
# ----------------------------------------------------------------------------
def _base_orthonormee(w):
    a = np.array([1.0, 0, 0]) if abs(w[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(w, a); u /= np.linalg.norm(u)
    return u, np.cross(w, u)


def triangulation_rayons(X, Y, Z):
    P0 = np.array([[x[0], y[0], z[0]] for x, y, z in zip(X, Y, Z)], float)
    D = np.zeros_like(P0)
    for r, (x, y, z) in enumerate(zip(X, Y, Z)):
        d = np.column_stack([x, y, z]).astype(float) - P0[r]
        n = np.linalg.norm(d, axis=1)
        k = np.argmax(n > 1e-12)
        if n[k] > 1e-12:
            D[r] = d[k] / n[k]

    m = D.mean(axis=0)
    norme = np.linalg.norm(m)
    if norme < 0.3:                                    # émission isotrope
        return ConvexHull(D).simplices
    w = m / norme
    u, v = _base_orthonormee(w)
    if np.ptp(D @ u) + np.ptp(D @ v) > 1e-6:           # source ponctuelle en cône
        uv = np.column_stack([D @ u, D @ v]) / (1 + D @ w)[:, None]
    else:                                              # rayons parallèles
        uv = np.column_stack([P0 @ u, P0 @ v])
    return Delaunay(uv).simplices


# ----------------------------------------------------------------------------
# Front à l'instant t
# ----------------------------------------------------------------------------
def front_d_onde_amplitude(X, Y, Z, A, Temps, t):
    """Positions (N,3) et amplitudes (N,) à l'instant t.
    NaN si le rayon n'existe pas à t ; -1 si un échantillon voisin vaut -1."""
    n = len(Temps)
    P = np.full((n, 3), np.nan)
    amp = np.full(n, np.nan)
    for r, T in enumerate(Temps):
        T = np.asarray(T, dtype=float)
        if len(T) < 2 or not (T[0] <= t <= T[-1]):
            continue
        k = int(np.clip(np.searchsorted(T, t), 1, len(T) - 1))
        k0 = k - 1
        dt = T[k] - T[k0]
        s = (t - T[k0]) / dt if dt > 0 else 0.0
        for c, V in enumerate((X[r], Y[r], Z[r])):
            P[r, c] = (1 - s) * V[k0] + s * V[k]
        if A is None:
            continue
        a0, a1 = float(A[r][k0]), float(A[r][k])
        if a0 == -1 or a1 == -1:
            amp[r] = -1
        elif np.isfinite(a0) and np.isfinite(a1):
            amp[r] = (1 - s) * a0 + s * a1
    return P, amp


def _triangles_front(P, tri, coupe_arete):
    ok = np.all(np.isfinite(P[tri]).reshape(len(tri), -1), axis=1)
    T = tri[ok]
    if len(T) == 0:
        return T
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    aretes = np.column_stack([np.linalg.norm(a - b, axis=1),
                              np.linalg.norm(b - c, axis=1),
                              np.linalg.norm(c - a, axis=1)])
    return T[aretes.max(axis=1) <= coupe_arete * np.median(aretes)]


# ----------------------------------------------------------------------------
# GIF
# ----------------------------------------------------------------------------
def gif_fronts_onde(X, Y, Z, Temps, A=None, fichier="fronts_onde.gif",
                    nb_images=60, fps=12, pas_rayon=1, coupe_arete=4.0,
                    trainee=4, rotation=30.0, elev=25, azim0=-30,
                    aspect_reel=False, colormap="hot", couleur_moins1="cyan",
                    taille=(9, 7), dpi=100):
    """
    A            : amplitudes (même forme que X) ; None -> couleur unique
    nb_images    : nombre d'images du GIF
    fps          : images par seconde
    pas_rayon    : on dessine 1 rayon sur pas_rayon en arrière-plan
    coupe_arete  : retire les triangles trop étirés (caustiques, zones d'ombre)
    trainee      : nombre de fronts précédents laissés en transparence
    rotation     : rotation totale de la caméra (degrés) sur l'animation
    aspect_reel  : True -> proportions réelles des axes
    """
    # --- bornes de couleur (mêmes règles que tes fonctions)
    cmap = plt.get_cmap(colormap)
    if A is not None:
        allA = np.concatenate([np.asarray(a, float) for a in A])
        val = allA[(allA != -1) & np.isfinite(allA)]
        c_min = float(val.min()) if len(val) else 0.0
        c_max = float(val.max()) if len(val) and val.max() < 500 else 200.0
    else:
        c_min, c_max = 0.0, 1.0
    norm = colors.Normalize(c_min, c_max)
    rgba_moins1 = colors.to_rgba(couleur_moins1)

    tri = triangulation_rayons(X, Y, Z)
    t_min = min(T[0] for T in Temps)
    t_max = max(T[-1] for T in Temps)
    temps = np.linspace(t_min, t_max, nb_images + 2)[1:-1]

    # --- pré-calcul de tous les fronts (positions + couleurs des triangles)
    fronts = []
    for t in tqdm(temps, desc="Calcul des fronts"):
        P, amp = front_d_onde_amplitude(X, Y, Z, A, Temps, t)
        T = _triangles_front(P, tri, coupe_arete)
        if len(T) == 0:
            fronts.append((t, None, None))
            continue
        polys = P[T]                                         # (n_tri, 3, 3)
        if A is None:
            fc = np.tile(colors.to_rgba("tab:blue"), (len(T), 1))
        else:
            aT = amp[T]
            moyenne = np.nanmean(np.where(aT == -1, np.nan, aT), axis=1)
            fc = cmap(norm(np.nan_to_num(moyenne, nan=c_min)))
            fc[np.any(aT == -1, axis=1)] = rgba_moins1
            fc[np.all(np.isnan(aT), axis=1)] = colors.to_rgba("lightgrey")
        fronts.append((t, polys, fc))

    # --- figure
    fig = plt.figure(figsize=taille, dpi=dpi)
    ax = fig.add_subplot(projection="3d")

    xs = np.concatenate([np.asarray(x, float) for x in X])
    ys = np.concatenate([np.asarray(y, float) for y in Y])
    zs = np.concatenate([np.asarray(z, float) for z in Z])
    ax.set_xlim(np.nanmin(xs), np.nanmax(xs))
    ax.set_ylim(np.nanmin(ys), np.nanmax(ys))
    ax.set_zlim(np.nanmin(zs), np.nanmax(zs))
    if aspect_reel:
        ax.set_box_aspect((np.ptp(xs), np.ptp(ys), np.ptp(zs)))
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")

    # rayons en fond (une seule collection)
    segs = [np.column_stack([X[i], Y[i], Z[i]]) for i in range(0, len(X), pas_rayon)]
    ax.add_collection3d(Line3DCollection(segs, colors=(0, 0, 0, 0.12), linewidths=0.4))

    if A is not None:
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.08)
        cb.set_label("Amplitude")
        ax.scatter([], [], [], marker="s", color=couleur_moins1, label="Amplitude = -1")
        ax.legend(loc="upper left")

    titre = ax.set_title("")
    collections = []

    def image(k):
        for c in collections:
            c.remove()
        collections.clear()

        # traînée : fronts précédents de plus en plus transparents
        for j in range(max(0, k - trainee), k + 1):
            t, polys, fc = fronts[j]
            if polys is None:
                continue
            alpha = 0.9 if j == k else 0.25 * (1 - (k - j) / (trainee + 1))
            fcj = fc.copy(); fcj[:, 3] = alpha
            coll = Poly3DCollection(polys, facecolors=fcj, edgecolors="none")
            ax.add_collection3d(coll)
            collections.append(coll)

        titre.set_text(f"Front d'onde — t = {fronts[k][0]:.4g}")
        ax.view_init(elev=elev, azim=azim0 + rotation * k / max(nb_images - 1, 1))
        return collections

    anim = FuncAnimation(fig, image, frames=len(fronts), blit=False)
    with tqdm(total=len(fronts), desc="Rendu du GIF") as barre:
        anim.save(fichier, writer=PillowWriter(fps=fps), dpi=dpi,
                  progress_callback=lambda i, n: barre.update(1))
    plt.close(fig)
    print(f"GIF enregistré : {fichier}")
    return fichier


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="GIF animé des fronts d'onde")
    p.add_argument("fichier", help="fichier de rayons (format de `lecture`)")
    p.add_argument("--sortie", default="fronts_onde.gif")
    p.add_argument("--images", type=int, default=60)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--pas-lecture", type=int, default=1)
    p.add_argument("--pas-rayon", type=int, default=5)
    p.add_argument("--trainee", type=int, default=4)
    p.add_argument("--rotation", type=float, default=30.0)
    p.add_argument("--coupe-arete", type=float, default=4.0)
    p.add_argument("--aspect-reel", action="store_true")
    args = p.parse_args()

    X, Y, Z, Temps, A = lire_rayons(args.fichier, args.pas_lecture)
    gif_fronts_onde(X, Y, Z, Temps, A, fichier=args.sortie,
                    nb_images=args.images, fps=args.fps,
                    pas_rayon=args.pas_rayon, trainee=args.trainee,
                    rotation=args.rotation, coupe_arete=args.coupe_arete,
                    aspect_reel=args.aspect_reel)