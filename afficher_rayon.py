import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from tqdm import tqdm

def afficher_amplitude_dB(A, sigma):
    """Trace l'amplitude en décibels en fonction de sigma en échelle logarithmique."""
    plt.figure(figsize=(10, 5))

    for i in range(len(A)):
        A_ray = np.asarray(A[i], dtype=float)
        sigma_ray = np.asarray(sigma[i], dtype=float)

        # Conversion en décibels (référence = amplitude initiale du rayon ou 1.0)
        # Filtrage des valeurs valides et sigma > 0 (indispensable pour l'axe log)
        mask = (sigma_ray > 0) & np.isfinite(sigma_ray) & np.isfinite(A_ray)
        
        plt.semilogx(sigma_ray[mask], A_ray[mask], linewidth=1.8, label=f"Rayon {i+1}")

    plt.xlabel(r"Distance $\sigma$ (échelle log)")
    plt.ylabel("Amplitude (dB)")
    plt.title(r"Évolution de l'amplitude en décibels en fonction de $\log(\sigma)$")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

# X = (nb_rayon, nb_point)
def afficher_rayons_with_BCR(X,Y,Z, T, E1, E2):
    fig = go.Figure()

    # Storage for vector coordinates
    vectors = {
        'T': {'x': [], 'y': [], 'z': []},
        'E1': {'x': [], 'y': [], 'z': []},
        'E2': {'x': [], 'y': [], 'z': []}
    }


    def normalize_vectors(V):
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        return V / np.maximum(norms, 1e-12)


    def add_vectors(storage, X, Y, Z, V, length=5):

        for j in range(len(X)):

            x, y, z = X[j], Y[j], Z[j]

            u, v, w = V[j] * length

            storage['x'].extend([x, x + u, None])
            storage['y'].extend([y, y + v, None])
            storage['z'].extend([z, z + w, None])


    for i in tqdm(range(len(X))):
        # Positions
        X_ray = X[i]
        Y_ray = Y[i]
        Z_ray = Z[i]

        # Plot points
        fig.add_trace(go.Scatter3d(
            x=X_ray,
            y=Y_ray,
            z=Z_ray,
            mode='markers',
            marker=dict(size=2, color='black'),
            showlegend=False
        ))

        # Add vectors at EVERY point
        add_vectors(vectors['T'] , X_ray, Y_ray, Z_ray, normalize_vectors(T[i]))
        add_vectors(vectors['E1'], X_ray, Y_ray, Z_ray, normalize_vectors(E1[i]))
        add_vectors(vectors['E2'], X_ray, Y_ray, Z_ray, normalize_vectors(E2[i]))


    # Plot the three complete vector fields
    for name, color in [('T', 'red'), ('E1', 'blue'), ('E2', 'green')]:

        fig.add_trace(go.Scatter3d(
            x=vectors[name]['x'],
            y=vectors[name]['y'],
            z=vectors[name]['z'],
            mode='lines',
            line=dict(color=color, width=1),
            showlegend=False
        ))


    # Layout
    fig.update_layout(
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data',                  #!
            aspectratio=dict(x=1, y=1, z=1)
        )
    )

    fig.show()



def afficher_rayons(X, Y, Z, A):
    fig = go.Figure()

    XX = []
    YY = []
    ZZ = []
    AA = []

    for i in tqdm(range(len(X))):
        X_ray = np.asarray(X[i], dtype=float)
        Y_ray = np.asarray(Y[i], dtype=float)
        Z_ray = np.asarray(Z[i], dtype=float)
        A_ray = np.asarray(A[i], dtype=float)

        X_ray = X_ray[Z_ray > -180]
        Y_ray = Y_ray[Z_ray > -180]
        A_ray = A_ray[Z_ray > -180]
        Z_ray = Z_ray[Z_ray > -180]


        XX.append(X_ray)
        YY.append(Y_ray)
        ZZ.append(Z_ray)
        AA.append(A_ray)


    # Calcul des bornes globales UNIQUEMENT sur les amplitudes valides (A != -1)
    all_A = np.concatenate([np.asarray(a, dtype=float) for a in AA])
    valid_global = all_A[(all_A != -1) & np.isfinite(all_A)]
    c_min = float(np.min(valid_global)) if len(valid_global) > 0 else 0.0
    c_max = float(np.max(valid_global)) if len(valid_global) > 0 and np.max(valid_global)< 500 else 200.0

    for i in tqdm(range(len(XX))):
        X_ray = np.asarray(XX[i], dtype=float)
        Y_ray = np.asarray(YY[i], dtype=float)
        Z_ray = np.asarray(ZZ[i], dtype=float)
        A_ray = np.asarray(AA[i], dtype=float)

        print(X_ray.shape, Y_ray.shape, Z_ray.shape, A_ray.shape)


        # Masques : points normaux vs points où amplitude == -1
        mask_valide = (A_ray != -1) & np.isfinite(A_ray)
        mask_moins1 = (A_ray == -1)

        # 1. Tracé des points normaux (palette 'Hot')
        if np.any(mask_valide):
            fig.add_trace(go.Scatter3d(
                x=X_ray[mask_valide],
                y=Y_ray[mask_valide],
                z=Z_ray[mask_valide],
                mode='markers',
                marker=dict(
                    size=1,
                    color=A_ray[mask_valide],
                    colorscale='Hot',
                    cmin=c_min,
                    cmax=c_max,
                    colorbar=dict(title="Amplitude") if i == 0 else None,
                    showscale=(i == 0)
                ),
                showlegend=False
            ))

        #2. Tracé des points où A == -1 dans une couleur franche (ex: cyan ou bleu)
        if np.any(mask_moins1):
            fig.add_trace(go.Scatter3d(
                x=X_ray[mask_moins1],
                y=Y_ray[mask_moins1],
                z=Z_ray[mask_moins1],
                mode='markers',
                name="Amplitude = -1",
                marker=dict(
                    size=1,              # Légèrement plus gros pour bien les repérer
                    color='cyan'         # Couleur bien contrastée avec 'Hot' (noir/rouge/jaune)
                ),
                showlegend=(i == 0)      # Une seule entrée dans la légende
            ))

    fig.update_layout(
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='manual',
            aspectratio=dict(x=1, y=1, z=1)
        )
    )

    fig.show()


def lecture_bcr(file, pas_lecture = 1):
    with open(file, "r") as data:
        X = []
        Y = [] 
        Z = []
        Temps = [] 
        T = []
        E1 = [] 
        E2 = [] 
        for line in data.readlines():
            points = line.split(";")[:-1] 
            X_ray = []
            Y_ray = []
            Z_ray = []
            Temps_ray = []
            T_ray  = []
            E1_ray = [] 
            E2_ray = []
            
            for i in range(0, len(points), pas_lecture):
                x, y, z, temps, t, e1, e2 = points[i].split(" ")
                X_ray.append(float(x))
                Y_ray.append(float(y))
                Z_ray.append(float(z))
                Temps_ray.append(float(temps))
                T_ray.append(np.array(list(map(float, t.split(",")))))
                E1_ray.append(np.array(list(map(float, e1.split(",")))))
                E2_ray.append(np.array(list(map(float, e2.split(",")))))

            
            X.append(X_ray)
            Y.append(Y_ray)
            Z.append(Z_ray)
            Temps.append(Temps_ray)
            T.append(T_ray)
            E1.append(E1_ray)
            E2.append(E2_ray)

    #print(len(X), len(Y), len(Z), len(E1), len(E2), len(T))
    #print(Z[0][-1])
    afficher_rayons_with_BCR(X,Y,Z, T, E1, E2)

def compiler_fichiers(nb_fichiers):
    with open("data/data_tot", 'w') as output:
        for i in range(nb_fichiers):
            with open(f'data/data{i}', 'r') as input:
                for l in input.readlines():
                    output.write(l)



def tracer_profondeur(Z,T):
    plt.figure(figsize=(10, 5))

    for i in range(len(Z)):
        Z_ray = np.asarray(Z[i], dtype=float)
        T_ray = np.asarray(T[i], dtype=float)

        # Conversion en décibels (référence = amplitude initiale du rayon ou 1.0)
        # Filtrage des valeurs valides et sigma > 0 (indispensable pour l'axe log)
        
        plt.plot(T_ray, Z_ray, linewidth=1.8, label=f"Rayon {i+1}")

    plt.xlabel(r"Temps")
    plt.ylabel("Profondeur")
    plt.title(r"Profondeur du rayon en fonction du temps")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

def rayon_2D(T,Z):
    plt.figure(figsize=(10, 5))

    for i in range(len(Z)):
        Z_ray = np.asarray(Z[i], dtype=float)
        T_ray = np.asarray(T[i], dtype=float)

        # Conversion en décibels (référence = amplitude initiale du rayon ou 1.0)
        # Filtrage des valeurs valides et sigma > 0 (indispensable pour l'axe log)
        
        plt.plot(T_ray, Z_ray, linewidth=1.8, label=f"Rayon {i+1}")

    plt.xlabel(r"x")
    plt.ylabel("Profondeur")
    plt.title(r"Profondeur du rayon en fonction du x")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

def amplitude_A_X(A,X):
    
    plt.figure(figsize=(10, 5))

    for i in range(len(A)):
        print(f"Amplitude final du rayon {i}: {A[i][-1]} avec comme x {X[i][-1]}")

        # Conversion en décibels (référence = amplitude initiale du rayon ou 1.0)
        # Filtrage des valeurs valides et sigma > 0 (indispensable pour l'axe log)
        
        plt.scatter(X[i][-1], A[i][-1], linewidth=1.8, label=f"Rayon {i+1}")

    plt.xlabel(r"x (m)")
    plt.ylabel("Amplitude")
    plt.title(r"Amplitude du rayon en fonction de x")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

def temps_en_fct_de_X(T, X, A):
    plt.figure(figsize=(10, 5))

    x_valides, t_valides = [], []
    x_caustiques, t_caustiques = [], []

    for i in range(len(T)):
        A_ray = np.asarray(A[i], dtype=float)
        X_ray = np.asarray(X[i], dtype=float)
        T_ray = np.asarray(T[i], dtype=float)

        # Un rayon est considéré "non valide" (caustique) s'il contient au moins un -1 ou un NaN/Inf
        a_caustique = np.any((A_ray == -1) | ~np.isfinite(A_ray))

        if a_caustique:
            x_caustiques.append(X_ray[-1])
            t_caustiques.append(T_ray[-1])
        else:
            x_valides.append(X_ray[-1])
            t_valides.append(T_ray[-1])

    # Tracé des rayons valides (ex: en bleu)
    plt.scatter(
        x_valides,
        t_valides,
        color="tab:blue",
        label="Valide (pas de caustique)",
        zorder=3,
    )

    # Tracé des rayons avec caustique / valeur non valide (ex: en rouge, croix)
    plt.scatter(
        x_caustiques,
        t_caustiques,
        color="tab:red",
        marker="x",
        s=60,
        label="Non valide (caustique / A = -1)",
        zorder=4,
    )

    plt.xlabel(r"$x$ (m)")
    plt.ylabel("Temps (s)")
    plt.title("Temps de parcours final en fonction de $x$")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

def trouver_Caustique(X, A):
    plt.figure(figsize=(10, 5))

    for i in range(len(A)):

        # Conversion en décibels (référence = amplitude initiale du rayon ou 1.0)
        # Filtrage des valeurs valides et sigma > 0 (indispensable pour l'axe log)            
        plt.scatter(X[i][-1], T[i][-1], linewidth=1.8, label=f"Rayon {i+1}")

    plt.xlabel(r"x (m)")
    plt.ylabel("Temps (s)")
    plt.title(r"Temps de parcours rayon en fonction de x")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

def repliment_evidence(T, Z, A, X):
    plt.figure(figsize=(10, 5))

    x_valides, t_valides = [], []
    x_caustiques, t_caustiques = [], []

    for i in range(len(Z)):
        X_ray = np.asarray(X[i], dtype=float)
        Z_ray = np.asarray(Z[i], dtype=float)
        T_ray = np.asarray(T[i], dtype=float)
        A_ray = np.asarray(A[i], dtype=float)

        mask = X_ray >= 1700
        mask_2 = mask & (Z_ray <= -128) & (Z_ray >= -129)

        if np.any(mask_2):
            # Vérifie si le rayon a rencontré une caustique (A == -1 ou non fini)
            a_caustique = np.any((A_ray == -1) | ~np.isfinite(A_ray))

            if a_caustique:
                x_caustiques.extend(X_ray[mask_2])
                t_caustiques.extend(T_ray[mask_2])
            else:
                x_valides.extend(X_ray[mask_2])
                t_valides.extend(T_ray[mask_2])

    # Tracé des points valides (sans caustique)
    plt.scatter(
        x_valides,
        t_valides,
        color="tab:blue",
        label="Valide (pas de caustique)",
        zorder=3,
    )

    # Tracé des points issus d'un rayon avec caustique
    plt.scatter(
        x_caustiques,
        t_caustiques,
        color="tab:red",
        marker="x",
        s=60,
        label="Caustique (A = -1)",
        zorder=4,
    )

    plt.xlabel(r"$x$ (m)")
    plt.ylabel("Temps (s)")
    plt.title(
        r"Temps de parcours en fonction de $x$ (pour $x \geq 1700$ et $-129 \leq z \leq -128$)"
    )
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()








import numpy as np
import plotly.graph_objects as go
from scipy.spatial import ConvexHull, Delaunay


# ----------------------------------------------------------------------------
# Front d'onde à l'instant t (interpolé le long de chaque rayon)
# ----------------------------------------------------------------------------
def front_d_onde(X, Y, Z, Temps, t):
    """Position de chaque rayon à l'instant t (interpolation linéaire).
    Les rayons qui n'existent pas à l'instant t valent NaN."""
    P = np.full((len(Temps), 3), np.nan)
    for r, T in enumerate(Temps):
        T = np.asarray(T, dtype=float)
        if len(T) and T[0] <= t <= T[-1]:
            P[r] = (np.interp(t, T, X[r]),
                    np.interp(t, T, Y[r]),
                    np.interp(t, T, Z[r]))
    return P[:, 0], P[:, 1], P[:, 2]


# ----------------------------------------------------------------------------
# Connectivité entre rayons voisins (calculée une seule fois)
# ----------------------------------------------------------------------------
def _base_orthonormee(w):
    a = np.array([1.0, 0, 0]) if abs(w[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(w, a); u /= np.linalg.norm(u)
    return u, np.cross(w, u)


def triangulation_rayons(X, Y, Z):
    """Triangule les rayons selon leurs conditions initiales, pour que
    chaque front soit une surface qui suit la topologie du faisceau."""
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

    if norme < 0.3:
        # Émission quasi isotrope : triangulation sur la sphère des directions
        return ConvexHull(D).simplices

    w = m / norme
    u, v = _base_orthonormee(w)
    if np.ptp(D @ u) + np.ptp(D @ v) > 1e-6:
        # Source ponctuelle en cône : projection stéréographique des directions
        uv = np.column_stack([D @ u, D @ v]) / (1 + D @ w)[:, None]
    else:
        # Rayons parallèles (onde plane) : triangulation des points de départ
        uv = np.column_stack([P0 @ u, P0 @ v])
    return Delaunay(uv).simplices


# ----------------------------------------------------------------------------
# Affichage
# ----------------------------------------------------------------------------
def afficher_rayons_front_onde(X, Y, Z, Temps, nb_front, pas_rayon=1,
                               opacite_front=0.55, coupe_arete=4.0,
                               colorscale="Viridis", theme="plotly_dark"):
    """
    nb_front     : nombre de fronts affichés
    pas_rayon    : on trace 1 rayon sur pas_rayon
    coupe_arete  : supprime les triangles dont une arête dépasse
                   coupe_arete x (arête médiane du front) — évite les
                   « voiles » à travers les caustiques / zones d'ombre
    """
    fig = go.Figure()
    t_max = max(T[-1] for T in Temps)
    temps_fronts = t_max * np.arange(1, nb_front + 1) / (nb_front + 1)

    # --- Rayons : une seule trace (séparateurs NaN) -> beaucoup plus rapide
    xs, ys, zs = [], [], []
    for i in range(0, len(X), pas_rayon):
        xs += [*X[i], None]; ys += [*Y[i], None]; zs += [*Z[i], None]
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs, mode="lines",
        line=dict(color="rgba(200,200,200,0.25)", width=1),
        hoverinfo="skip", name="rayons"))

    # --- Source(s)
    fig.add_trace(go.Scatter3d(
        x=[X[i][0] for i in range(len(X))],
        y=[Y[i][0] for i in range(len(Y))],
        z=[Z[i][0] for i in range(len(Z))],
        mode="markers", marker=dict(size=3, color="white"),
        hoverinfo="skip", name="source"))

    # --- Fronts d'onde
    tri = triangulation_rayons(X, Y, Z)
    for k, t in enumerate(temps_fronts):
        P = np.column_stack(front_d_onde(X, Y, Z, Temps, t))

        ok = np.all(np.isfinite(P[tri]).reshape(len(tri), -1), axis=1)
        T = tri[ok]
        if len(T) == 0:
            continue

        # suppression des triangles trop étirés
        A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        aretes = np.column_stack([np.linalg.norm(A - B, axis=1),
                                  np.linalg.norm(B - C, axis=1),
                                  np.linalg.norm(C - A, axis=1)])
        lmax = aretes.max(axis=1)
        T = T[lmax <= coupe_arete * np.median(aretes)]
        if len(T) == 0:
            continue

        # on ne garde que les sommets utilisés
        sommets, T = np.unique(T, return_inverse=True)
        T = T.reshape(-1, 3)
        Q = P[sommets]

        fig.add_trace(go.Mesh3d(
            x=Q[:, 0], y=Q[:, 1], z=Q[:, 2],
            i=T[:, 0], j=T[:, 1], k=T[:, 2],
            intensity=np.full(len(Q), t), intensitymode="vertex",
            colorscale=colorscale, cmin=0, cmax=t_max,
            showscale=(k == 0),
            colorbar=dict(title="temps", thickness=15, len=0.6),
            opacity=opacite_front, flatshading=False,
            lighting=dict(ambient=0.45, diffuse=0.8, specular=0.4,
                          roughness=0.4, fresnel=0.2),
            lightposition=dict(x=1000, y=1000, z=2000),
            name=f"t = {t:.3g}",
            hovertemplate=f"t = {t:.3g}<br>x=%{{x:.3g}}<br>y=%{{y:.3g}}"
                          f"<br>z=%{{z:.3g}}<extra></extra>"))

    # --- Curseur : tous les fronts, ou un seul à la fois
    n_traces = len(fig.data)
    idx_fronts = list(range(2, n_traces))
    steps = [dict(method="restyle", label="tous",
                  args=[{"visible": [True] * n_traces}])]
    for j in idx_fronts:
        vis = [True, True] + [False] * len(idx_fronts)
        vis[j] = True
        steps.append(dict(method="restyle",
                          label=f"{fig.data[j].name[4:]}",
                          args=[{"visible": vis}]))

    fig.update_layout(
        template=theme,
        sliders=[dict(active=0, steps=steps, pad=dict(t=30),
                      currentvalue=dict(prefix="Front : "))],
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
                   aspectmode="data",
                   camera=dict(eye=dict(x=1.6, y=1.6, z=0.9))),
        legend=dict(itemsizing="constant"),
        showlegend=False,
        margin=dict(l=0, r=0, t=30, b=0),
        height=750,
    )
    fig.show()
    return fig


# ============================================================================
# Fronts d'onde colorés par l'amplitude
# ============================================================================
from plotly.colors import sample_colorscale


def front_d_onde_amplitude(X, Y, Z, A, Temps, t):
    """Positions (N,3) et amplitudes (N,) des rayons à l'instant t.
    - rayon inexistant à t  -> NaN
    - si l'un des deux échantillons encadrant t vaut -1 -> amplitude -1"""
    n = len(Temps)
    P = np.full((n, 3), np.nan)
    amp = np.full(n, np.nan)
    for r, T in enumerate(Temps):
        T = np.asarray(T, dtype=float)
        if not len(T) or not (T[0] <= t <= T[-1]):
            continue
        k = int(np.clip(np.searchsorted(T, t), 1, len(T) - 1)) if len(T) > 1 else 0
        k0 = max(k - 1, 0)
        dt = T[k] - T[k0]
        s = (t - T[k0]) / dt if dt > 0 else 0.0
        for c, V in enumerate((X[r], Y[r], Z[r])):
            P[r, c] = (1 - s) * V[k0] + s * V[k]
        a0, a1 = float(A[r][k0]), float(A[r][k])
        if a0 == -1 or a1 == -1:
            amp[r] = -1
        elif np.isfinite(a0) and np.isfinite(a1):
            amp[r] = (1 - s) * a0 + s * a1
    return P, amp


def afficher_fronts_amplitude(X, Y, Z, A, Temps, nb_front, pas_rayon=1,
                              opacite_front=1, coupe_arete=4.0,
                              colorscale="Hot", couleur_moins1="cyan",
                              afficher_rayons=True, theme="plotly_white"):
    fig = go.Figure()

    # --- Bornes de couleur (mêmes règles que afficher_rayons)
    all_A = np.concatenate([np.asarray(a, dtype=float) for a in A])
    valid = all_A[(all_A != -1) & np.isfinite(all_A)]
    c_min = float(valid.min()) if len(valid) else 0.0
    c_max = float(valid.max()) if len(valid) and valid.max() < 500 else 200.0

    t_max = max(T[-1] for T in Temps)
    temps_fronts = t_max * np.arange(1, nb_front + 1) / (nb_front + 1)

    # --- Rayons en fond (une seule trace)
    n_fixes = 0
    if afficher_rayons:
        xs, ys, zs = [], [], []
        for i in range(0, len(X), pas_rayon):
            xs += [*X[i], None]; ys += [*Y[i], None]; zs += [*Z[i], None]
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs, mode="lines",
            line=dict(color="rgba(0,0,0,0.7)", width=1),
            hoverinfo="skip", showlegend=False))
        n_fixes += 1

    # --- Trace « fantôme » pour la barre de couleur + entrée de légende -1
    fig.add_trace(go.Scatter3d(
        x=[X[0][0]], y=[Y[0][0]], z=[Z[0][0]], mode="markers",
        marker=dict(size=0.1, color=[c_min], colorscale=colorscale,
                    cmin=c_min, cmax=c_max, showscale=True,
                    colorbar=dict(title="Amplitude", thickness=15, len=0.6)),
        hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter3d(
        x=[X[0][0]], y=[Y[0][0]], z=[Z[0][0]], mode="markers",
        marker=dict(size=6, color=couleur_moins1, symbol="square"),
        name="Amplitude = -1", visible=True, hoverinfo="skip"))
    n_fixes += 2

    # --- Fronts
    tri = triangulation_rayons(X, Y, Z)
    for t in temps_fronts:
        P, amp = front_d_onde_amplitude(X, Y, Z, A, Temps, t)

        ok = np.all(np.isfinite(P[tri]).reshape(len(tri), -1), axis=1)
        T = tri[ok]
        if len(T) == 0:
            continue
        Pa, Pb, Pc = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        aretes = np.column_stack([np.linalg.norm(Pa - Pb, axis=1),
                                  np.linalg.norm(Pb - Pc, axis=1),
                                  np.linalg.norm(Pc - Pa, axis=1)])
        T = T[aretes.max(axis=1) <= coupe_arete * np.median(aretes)]
        if len(T) == 0:
            continue

        sommets, T = np.unique(T, return_inverse=True)
        T = T.reshape(-1, 3)
        Q, a = P[sommets], amp[sommets]

        # Couleur par sommet : palette pour les valeurs valides, cyan pour -1
        moins1 = (a == -1)
        norm = np.clip((np.nan_to_num(a, nan=c_min) - c_min)
                       / max(c_max - c_min, 1e-12), 0, 1)
        couleurs = np.array(sample_colorscale(colorscale, norm), dtype=object)
        couleurs[moins1] = couleur_moins1
        couleurs[np.isnan(a) & ~moins1] = "lightgrey"

        txt = np.where(moins1, "-1", np.char.mod("%.3g", np.nan_to_num(a)))
        fig.add_trace(go.Mesh3d(
            x=Q[:, 0], y=Q[:, 1], z=Q[:, 2],
            i=T[:, 0], j=T[:, 1], k=T[:, 2],
            vertexcolor=list(couleurs),
            opacity=opacite_front, flatshading=False,
            lighting=dict(ambient=0.6, diffuse=0.7, specular=0.2,
                          roughness=0.5),
            name=f"t = {t:.3g}", text=txt,
            hovertemplate=f"t = {t:.3g}<br>A = %{{text}}<extra></extra>",
            showlegend=False))

    # --- Curseur : tous les fronts / un seul
    n_traces = len(fig.data)
    idx_fronts = list(range(n_fixes, n_traces))
    steps = [dict(method="restyle", label="tous",
                  args=[{"visible": [True] * n_traces}])]
    for j in idx_fronts:
        vis = [True] * n_fixes + [False] * len(idx_fronts)
        vis[j] = True
        steps.append(dict(method="restyle", label=fig.data[j].name[4:],
                          args=[{"visible": vis}]))

    fig.update_layout(
        template=theme,
        sliders=[dict(active=0, steps=steps, pad=dict(t=30),
                      currentvalue=dict(prefix="Front : "))],
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
                   aspectmode="auto",
                   camera=dict(eye=dict(x=1.6, y=1.6, z=0.9))),
        legend=dict(x=0.01, y=0.99),
        margin=dict(l=0, r=0, t=30, b=0),
        height=1250,
    )
    fig.show()
    return fig

# #prend tout les points en fct d une gamme de profondeur donnee

def lecture(file, pas_lecture = 1, pas_rayon = 5):
    with open(file, "r") as data:
        X = []
        Y = [] 
        Z = []
        Temps = [] 
        A = []
        sigma = []
        for line in data.readlines():
            points = line.split(";")[:-1] 
            X_ray = []
            Y_ray = []
            Z_ray = []
            Temps_ray = []
            A_ray = []
            sigma_ray = []
            
            for i in range(0, len(points), pas_lecture):
                #print(points[i].split(" "))
                x, y, z, temps, amplitude, sigma_calculer, _ = points[i].split(" ")
                X_ray.append(float(x))
                Y_ray.append(float(y))
                Z_ray.append(float(z))
                Temps_ray.append(float(temps))
                A_ray.append(float(amplitude))
                sigma_ray.append(float(sigma_calculer))

            
            X.append(X_ray)
            Y.append(Y_ray)
            Z.append(Z_ray)
            Temps.append(Temps_ray)
            A.append(A_ray)
            sigma.append(sigma_ray)

    #print(len(X[0]), len(Y[1]), len(Z[2]), len(A[0]))
    afficher_fronts_amplitude(X,Y,Z,A, Temps, 50, pas_rayon = pas_rayon)
    # afficher_rayons(X,Y,Z,A)
    #afficher_amplitude_dB(A, sigma)
    #tracer_profondeur(Z,Temps)
    #amplitude_A_X(A,X)
    #temps_en_fct_de_X(Temps,X, A)
    #rayon_2D(X,Z)
    # repliment_evidence(Temps,Z,A,X)

# compiler_fichiers(32)
lecture("data/data21", pas_lecture=1, pas_rayon = 5)
# lecture_bcr("data/data_bcr2")