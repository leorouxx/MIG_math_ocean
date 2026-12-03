import numpy as np
import plotly.graph_objects as go
from tqdm import tqdm
from scipy.spatial import ConvexHull, Delaunay

# X = (nb_rayon, nb_point)
def afficher_rayons_with_BCR(X,Y,Z, T, E1, E2, pas_bcr = 100):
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


    def add_vectors(storage, X, Y, Z, V, length=50):

        for j in range(len(X)):

            x, y, z = X[j], Y[j], Z[j]

            u, v, w = V[j] * length

            storage['x'].extend([x, x + u, None])
            storage['y'].extend([y, y + v, None])
            storage['z'].extend([z, z + w, None])


    for i in tqdm(range(len(X))):
        print(i)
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
        add_vectors(vectors['T'] , [X_ray[j]  for j in range(0, len(T[i]), pas_bcr)], [Y_ray[j]  for j in range(0, len(T[i]), pas_bcr)], [Z_ray[j]  for j in range(0, len(T[i]), pas_bcr)], normalize_vectors([T[i][j]  for j in range(0, len(T[i]), pas_bcr)]))
        add_vectors(vectors['E1'], [X_ray[j]  for j in range(0, len(T[i]), pas_bcr)], [Y_ray[j]  for j in range(0, len(T[i]), pas_bcr)], [Z_ray[j]  for j in range(0, len(T[i]), pas_bcr)], normalize_vectors([E1[i][j] for j in range(0, len(T[i]), pas_bcr)]))
        add_vectors(vectors['E2'], [X_ray[j]  for j in range(0, len(T[i]), pas_bcr)], [Y_ray[j]  for j in range(0, len(T[i]), pas_bcr)], [Z_ray[j]  for j in range(0, len(T[i]), pas_bcr)], normalize_vectors([E2[i][j] for j in range(0, len(T[i]), pas_bcr)]))


    # Plot the three complete vector fields
    for name, color in [('T', 'red'), ('E1', 'blue'), ('E2', 'green')]:

        fig.add_trace(go.Scatter3d(
            x=vectors[name]['x'],
            y=vectors[name]['y'],
            z=vectors[name]['z'],
            mode='lines',
            line=dict(color=color, width=15),
            showlegend=False
        ))


    # Layout
    fig.update_layout(
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='auto',
            aspectratio=dict(x=1, y=1, z=1)
        )
    )

    fig.show()

def afficher_rayons(X,Y,Z):
    fig = go.Figure()

    for i in tqdm(range(len(X))):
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


    # Layout
    fig.update_layout(
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='auto',
            aspectratio=dict(x=1, y=1, z=1)
        )
    )

    fig.show()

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
                               colorscale="Viridis"):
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
        line=dict(color="rgba(0,0,0,0.8)", width=1),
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
        sliders=[dict(active=0, steps=steps, pad=dict(t=30),
                      currentvalue=dict(prefix="Front : "))],
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
                   aspectmode="auto",
                   camera=dict(eye=dict(x=1.6, y=1.6, z=0.9))),
        legend=dict(itemsizing="constant"),
        showlegend=False,
        margin=dict(l=0, r=0, t=30, b=0),
        height=1200,
    )
    fig.show()
    return fig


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
            id_ray, reste = line.split('|')
            points = reste.split(";")[:-1] 
            X_ray = []
            Y_ray = []
            Z_ray = []
            Temps_ray = []
            T_ray  = []
            E1_ray = [] 
            E2_ray = []
            
            for i in range(0, len(points), pas_lecture):
                x, y, z, temps, tx, ty, tz, e1x, e1y, e1z, e2x, e2y, e2z = points[i].split(" ")
                X_ray.append(float(x))
                Y_ray.append(float(y))
                Z_ray.append(float(z))
                Temps_ray.append(float(temps))
                T_ray.append(np.array(list(map(float, (tx,ty,tz)))))
                E1_ray.append(np.array(list(map(float, (e1x,e1y,e1z)))))
                E2_ray.append(np.array(list(map(float, (e2x,e2y,e2z)))))

            
            X.append(X_ray)
            Y.append(Y_ray)
            Z.append(Z_ray)
            Temps.append(Temps_ray)
            T.append(T_ray)
            E1.append(E1_ray)
            E2.append(E2_ray)

    print(len(X), len(Y), len(Z), len(E1), len(E2), len(T))
    print(Z[0][-1])
    afficher_rayons_with_BCR(X,Y,Z, T, E1, E2)

def compiler_fichiers(nb_fichiers):
    with open("data/data_tot", 'w') as output:
        for i in range(nb_fichiers):
            with open(f'data/data{i}', 'r') as input:
                for l in input.readlines():
                    output.write(l)


def lecture(file, pas_lecture = 1, nb_front = 4, pas_rayon = 1):
    with open(file, "r") as data:
        X = []
        Y = [] 
        Z = []
        Temps = [] 
        Id_rayon = []

        for line in data.readlines():
            id_ray, reste = line.split('|')
            points = reste.split(";")[:-1] 
            X_ray = []
            Y_ray = []
            Z_ray = []
            Temps_ray = []
            Id_rayon.append(int(id_ray))
            
            for i in range(0, len(points), pas_lecture):
                x, y, z, temps = points[i].split(" ")
                if abs(float(x)) > 1500:
                    break
                if abs(float(y)) > 1500:
                    break
                X_ray.append(float(x))
                Y_ray.append(float(y))
                Z_ray.append(float(z))
                Temps_ray.append(float(temps))

            
            X.append(X_ray)
            Y.append(Y_ray)
            Z.append(Z_ray)
            Temps.append(Temps_ray)



    zipped = list(zip(Id_rayon, X, Y, Z, Temps))
    zipped.sort(key= lambda a : a[0])
    X = [x for i,x,y,z,t in zipped]
    Y = [y for i,x,y,z,t in zipped]
    Z = [z for i,x,y,z,t in zipped]
    Temps = [t for i,x,y,z,t in zipped]



    afficher_rayons_front_onde(X,Y,Z, Temps, nb_front, pas_rayon, opacite_front=1)

# compiler_fichiers(32)
lecture("data/data10", pas_lecture = 1, nb_front = 20, pas_rayon = 1)