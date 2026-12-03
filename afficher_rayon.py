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
            aspectmode='manual',
            aspectratio=dict(x=1, y=1, z=1)
        )
    )

    fig.show()



def afficher_rayons(X, Y, Z, A):
    fig = go.Figure()

    # Calcul des bornes globales UNIQUEMENT sur les amplitudes valides (A != -1)
    all_A = np.concatenate([np.asarray(a, dtype=float) for a in A])
    valid_global = all_A[(all_A != -1) & np.isfinite(all_A)]
    c_min = float(np.min(valid_global)) if len(valid_global) > 0 else 0.0
    c_max = float(np.max(valid_global)) if len(valid_global) > 0 and np.max(valid_global)< 500 else 200.0

    for i in tqdm(range(len(X))):
        X_ray = np.asarray(X[i], dtype=float)
        Y_ray = np.asarray(Y[i], dtype=float)
        Z_ray = np.asarray(Z[i], dtype=float)
        A_ray = np.asarray(A[i], dtype=float)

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



# #prend tout les points en fct d une gamme de profondeur donnee

def lecture(file, pas_lecture = 1):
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
    afficher_rayons(X,Y,Z,A)
    #afficher_amplitude_dB(A, sigma)
    #tracer_profondeur(Z,Temps)
    #amplitude_A_X(A,X)
    #temps_en_fct_de_X(Temps,X, A)
    #rayon_2D(X,Z)
    repliment_evidence(Temps,Z,A,X)

# compiler_fichiers(32)
lecture("data/data1", pas_lecture=1)