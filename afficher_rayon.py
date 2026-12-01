import numpy as np
import plotly.graph_objects as go
from tqdm import tqdm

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

def afficher_rayons(X,Y,Z,A):
    fig = go.Figure()

    for i in tqdm(range(len(X))):
        X_ray = X[i]
        Y_ray = Y[i]
        Z_ray = Z[i]
        A_ray = A[i]
        c_min = np.min(A[i])
        c_max = np.max(A[i])

        # Plot points
        fig.add_trace(go.Scatter3d(
            x=X_ray,
            y=Y_ray,
            z=Z_ray,
            mode='markers',
            marker=dict(
                size=5,
                color=A_ray,         # Valeurs d'amplitude
                colorscale='Hot',     # Palette (ex: 'Viridis', 'Jet', 'Plasma', 'Hot')
                cmin=c_min,               # Borne min commune à tous les rayons
                cmax=c_max,               # Borne max commune à tous les rayons
                colorbar=dict(title="Amplitude") if i == 0 else None, # Une seule barre de légende
                showscale=(i == 0)        # Affiche l'échelle uniquement pour le 1er rayon
            ),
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

    print(len(X), len(Y), len(Z), len(E1), len(E2), len(T))
    print(Z[0][-1])
    afficher_rayons_with_BCR(X,Y,Z, T, E1, E2)

def compiler_fichiers(nb_fichiers):
    with open("data/data_tot", 'w') as output:
        for i in range(nb_fichiers):
            with open(f'data/data{i}', 'r') as input:
                for l in input.readlines():
                    output.write(l)


def lecture(file, pas_lecture = 1):
    with open(file, "r") as data:
        X = []
        Y = [] 
        Z = []
        Temps = [] 
        A = []
        for line in data.readlines():
            points = line.split(";")[:-1] 
            X_ray = []
            Y_ray = []
            Z_ray = []
            Temps_ray = []
            A_ray = []
            
            for i in range(0, len(points), pas_lecture):
                x, y, z, temps, amplitude,_ = points[i].split(" ")
                X_ray.append(float(x))
                Y_ray.append(float(y))
                Z_ray.append(float(z))
                Temps_ray.append(float(temps))
                A_ray.append(float(amplitude))

            
            X.append(X_ray)
            Y.append(Y_ray)
            Z.append(Z_ray)
            Temps.append(Temps_ray)
            A.append(A_ray)

    print(len(X[0]), len(Y[1]), len(Z[2]), len(A[0]))
    afficher_rayons(X,Y,Z,A)

# compiler_fichiers(32)
lecture("data/data0", pas_lecture=500)