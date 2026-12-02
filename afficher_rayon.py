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
            aspectmode='manual',
            aspectratio=dict(x=1, y=1, z=1)
        )
    )

    fig.show()

# renvoie le front t=t
def front_d_onde(X,Y,Z,Temps, t):
    indices = np.zeros(len(Temps),dtype=int)
    
    for id_ray in range(len(Temps)):
        for i in range(len(Temps[id_ray])):
            if abs(Temps[id_ray][i]-t) < abs(Temps[id_ray][indices[id_ray]]-t):
                indices[id_ray] = i

                
    return ([X[i][indices[i]] for i in range(len(indices))],
            [Y[i][indices[i]] for i in range(len(indices))], 
            [Z[i][indices[i]] for i in range(len(indices))])


def afficher_rayons_front_onde(X,Y,Z, Temps, nb_front, pas_rayon=1):
    fig = go.Figure()
    t_max_poss = max([Temps[i][-1] for i in range(len(Temps))])

    for i in tqdm(range(0, len(X), pas_rayon)):
        X_ray = X[i]
        Y_ray = Y[i]
        Z_ray = Z[i]

        # Plot points
        fig.add_trace(go.Scatter3d(
            x=X_ray,
            y=Y_ray,
            z=Z_ray,
            mode='markers',
            marker=dict(size=1, color='black'),
            showlegend=False
        ))

    for i in tqdm(range(nb_front)):
        X_front, Y_front, Z_front = front_d_onde(X, Y, Z, Temps, t_max_poss*(i/nb_front))

        # Plot points
        fig.add_trace(go.Scatter3d(
            x=X_front,
            y=Y_front,
            z=Z_front,
            mode='lines'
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


def lecture(file, pas_lecture = 1, nb_front = 4):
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
                X_ray.append(float(x))
                Y_ray.append(float(y))
                Z_ray.append(float(z))
                Temps_ray.append(float(temps))

            
            X.append(X_ray)
            Y.append(Y_ray)
            Z.append(Z_ray)
            Temps.append(Temps_ray)

    print(len(X[0]), len(Y[1]), len(Z[2]))


    zipped = list(zip(Id_rayon, X, Y, Z, Temps))
    zipped.sort(key= lambda a : a[0])
    X = [x for i,x,y,z,t in zipped]
    Y = [y for i,x,y,z,t in zipped]
    Z = [z for i,x,y,z,t in zipped]
    Temps = [t for i,x,y,z,t in zipped]


    afficher_rayons_front_onde(X,Y,Z, Temps, nb_front)

# compiler_fichiers(32)
lecture("data/data1", 30)