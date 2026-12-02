import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from tqdm import tqdm


class Ray : 
    def __init__(self, Q, T, A, Sigma, Log_det_J, Cm):
        self.Q = Q
        self.T = T
        self.A = A
        self.Sigma = Sigma
        self.Log_det_J = Log_det_J
        self.Cm = Cm

def read_data(path):
    with open(path) as file : 
        Rays = file.read().splitlines()

    Data_rays = []
    print("Traitement des rayons :")
    for ray in tqdm(Rays):
        data = ray.split(";")[:-10]

        Q = np.empty((len(data), 3))
        T = []
        A = []
        Sigma = []
        Log_det_J = []
        Cm = []

        for i, step in enumerate(data):
            x, y, z, temps, amplitude, sigma, logJ, cm  = step.split(' ')

            Q[i, :] = np.array([
                float(x),
                float(y),
                float(z)
            ])

            T.append(float(temps))
            A.append(float(amplitude))
            Sigma.append(float(sigma))
            Log_det_J.append(float(logJ))
            Cm.append(int(cm) == 1)

        Data_rays.append(
            Ray(Q, np.array(T), np.array(A),
                np.array(Sigma), np.array(Log_det_J), np.array(Cm))
        )
    return Data_rays



if __name__ == "__main__":

    L = read_data("data/data0")

    fig = go.Figure()

    for i, ray in enumerate(L):
        fig.add_trace(go.Scatter3d(
            x=ray.Q[:, 0],
            y=ray.Q[:, 2],
            z=ray.Q[:, 1],
            mode="markers",
            marker=dict(
                size=3,
                color=ray.A,
                colorscale="Viridis",
                colorbar=dict(title="A") if i == 0 else None,
                showscale=(i == 0)
            ),
            name=f"Ray {i}"
        ))

    fig.update_layout(
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data"
        ),
        title="3D Ray visualization"
    )

    fig.show()

    fig = go.Figure()

    print("Plot des rayons")
    for i, ray in tqdm(enumerate(L)):
        fig.add_trace(go.Scatter(
            x=ray.Sigma,
            y=ray.Log_det_J,
            mode="lines",
            name=f"Ray {i}"
        ))

    fig.update_layout(
        title="Evolution de log_det_J en fonction du temps",
        xaxis_title="Sigma S",
        yaxis_title="log_det_J",
        template="plotly_white"
    )

    fig.show()


