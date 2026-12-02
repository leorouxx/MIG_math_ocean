import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go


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

    for ray in Rays:
        data = ray.split(";")[:-1]

        Q = np.empty((len(data), 3))
        T = []
        A = []
        Sigma = []
        Log_det_J = []
        Cm = []

        for i, step in enumerate(data):
            val = step.split()
            print(len(val))

            Q[i, :] = np.array([
                float(val[0]),
                float(val[1]),
                float(val[2])
            ])

            T.append(float(val[3]))
            A.append(float(val[4]))
            Sigma.append(float(val[5]))
            Log_det_J.append(float(val[6]))
            Cm.append(int(val[7]) == 1)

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
