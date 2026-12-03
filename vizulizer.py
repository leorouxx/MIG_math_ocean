import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from tqdm import tqdm
from const import CONST

class Ray : 
    def __init__(self, Q, T, A, Sigma, Log_det_J):
        self.Q = Q
        self.T = T
        self.A = A
        self.Sigma = Sigma
        self.Log_det_J = Log_det_J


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

        for i, step in enumerate(data):
            x, y, z, temps, amplitude, sigma, logJ = step.split(' ')

            Q[i, :] = np.array([
                float(x),
                float(y),
                float(z)
            ])

            T.append(float(temps))
            A.append(float(amplitude))
            Sigma.append(float(sigma))
            Log_det_J.append(float(logJ))

        Data_rays.append(
            Ray(Q, np.array(T), np.array(A),
                np.array(Sigma), np.array(Log_det_J))
        )
    return Data_rays



def afficher_caustique():

    SEUIL = -100e3

    L = read_data("data/data1")

    sigma_max = []

    fig = go.Figure()
    fig2 = go.Figure()
    fig3 = go.Figure()

    print("Plot des rayons")

    for i, ray in tqdm(enumerate(L)):

        d_logdetj = np.array([
            (ray.Log_det_J[j+1] - ray.Log_det_J[j]) / CONST[0]
            for j in range(len(ray.Log_det_J)-1)
        ])

        d2_logdetj = np.array([
            (d_logdetj[j+1] - d_logdetj[j]) / CONST[0]
            for j in range(len(d_logdetj)-1)
        ])

        # Recherche du premier franchissement du seuil
        indices = np.where(d_logdetj <= SEUIL)[0]

        if len(indices) > 0:
            indice_max = indices[0]
            sigma_limite = ray.Sigma[indice_max]
        else:
            sigma_limite = ray.Sigma[-1]

        sigma_max.append(sigma_limite)

        # Tracé du log du déterminant
        fig.add_trace(go.Scatter(
            x=ray.T,
            y=ray.Log_det_J,
            mode="lines",
            name=f"Ray {i}"
        ))
        sigma_d2 = np.asarray(ray.Sigma[:-1])
        mask = sigma_d2 <= sigma_limite
        # Tracé de la dérivée première
        fig2.add_trace(go.Scatter(
            x=ray.T[:-1][mask],
            y=d_logdetj[mask],
            mode="lines",
            name=f"Ray {i}"
        ))

        # Tracé de la dérivée seconde jusqu'au seuil
      # Tracé de la dérivée seconde jusqu'au seuil

        sigma_d2 = np.asarray(ray.Sigma[:-2])




        fig3.add_trace(go.Scatter(
            x=sigma_d2,
            y=d2_logdetj,
            mode="lines",
            name=f"Ray {i}"))

    

    fig.show()
    fig2.show()
    fig3.show()
    print(sigma_max)

    return sigma_max





    fig.update_layout(
        title="Evolution de log_det_J en fonction du temps",
        xaxis_title="Temps t",
        yaxis_title="log_det_J",
        template="plotly_white"
    )

    fig.show()
    fig2.show()
    fig3.show()

if __name__ == '__main__':
    afficher_caustique()
