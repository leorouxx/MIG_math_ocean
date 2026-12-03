import time 
import numpy as np
from multiprocessing import Process, Queue
from conditions_initiales import CI
from numba import njit
from const import CONST
from tqdm import tqdm

import warnings

from numba.core.errors import NumbaExperimentalFeatureWarning

warnings.filterwarnings("ignore", category=NumbaExperimentalFeatureWarning)


# derive les variables d'état :
##@njit
def func(etat, c, grad_c_2, grad_c):
    x, y, z, px, py, pz, _, _, _, _ = etat

    d_etat = np.ones_like(etat)*(-1)

    d_etat[0] = 2 * px # dq_x/ds = 2p_x
    d_etat[1] = 2 * py # dq_y/ds = 2p_y
    d_etat[2] = 2 * pz # dq_z/ds = 2p_z

    d_etat[3] = CONST[4]**2 * grad_c_2[0](x, y, z) # dp_x/ds = w2 * grad(c^{-2})_x
    d_etat[4] = CONST[4]**2 * grad_c_2[1](x, y, z) # dp_y/ds = w2 * grad(c^{-2})_y
    d_etat[5] = CONST[4]**2 * grad_c_2[2](x, y, z) # dp_z/ds = w2 * grad(c^{-2})_z

    d_etat[6] = 2 * CONST[4] * (c(x, y, z))**(-2) # dt/ds = 2w c^{-2}

    if (np.linalg.norm(np.array([px, py])) > CONST[7]):
        d_etat[7] = ((2 * c(x, y, z)**-2) * pz * (py * grad_c[0](x, y, z) - px * grad_c[1](x, y, z))
                        / (px**2 + py**2)) # alpha1_dot
    else:
        #print(f"CAS LIMITE EN ALPHA1 ATTEINT")
        d_etat[7] = 0 # cas limite

    if (np.linalg.norm(np.array([py, pz])) > CONST[7]):
        d_etat[8] = ((2 * c(x, y, z)**-2) * px * (pz * grad_c[1](x, y, z) - py * grad_c[2](x, y, z))
                    / (py**2 + pz**2)) # alpha2_dot
    else:
        #print(f"CAS LIMITE EN ALPHA2 ATTEINT")
        d_etat[8] = 0 # cas limite

    if (np.linalg.norm(np.array([pz, px])) > CONST[7]):
        d_etat[9] = ((2 * c(x, y, z)**-2) * py * (px * grad_c[2](x, y, z) - pz * grad_c[0](x, y, z))
                    / (pz**2 + px**2)) # alpha3_dot
    else:
        #print(f"CAS LIMITE EN ALPHA3 ATTEINT")
        d_etat[9] = 0 # cas limite
    return d_etat


# renvoie l'état à l'étape d'après
##@njit
def Runge_Kutta_etape(etat, c, grad_c_2, grad_c, ds):
    k1 = func(etat                  , c, grad_c_2, grad_c)
    k2 = func(etat + k1 * ds/2, c, grad_c_2, grad_c)
    k3 = func(etat + k2 * ds/2, c, grad_c_2, grad_c)
    k4 = func(etat + k3 * ds  , c, grad_c_2, grad_c)
    
    return etat + (k1 + 2*k2 + 2*k3 + k4) * ds / 6

# renvoie la BCR (t, e1, e2)
##@njit
def bcr(etat, c, w):
    x, y, z, px, py, pz, _, a1, a2, a3 = etat
    racine1 = np.linalg.norm(np.array([px, py]))
    racine2 = np.linalg.norm(np.array([py, pz]))
    racine3 = np.linalg.norm(np.array([pz, px]))

    if racine1 > racine2 and racine1 > racine3:
        # Cas plan z=cst
        eps1 = (c(x, y, z)/w) * np.array([px * pz / racine1, 
                                          py * pz / racine1, 
                                          -racine1 ])
        eps2 = np.array([ -py / racine1,
                          px / racine1, 
                          0 ])
        e1 = np.cos(a1)*eps1 - np.sin(a1)*eps2 #e1
        e2 = np.sin(a1)*eps1 + np.cos(a1)*eps2 #e2

    elif racine2 > racine3:
        # Cas plan x=cst
        eps1 = (c(x, y, z)/w) * np.array([
            -racine2,
            py * px / racine2,
            pz * px / racine2, 
        ])
        eps2 = np.array([ 
            0,
            -pz / racine2,
            py / racine2, 
        ])
        e1 = np.cos(a2)*eps1 - np.sin(a2)*eps2 #e1
        e2 = np.sin(a2)*eps1 + np.cos(a2)*eps2 #e2

    else:
        # Cas plan y=cst
        eps1 = (c(x, y, z)/w) * np.array([
            px * py / racine3, 
            -racine3,
            pz * py / racine3,
        ])
        eps2 = np.array([ 
            pz / racine3, 
            0,
            -px / racine3,
        ])
        e1 = np.cos(a3)*eps1 - np.sin(a3)*eps2 #e1
        e2 = np.sin(a3)*eps1 + np.cos(a3)*eps2 #e2
        

    p = np.array([px, py, pz])
    t = p/np.linalg.norm(p)
    return t, e1, e2



# CI = [nb_rayon, X_0, Y_0, Z_0, P_x_0, P_y_0, P_z_0 (de taille nb_rayon), 
#       CONST, c, grad_c_2, grad_c, id_thread, M0, A0, debug, Id_rayon]
def main(CI, queue):
    nb_etape_max = round(CI[7][5]/CI[7][0]) # S_SPAN/ds, nombre d'étape de simulation
                                            # du modèle
    
    Etat = []
    if CI[14]: #if debug
        Bcr = []
    enregistrement_id = 0

    for id_rayon in range(CI[0]):
        etat = np.array([CI[1][id_rayon], CI[2][id_rayon], CI[3][id_rayon], # q
                        CI[4][id_rayon], CI[5][id_rayon], CI[6][id_rayon],  # p
                        0,                                                  # t
                        0, 0, 0])                                           # alpha
        
        
        # Enregistrement des CI
        Etat.append((CI[15][id_rayon], [etat]))                  # temps
        ds = CONST[0]

        for i in range(1, nb_etape_max):
            res = Runge_Kutta_etape(etat, CI[8], CI[9], CI[10], ds)
            if res[2] > 0:
                break # on arrete la simulation à la surface
            if res[2] < -5000:
                break # On n'a pas de c pertinant plus profond 
            # if res[2] >-150:
            #     ds = CONST[0]/100
            # else:
            #     ds = CONST[0]

            etat = res.copy()
            # print(np.linalg.norm(np.array(etat[3:6]))/ (CONST[4] * CI[8](etat[0], etat[1], etat[2])**-1 ))


            # Enregistrement     
            if i%CI[7][6] == 0:    
                Etat[enregistrement_id][1].append(etat)                  


        enregistrement_id = enregistrement_id + 1

        if id_rayon % 1 == 0: # tous les 5 rayons, on dump
            if CI[14]: #if debug
                queue.put((Etat, Bcr))
            else:
                queue.put(Etat)
            Etat = []
            Bcr = []
            enregistrement_id = 0


    # print(f'Fin thread {CI[11]}') 

    queue.put(None)




if __name__ == "__main__":
    debut = time.time()
    P = []
    queue = Queue()

    nb_process = 80
    CI_tab = CI(nb_process)
    for ci in CI_tab: # Il y a 32 coeurs
        p = Process(target=main, args=(ci, queue))
        P.append(p)

    for p in P:
        p.start()


    nb_rayon_trace = 0
    nb_rayon_tot = sum([ci[0] for ci in CI_tab])
    with open("data/data11", "x") as data:
        en_cours = nb_process
        while(en_cours  > 0):
            Etat = queue.get()
            if Etat is None:
                en_cours = en_cours-1
            else:
                for id_ray, Etat_ray in Etat:
                    nb_rayon_trace = nb_rayon_trace + 1 
                    data.write(f'{id_ray}|')
                    for etat in Etat_ray:
                        data.write(f'{etat[0]} {etat[1]} {etat[2]} ') # x y z
                        data.write(f'{etat[6]}')                      # temps
                        data.write(';')
                    data.write('\n')
                print(f'\rRayon {nb_rayon_trace}/{nb_rayon_tot}', end='')
        


    fin = time.time()
    print()
    print(f'Durée : {fin-debut:.3}s')