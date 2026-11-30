import numpy as np
from afficher_rayon import afficher_rayons_with_BCR
from conditions_initiales import CI
import sys
import time 



# derive les variables d'état :
def f_p(etat, CONST, c, grad_c_2, grad_c):
    x, y, z, px, py, pz, _, _, _, _ = etat

    d_etat = np.ones_like(etat)*(-1)

    d_etat[0] = 2 * px # dq_x/ds = 2p_x
    d_etat[1] = 2 * py # dq_y/ds = 2p_y
    d_etat[2] = 2 * pz # dq_z/ds = 2p_z

    d_etat[3] = CONST[4]**2 * grad_c_2[0](x, y, z, CONST, c) # dp_x/ds = w2 * grad(c^{-2})_x
    d_etat[4] = CONST[4]**2 * grad_c_2[1](x, y, z, CONST, c) # dp_y/ds = w2 * grad(c^{-2})_y
    d_etat[5] = CONST[4]**2 * grad_c_2[2](x, y, z, CONST, c) # dp_z/ds = w2 * grad(c^{-2})_z

    d_etat[6] = 2 * CONST[4]**2 * (c(x, y, z))**(-2) # dt/ds = 2w c^{-2}

    if (np.linalg.norm(np.array([px, py])) > CONST[7]):
        d_etat[7] = ((2 * c(x, y, z)**-2) * pz * (py * grad_c[0](x, y, z, CONST, c) - px * grad_c[1](x, y, z, CONST, c))
                        / (px**2 + py**2)) # alpha1_dot
    else:
        print(f"CAS LIMITE EN ALPHA ATTEINT")
        d_etat[7] = 0 # cas limite

    if (np.linalg.norm(np.array([py, pz])) > CONST[7]):
        d_etat[8] = ((2 * c(x, y, z)**-2) * px * (pz * grad_c[1](x, y, z, CONST, c) - py * grad_c[2](x, y, z, CONST, c))
                    / (py**2 + pz**2)) # alpha2_dot
    else:
        print(f"CAS LIMITE EN ALPHA ATTEINT")
        d_etat[8] = 0 # cas limite

    if (np.linalg.norm(np.array([pz, px])) > CONST[7]):
        d_etat[9] = ((2 * c(x, y, z)**-2) * py * (px * grad_c[2](x, y, z, CONST, c) - pz * grad_c[0](x, y, z, CONST, c))
                    / (pz**2 + px**2)) # alpha3_dot
    else:
        print(f"CAS LIMITE EN ALPHA ATTEINT")
        d_etat[9] = 0 # cas limite
    return d_etat

# renvoie l'état à l'étape d'après
def Runge_Kutta_etape(etat, func, CONST, c, grad_c_2, grad_c):
    k1 = func(etat, CONST, c, grad_c_2, grad_c)
    k2 = func(etat.copy() + k1 * CONST[0]/2, CONST, c, grad_c_2, grad_c)
    k3 = func(etat.copy() + k2 * CONST[0]/2, CONST, c, grad_c_2, grad_c)
    k4 = func(etat.copy() + k3 * CONST[0], CONST, c, grad_c_2, grad_c)
    return etat.copy() + (k1 + 2*k2 + 2*k3 + k4) * CONST[0] / 6

# renvoie la BCR (t, e1, e2)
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
#       CONST, c, grad_c_2, grad_c, id_thread]
def main(CI):
    nb_etape_max = round(CI[7][5]/CI[7][0]) # S_SPAN/ds, nombre d'étape de simulation
                                            # du modèle
    with open(f'data/data{CI[11]}', 'w') as data:
        for id_rayon in range(CI[0]):
            etat = np.array([CI[1][id_rayon], CI[2][id_rayon], CI[3][id_rayon], # q
                            CI[4][id_rayon], CI[5][id_rayon], CI[6][id_rayon],  # p
                            0,                                                  # t
                            0, 0, 0])                                           # alpha
            
            rays = [etat] #? utilité/nécessaire ?
            

            # Enregistrement des CI
            data.write(f'{etat[0]} {etat[1]} {etat[2]} ') # x y z
            data.write(f'{etat[3]} ')                     # temps
            t, e1, e2 = bcr(etat, CI[8], CI[7][4])
            data.write(f'{t[0]},{t[1]},{t[2]} {e1[0]},{e1[1]},{e1[2]} {e2[0]},{e2[1]},{e2[2]}') # t e1 e2
            data.write(';')
            

            for i in range(1, nb_etape_max):
                res = Runge_Kutta_etape(rays[-1], f_p, CI[7], CI[8], CI[9], CI[10])
                if res[2] > 0:
                    break # on arrete la simulation à la surface 
                rays.append(res)
                etat = res
                t, e1, e2 = bcr(etat, CI[8], CI[7][4])


                # Enregistrement         
                data.write(f'{etat[0]} {etat[1]} {etat[2]} ') # x y z
                data.write(f'{etat[3]} ')                     # temps
                data.write(f'{t[0]},{t[1]},{t[2]} {e1[0]},{e1[1]},{e1[2]} {e2[0]},{e2[1]},{e2[2]}') # t e1 e2
                data.write(';')
            data.write('\n')




if __name__ == "__main__":
    debut = time.time()
    main(CI())
    fin = time.time()

    print(f'Durée : {fin-debut:.3}s')