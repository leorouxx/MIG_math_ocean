import numpy as np
#from afficher_rayon import afficher_rayons_with_BCR
from conditions_initiales import CI
import sys
import time 
import math

# renvoie la BCR (t, e1, e2)
def bcr(etat, c, w):
    x, y, z, px, py, pz, _, a1, a2, a3,_,_,_,_,_,_,_ = etat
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


def Hess_c_n (c, epsilon, x, y, z, e1, e2) :
    c_centre = c (x, y, z)

    #dérivées secondes pures
    c_xx = (c(x+epsilon, y , z) + c(x - epsilon, y, z) - 2 * c_centre)/epsilon**2
    c_yy = (c(x, y +epsilon, z) + c(x , y- epsilon, z) - 2 * c_centre)/epsilon**2
    c_zz = (c(x, y, z + epsilon) + c(x , y, z- epsilon) - 2 * c_centre)/epsilon**2

    #DÉRIVÉES SECONDES CROISÉES
    c_xy = (c(x + epsilon, y + epsilon, z) - c(x + epsilon, y - epsilon, z)
          - c(x - epsilon, y + epsilon, z) + c(x - epsilon, y - epsilon, z)) / (4 * epsilon ** 2)

    c_xz = (c(x + epsilon, y, z + epsilon) - c(x + epsilon, y, z - epsilon)
          - c(x - epsilon, y, z + epsilon) + c(x - epsilon, y, z - epsilon)) / (4 * epsilon ** 2)

    c_yz = (c(x, y + epsilon, z + epsilon) - c(x, y + epsilon, z - epsilon)
          - c(x, y - epsilon, z + epsilon) + c(x, y - epsilon, z - epsilon)) / (4 * epsilon ** 2)

    #CONSTRUUCTION DE LA HESSIENNE
    H = np.array([[c_xx, c_xy, c_xz],
                 [c_xy, c_yy, c_yz],
                 [c_xz, c_yz, c_zz]])

    #CHANGEMENT DE BASE POUR AVOIR S
    E = np.array([e1, e2]) #shape (2,3)???

    S = E.dot(H).dot(np.transpose(E))
    
    return (-1.0 / c_centre**2) * S

# derive les variables d'état :c(x, y, z)
def f_p(etat, CONST, c, grad_c_2, grad_c, CI):
    x, y, z, px, py, pz, tps,alp_1, alp_2,alp_3,M_11, M_12, M_21, M_22, F, _ ,logdetJ = etat
    #F = integral(0-->sigma (c*tr(M)))
    d_etat = np.ones_like(etat)*(-1)

    d_etat[0] = 2 * px # dq_x/ds = 2p_x
    d_etat[1] = 2 * py # dq_y/ds = 2p_y
    d_etat[2] = 2 * pz # dq_z/ds = 2p_z



    d_etat[3] = CONST[4]**2 * grad_c_2[0](x, y, z, CONST, c) # dp_x/ds = w2 * grad(c^{-2})_x
    d_etat[4] = CONST[4]**2 * grad_c_2[1](x, y, z, CONST, c) # dp_y/ds = w2 * grad(c^{-2})_y
    d_etat[5] = CONST[4]**2 * grad_c_2[2](x, y, z, CONST, c) # dp_z/ds = w2 * grad(c^{-2})_z

    d_etat[6] = 2 * CONST[4] * (c(x, y, z))**(-2) # dt/ds = 2w c^{-2}

    if (np.linalg.norm(np.array([px, py])) > CONST[7]):
        d_etat[7] = ((2 * c(x, y, z)**-2) * pz * (py * grad_c[0](x, y, z, CONST, c) - px * grad_c[1](x, y, z, CONST, c))
                        / (px**2 + py**2)) # alpha1_dot
    else:
        # print(f"CAS LIMITE EN ALPHA ATTEINT")
        d_etat[7] = 0 # cas limite

    if (np.linalg.norm(np.array([py, pz])) > CONST[7]):
        d_etat[8] = ((2 * c(x, y, z)**-2) * px * (pz * grad_c[1](x, y, z, CONST, c) - py * grad_c[2](x, y, z, CONST, c))
                    / (py**2 + pz**2)) # alpha2_dot
    else:
        # print(f"CAS LIMITE EN ALPHA ATTEINT")
        d_etat[8] = 0 # cas limite

    if (np.linalg.norm(np.array([pz, px])) > CONST[7]):
        d_etat[9] = ((2 * c(x, y, z)**-2) * py * (px * grad_c[2](x, y, z, CONST, c) - pz * grad_c[0](x, y, z, CONST, c))
                    / (pz**2 + px**2)) # alpha3_dot
    else:
        # print(f"CAS LIMITE EN ALPHA ATTEINT")
        d_etat[9] = 0 # cas limite

    t_new,e_1_new,e_2_new = bcr(etat, CI[8], CI[7][4])
    S = Hess_c_n (c, CONST[8], x, y, z, e_1_new, e_2_new)

    d_etat[10] = (2*CONST[4])/c(x,y,z)*(S[0,0] - c(x,y,z)* (M_11**2 + M_12**2)) #calcul de dM #M_UU,s = -c^-2 c_uu - c(M_uu^2 + M_uv^2)*2 w / c 
    d_etat[13] = (2*CONST[4])/c(x,y,z)*(S[1,1] - c(x,y,z)* (M_22**2 + M_12**2)) #M_vv,s = -c^-2 c_vv - c(M_uv^2 + M_vv^2) )*2 w / c
    d_etat[11] = (2*CONST[4])/c(x,y,z)*(S[0,1] - c(x,y,z)* M_12*(M_22 + M_11)) #M_uv,s = -c^-2 c_uv - cM_uv(M_uu^2 + M_vv^2))*2 w / c
    d_etat[12] = (2*CONST[4])/c(x,y,z)*(S[0,1] - c(x,y,z)* M_12*(M_22 + M_11)) #M_uv,s = (-c^-2 c_uv - cM_uv(M_uu^2 + M_vv^2)) 2 w / c

    d_etat[14] = (2 * CONST[4])*(M_11 + M_22) # df/ds = 2*w*tr(M)
    d_etat[15] = 2*CONST[4]/c(x,y,z)

    d_etat[16] = 2*CONST[4]*c(x,y,z)*(M_11+M_22)

    return d_etat

# renvoie l'état à l'étape d'après
def Runge_Kutta_etape(etat, func, CONST, c, grad_c_2, grad_c, CI):
    k1 = func(etat, CONST, c, grad_c_2, grad_c, CI)
    k2 = func(etat.copy() + k1 * CONST[0]/2, CONST, c, grad_c_2, grad_c, CI)
    k3 = func(etat.copy() + k2 * CONST[0]/2, CONST, c, grad_c_2, grad_c, CI)
    k4 = func(etat.copy() + k3 * CONST[0], CONST, c, grad_c_2, grad_c, CI)
    return etat.copy() + (k1 + 2*k2 + 2*k3 + k4) * CONST[0] / 6




# CI = [nb_rayon, X_0, Y_0, Z_0, P_x_0, P_y_0, P_z_0 (de taille nb_rayon), 
#       CONST, c, grad_c_2, grad_c, id_thread, M initiale, Amplitude initiale en decibel,Id_rayon, detjac]
def main(CI):
    nb_etape_max = round(CI[7][5]/CI[7][0]) # S_SPAN/ds, nombre d'étape de simulation
                                            # du modèle
    c = CI[8]
    with open(f'data/data{CI[11]}', 'w') as data:
        for id_rayon in range(CI[0]):
            etat = np.array([CI[1][id_rayon], CI[2][id_rayon], CI[3][id_rayon], # q
                            CI[4][id_rayon], CI[5][id_rayon], CI[6][id_rayon],  # p
                            0,                                                  # t
                            0, 0, 0,                                            # alpha
                            CI[12][0,0], CI[12][1,0], CI[12][0,1], CI[12][1,1],0, 0, 0]) #M_11,M_12,M_12,M_21, fonction F, sigma , det(jacob)                                
            
            rays = [etat] #? utilité/nécessaire ?
            

            # Enregistrement des CIw
            data.write(f'{etat[0]} {etat[1]} {etat[2]} ') # x y z
            data.write(f'{etat[6]} ')                     # temps
            data.write(f'{CI[13]} ') #Amplitude initial
            data.write(f'{etat[15]} ') #Sigma initial
            data.write(f'{etat[16]} ') # log(detJacobienne)
            t, e1, e2 = bcr(etat, CI[8], CI[7][4])

            data.write(f'{int(0)}') # est_suspect init
            data.write(';')


            lam_moyen_prev = (CI[12][0,0] + CI[12][1,1])/2
            for i in range(1, nb_etape_max): 
                res = Runge_Kutta_etape(rays[-1], f_p, CI[7], CI[8], CI[9], CI[10], CI)
                if res[2] > 0:
                    break # on arrete la simulation à la surface 
                rays.append(res.copy())
                etat = res

                amplitude_decibel = (-10/(math.log(10.0)))*etat[14] + 10 * np.log10(c(etat[0], etat[1], etat[2])/ c(CI[1][id_rayon], CI[2][id_rayon], CI[3][id_rayon])) + CI[13]
                # if(i%500 == 0):
                    # print(f"Rayon: {id_rayon + 1} au temps {etat[6]} avec une amplitude: {amplitude_decibel} avec un abscisse cruviligne de {etat[15]}")
                if(math.isnan(amplitude_decibel)):
                    print("Amplitude is Nan")
                    break
                # Enregistrement         
                data.write(f'{etat[0]} {etat[1]} {etat[2]} ') # x y z
                data.write(f'{etat[6]} ')                     # temps
                data.write(f'{amplitude_decibel} ')         #Decibel 
                data.write(f'{etat[15]} ')         #Sigma   

                # Caustiques
                # M11 = etat[12]
                # M22 = etat[14]
                # M12 = etat[13]

                M11 = etat[10]
                M12 = etat[11]
                M22 = etat[13]

                sigma = etat[15]

                # Calcul du det de la jacobienne CI
                #print(etat[16])


                # Réglage léger : seuil de divergence + saut brusque entre deux points enregistrés
                # SEUIL = 2
                # SAUT_MAX = 0.02
                
                # lam_moy = 0.5 * (M11 + M22)  #problème entre M et M-1 ???


                # saut = np.zeros_like(lam_moy, dtype=float)
                # saut = np.abs(lam_moy - lam_moyen_prev)

                # est_suspect = (~np.isfinite(lam_moy)) | (np.abs(lam_moy) > SEUIL) | (saut > SAUT_MAX)

                # if i%1000 ==0:
                #     print(etat[16])
                # data.write(f'{etat[16]} ') # log(detJacobienne)
                # data.write(f'{int(0)}')

                # if est_suspect : 
                #     print(lam_moy, M11 * M22 - M12**2)
                #     break

                # lam_moyen_prev = lam_moy
                

                data.write(';')

            data.write('\n')




if __name__ == "__main__":
    debut = time.time()
    main(CI())
    fin = time.time()


    print(f'Durée : {fin-debut:.3}s')

