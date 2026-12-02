import numpy as np
#from afficher_rayon import afficher_rayons_with_BCR
from conditions_initiales import CI
import sys
import time 
import math
import matplotlib.pyplot as plt
import atexit

import plotly.graph_objects as go
from plotly.colors import qualitative
# ________________________________________________________________________________________________________________________________

# --- Paramètres du tracé des valeurs propres de M (caustiques) ---
SEUIL_CAUSTIQUE = -50.0   # si lam_min passe sous ce seuil, on déclare une caustique
YMIN, YMAX = -60, 5       # fenêtre verticale du graphe

# Stockage global, rempli dans main() : une entrée par rayon
# VP_RAYONS[id_rayon] = {'sigma': [...], 'lam_min': [...], 'lam_max': [...],
#                        'caustique': (sigma, lam_min) ou None}
# Défini ici, au niveau du module, pour ne pas être réinitialisé à chaque pas de RK4
VP_RAYONS = {}


def tracer_valeurs_propres():
    """Trace lam_min(sigma) et lam_max(sigma) pour tous les rayons simulés (Plotly)."""
    fig = go.Figure()
    palette = qualitative.Plotly   # liste de couleurs, réutilisée en boucle s'il y a plus de rayons que de couleurs

    for id_rayon, donnees in VP_RAYONS.items():
        sigma = np.array(donnees['sigma'])
        lam_min = np.array(donnees['lam_min'])
        lam_max = np.array(donnees['lam_max'])

        # On retire les points non finis : le RK4 peut diverger (inf ou nan) près de la caustique
        ok = np.isfinite(sigma) & np.isfinite(lam_min) & np.isfinite(lam_max)
        sigma, lam_min, lam_max = sigma[ok], lam_min[ok], lam_max[ok]
        if len(sigma) == 0:
            continue

        # Une couleur par rayon : on revient au début de la palette avec le modulo
        couleur = palette[id_rayon % len(palette)]
        groupe = f'rayon{id_rayon}'   # legendgroup : cliquer sur la légende cache/montre lam_min ET lam_max ensemble

        # Trait plein : lam_min, c'est lui qui part vers -inf à la caustique
        fig.add_trace(go.Scatter(
            x=sigma, y=lam_min, mode='lines',
            name=f'rayon {id_rayon + 1}',
            line=dict(color=couleur),
            legendgroup=groupe,
            hovertemplate='σ = %{x:.4g}<br>λ_min = %{y:.4g}<extra>rayon ' + str(id_rayon + 1) + '</extra>',
        ))

        # Pointillés : lam_max, même couleur, semi-transparent, sans entrée de légende propre
        fig.add_trace(go.Scatter(
            x=sigma, y=lam_max, mode='lines',
            name=f'rayon {id_rayon + 1} (λ_max)',
            line=dict(color=couleur, dash='dash', width=1),
            opacity=0.5,
            legendgroup=groupe,
            showlegend=False,   # la légende ne montre que lam_min, mais le clic agit sur les deux (legendgroup)
            hovertemplate='σ = %{x:.4g}<br>λ_max = %{y:.4g}<extra>rayon ' + str(id_rayon + 1) + '</extra>',
        ))

        # Marqueur à l'endroit où le seuil de caustique a été franchi
        if donnees['caustique'] is not None:
            sigma_c, lam_c = donnees['caustique']
            fig.add_trace(go.Scatter(
                x=[sigma_c], y=[lam_c], mode='markers',
                marker=dict(color=couleur, size=9, symbol='circle'),
                legendgroup=groupe,
                showlegend=False,
                hovertemplate='caustique<br>σ = %{x:.4g}<br>λ_min = %{y:.4g}<extra></extra>',
            ))

    # Ligne horizontale à 0 : en dessous, la section du faisceau est en train de converger
    fig.add_hline(y=0, line=dict(color='black', width=0.5))

    fig.update_layout(
        title='Valeurs propres de M(σ) (plein : λ<sub>min</sub>, pointillés : λ<sub>max</sub>)',
        xaxis_title='abscisse curviligne σ',
        yaxis_title='valeurs propres de M',
        yaxis=dict(range=[YMIN, YMAX]),   # on fixe la fenêtre, sinon l'échelle est écrasée par la divergence
        template='plotly_white',
        legend=dict(title='Rayons'),
    )
    fig.show()   # ouvre le graphe dans le navigateur (ou en ligne dans un notebook)
    # ____________________________________________________________________________________________________________________________________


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
                
                # lam_moy = 0.5 * (M11 + M22)/(M11*M22-M21**2)  #problème entre M et M-1 ???


                # saut = np.zeros_like(lam_moy, dtype=float)
                # saut = np.abs(lam_moy - lam_moyen_prev)

                # est_suspect = (~np.isfinite(lam_moy)) | (np.abs(lam_moy) > SEUIL) | (saut > SAUT_MAX)

                if i%1000 ==0:
                    print(etat[16])
                data.write(f'{etat[16]} ') # log(detJacobienne)
                data.write(f'{int(0)}')

                # if est_suspect : 
                #     print(lam_moy, M11 * M22 - M12**2)
                #     break

                # lam_moyen_prev = lam_moy
                # ===================== Caustiques =====================
                # Valeurs propres de M (symétrique 2x2) le long de chaque rayon

                
                # SEUIL_CAUSTIQUE = - 50.0   # lambda_min en dessous => on considère qu'on est à la caustique
                # YMIN, YMAX = -60, 5       # fenêtre d'affichage du graphe

                # if 'VP_RAYONS' not in globals():
                #     VP_RAYONS = {}

                #     def _trace_valeurs_propres():
                #         fig, ax = plt.subplots(figsize=(10, 6))
                #         for idr, d in VP_RAYONS.items():
                #             s = np.array(d['sigma'])
                #             l_min = np.array(d['lam_min'])
                #             l_max = np.array(d['lam_max'])
                #             ok = np.isfinite(s) & np.isfinite(l_min) & np.isfinite(l_max)
                #             s, l_min, l_max = s[ok], l_min[ok], l_max[ok]
                #             if len(s) == 0:
                #                 continue
                #             line, = ax.plot(s, l_min, label=f'rayon {idr+1}')            # λ_min -> -inf
                #             ax.plot(s, l_max, '--', color=line.get_color(), alpha=0.5)   # λ_max en pointillés
                #             if d['caustique'] is not None:
                #                 ax.plot(d['caustique'][0], d['caustique'][1], 'o',
                #                         color=line.get_color())
                #         ax.axhline(0, color='k', lw=0.5)
                #         ax.set_ylim(YMIN, YMAX)
                #         ax.set_xlabel(r'abscisse curviligne $\sigma$')
                #         ax.set_ylabel(r'valeurs propres de $M$')
                #         ax.set_title(r'Évolution des valeurs propres de $M(\sigma)$ (trait plein : $\lambda_{min}$, pointillés : $\lambda_{max}$)')
                #         ax.grid(True, alpha=0.3)
                #         ax.legend(fontsize=8, ncol=2)
                #         plt.tight_layout()
                #         plt.show()

                #     atexit.register(_trace_valeurs_propres)

                # d = VP_RAYONS.setdefault(id_rayon, {'sigma': [], 'lam_min': [], 'lam_max': [], 'caustique': None})

                # M11 = etat[10]
                # M12 = etat[11]
                # M22 = etat[13]
                # sigma = etat[15]

                # # valeurs propres d'une matrice symétrique 2x2 (formule exacte)
                # moy = 0.5 * (M11 + M22)
                # ray = np.sqrt((0.5 * (M11 - M22))**2 + M12**2)
                # lam_min = moy - ray
                # lam_max = moy + ray

                # d['sigma'].append(sigma)
                # d['lam_min'].append(lam_min)
                # d['lam_max'].append(lam_max)

                # # détection de la première caustique sur ce rayon
                # if d['caustique'] is None and lam_min < SEUIL_CAUSTIQUE:
                #     d['caustique'] = (sigma, lam_min)
                #     print(f"Rayon {id_rayon+1} : caustique détectée à sigma = {sigma:.4g} (lambda_min = {lam_min:.3g})")
                # # ======================================================
                
# ______________________________________________________________________________________________
===================== Caustiques =====================
                Même lecture que dans f_p : M11 = etat[10], M12 = etat[11], M22 = etat[13], sigma = etat[15]
                M11 = etat[10]
                M12 = etat[11]   # M est symétrique, donc M12 = M21 (d_etat[11] et d_etat[12] sont identiques)
                M22 = etat[13]
                sigma = etat[15]

                Valeurs propres d'une matrice symétrique 2x2 : formule exacte, pas besoin de np.linalg.eigh
                  lambda = (M11 + M22)/2  ±  sqrt( ((M11 - M22)/2)^2 + M12^2 )
                Le terme sous la racine est toujours >= 0, donc les valeurs propres sont réelles
                moyenne = 0.5 * (M11 + M22)
                demi_ecart = np.sqrt((0.5 * (M11 - M22))**2 + M12**2)
                lam_min = moyenne - demi_ecart   # c'est elle qui plonge vers -inf quand det J -> 0
                lam_max = moyenne + demi_ecart

                # On range les valeurs dans l'entrée du rayon courant ;
                # setdefault crée l'entrée vide au premier passage, puis la renvoie telle quelle ensuite
                donnees = VP_RAYONS.setdefault(id_rayon, {'sigma': [], 'lam_min': [], 'lam_max': [], 'caustique': None})
                donnees['sigma'].append(sigma)
                donnees['lam_min'].append(lam_min)
                donnees['lam_max'].append(lam_max)

                # Détection de la première caustique du rayon : lam_min -> -inf
                # (la condition 'is None' garantit qu'on ne la signale qu'une seule fois par rayon)
                if donnees['caustique'] is None and lam_min < SEUIL_CAUSTIQUE:
                    donnees['caustique'] = (sigma, lam_min)
                    print(f"Rayon {id_rayon + 1} : caustique à sigma = {sigma:.4g} (lam_min = {lam_min:.3g})")
                    # break   # <-- à décommenter pour arrêter le rayon à la caustique (après, le RK4 n'a plus de sens physique)
                # ======================================================
# ______________________________________________________________________________________________
                data.write(';')

#             data.write('\n')


if __name__ == "__main__":
    debut = time.time()
    main(CI())
    fin = time.time()


    print(f'Durée : {fin-debut:.3}s')
    tracer_valeurs_propres()   # <-- ajout : le tracé se fait une fois la simulation terminée

