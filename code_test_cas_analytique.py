import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import scipy.integrate as itg
import math 

#############################################################################
###          Données pour le  calcul numérique de la propagation          ###
#############################################################################

ds = 5e-5
dx = 1e-8
dy = 1e-8
dz = 1e-8
w  = 6e5
epsilon = 5e-5

S_SPAN = 7
NB_FRONT_D_ONDE = 3
NB_RAYON_AFFICHE = 25
PAS_AFFICHAGE = 500

nb_ray = 1000
Prof_Z = np.linspace( 0, -2000, 10000 )  
Abs_curv = np.linspace(0,0.05, nb_ray)



def c_2(x, y, z):
    # return c(-z)**-2
    return (1-epsilon*z)

Profil_célérité = [ (c_2(0,0,z))**(-1/2) for z in Prof_Z]

###################################################################################
### Profil de célérité à gradient constant vers le bas, et plan initial à -pi/4 ###
###################################################################################


#__________________________________________________________________________________
## Résolution analytique

def position_impulsion(
            x_0, s) :
    
    x = x_0 + np.sqrt(2)*w*np.sqrt(1+epsilon*x_0)*s
    z = -x_0 + np.sqrt(2)*w*np.sqrt(1+epsilon*x_0)*s - (w**2)*epsilon*s**2
    ksi = w/(np.sqrt(2))*np.sqrt(1+epsilon*x_0)
    zeta = w/(np.sqrt(2))*np.sqrt(1+epsilon*x_0) -(w**2)*epsilon*s

    return [x,z,ksi,zeta]

def Mat_N(
        x_0, s) :
    
    n11 = 2*(w**2)*epsilon*((w/np.sqrt(2))*np.sqrt(1+epsilon*x_0)- (w**2)*epsilon*s)
    n12 = (w**2)*epsilon*(-1 +(w*epsilon/np.sqrt(2))*(1/np.sqrt(1+epsilon*x_0))*s)
    n22 = -(((w**2)*(epsilon**2)/2)/(1+epsilon*x_0))*s

    return [[n11,n12],[n12,n22]]

def Mat_M(
        x_0, s): # La matrice M est l'inverse de N
    
    N = np.array(Mat_N(x_0, s))
    det = N[0, 0]*N[1, 1] - N[0, 1]*N[1, 0]

    return (1/det) * np.array([[ N[1, 1], -N[0, 1]],
                               [-N[1, 0],  N[0, 0]]])

def position_caustique_analytique(x_0) : 

    s_prim = (1/(np.sqrt(2)*w*epsilon)*(-1 + np.sqrt(5))*np.sqrt(1+ epsilon*x_0))

    return [position_impulsion(x_0,s_prim)[0],position_impulsion(x_0,s_prim)[1]]


def droite(
        x_longueur = 1/epsilon,
        alpha = np.pi/4,
        z_0 = 0,
        N = nb_ray):
    
    x = np.linspace(0, x_longueur, N)
    y = np.zeros(N)
    z = z_0 + np.tan(-alpha) * x
    return x, y, z

#_______________________________________________________________________________________
## Calcul des rayons et du front d'onde

rays = []
for x in droite()[0] :
    X_r = []
    Z_r = []
    for s in Abs_curv :
        X_r.append(position_impulsion(x,s)[0])
        Z_r.append(position_impulsion(x,s)[1])
    rays.append([X_r,Z_r])



#############################################################################
##                Implémentation prévision caustique                       ##
#############################################################################

"""
_______________________________

Ce que le programme fait :
  1. Calcul de la valeur propre moyenne de N à chaque pas.
  2. Valeur propre moyenne en fonction de sigma -> graphe 1
  3. Repère les rayons "suspects" (valeur propre moyenne très négative
     ou non finie).
  4. Même chose, en fonction de z, pour les rayons suspects
     seulement -> graphe 2
  5. Affiche dans la console la profondeur z où chaque rayon devient suspect.

Données d'entrée :
  sigma_list[i] : tableau 1D, les valeurs de sigma du rayon i
  z_list[i]     : tableau 1D, les valeurs de z du rayon i (même taille)
  M_list[i]     : tableau de forme (n, 2, 2), la matrice N à chaque pas

"""

# _____________________________________________________________________________
# 1. Mise en place des conditions de résolution

# Les rayons (rays) et les matrices (Matrices_complètes) ont été construits avec
# la même boucle sur droite()[0] : le rayon i correspond donc au même x_0 dans les deux.
  

x0 = droite()[0][0] # On prend la première condition initiale en x de la droite
# print(x0) # test de format
Positions = Abs_curv

# Calcul des hessiennes de la phase le long des rayons
Matrices_M_le_long_des_rayons=[] 
for s in Abs_curv :
    Matrices_M_le_long_des_rayons.append(Mat_M(x0,s)) # matrice M donnée par l'équation de ricatti 


Profondeurs= rays[0][1] # liste des profondeurs des célérités de la liste Célérité
sigma_0=Positions[0]
X=rays[0][0]
Y=np.zeros(len(X))


# sigma : l'abscisse Abs_curv, identique pour tous les rayons
sigma_list = [np.asarray(Abs_curv, dtype=float) for i in range(nb_ray)]

# z : rays[i][1] contient les z (négatifs) ; ATTENTION on passe en profondeur POSITIVE (-z)
z_list = [-np.asarray(rays[i][1], dtype=float) for i in range(nb_ray)]

# M : Matrices_complètes[i] = liste des matrices Mat_M(x_0, s) du rayon i
M_list = [np.asarray(Matrices_M_le_long_des_rayons[i], dtype=float) for i in range(nb_ray)]

# Vérification des tailles
for i in range(nb_ray):
    n = len(sigma_list[i])
    assert len(z_list[i]) == n and M_list[i].shape == (n, 2, 2), \
        "rayon " + str(i) + " : tailles incohérentes"



#______________________________________________________________________________
# 2. Calcul de la jacobienne associée à un rayon

def integrale_eq67(
            sigma_0,
            sigma_f,
            profondeurs,
            positions,
            liste_M
            ):
    
    Z = profondeurs
    #s = sigma(X,Y,Z)
    v = [c_2(0,0,-prof) for prof in Z]
    S_riemann_d=0
    abcisse=sigma_0

    for i in range(len(Z)):

        if abcisse>sigma_f:
            break

        else :
            S_riemann_d+=(v[i]*2)*( liste_M[i][0][0]+ liste_M[i][1][1] )*ds
            abcisse=positions[i]

    return(S_riemann_d)

Intégrales=[]
for abcisse_s in Positions :
    Intégrales.append(integrale_eq67(
                            sigma_0,
                            abcisse_s,
                            Profondeurs,
                            Positions,
                            Matrices_M_le_long_des_rayons)
                            )

#print(integrale_eq67(0, 0.02, Profondeurs, Positions, Matrices_M_le_long_des_rayons)) # test de calcul



# _______________________________________________________________________________
# 3. Définition du seuil
# _______________________________
# Un rayon est "suspect" quand sa valeur propre moyenne descend sous -SEUIL.

SEUIL = 3.0  #à regler avec des tests


# ________________________________________________________________________________
# 4. Calcul de la valeur propre moyenne pour chaque rayon


lam_moy_list = []   # on y range, pour chaque rayon, le tableau de valeurs
for i in range(nb_ray):
    N = M_list[i]
    lam_moy = 0.5 * (M[:, 0, 0] + M[:, 1, 1]) / (M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1]**2)    
    lam_moy_list.append(lam_moy)


# __________________________________________________________________________________
# 5. Repérage des rayons suspects

suspects = []        # numéros des rayons suspects
Point_début = {}         # pour chaque rayon suspect : indice du premier point suspect

for i in range(nb_ray):
    lam_moy = lam_moy_list[i]

    # Un point est suspect s'il est NaN (le calcul a explosé) ou si la valeur propre moyenne est sous -SEUIL.
    point_suspect = np.isnan(lam_moy) | (lam_moy > SEUIL)

    # np.flatnonzero donne les indices des points suspects
    indices = np.flatnonzero(point_suspect)

    if len(indices) > 0:                 # au moins un point suspect
        suspects.append(i)
        Point_début[i] = indices[0]          # le premier, c'est-à-dire le plus tôt


##############################################################################
###                            AFFICHAGE                                   ###
##############################################################################

#____________________________________________________________________________
# 1. Affichage de la Jacobienne 
plt.plot(Positions,
         Intégrales,
         label = 'Evolution de la jacobienne le long du rayon',
         c='r')
plt.legend()
plt.show()
plt.savefig('Evolution de la jacobienne le long du rayon', dpi = 130)
plt.clf()

#_________________________________________________________________________________
# 2. Tracé de la condition initiale
X_0 = droite()[0]
Z_0 = droite()[2]

plt.plot(X_0,
         Z_0,
        label = "Surface initiale",
        c = 'r')

#_________________________________________________________________________________
# 3. Tracé des rayons
for i in range(len(rays)) : 
    plt.plot(rays[i][0],rays[i][1], alpha = 0.5)


#_______________________________________________________________________________
# 4. Tracé de l'enveloppe

kostik_X = [position_caustique_analytique(x)[0] for x in droite()[0]]
kostik_Z = [position_caustique_analytique(x)[1] for x in droite()[0]]

plt.scatter(
    kostik_X,
    kostik_Z,
    color="tab:blue",
    s=5,
    zorder=3,
    label=" Caustique : enveloppe des rayons ")

#_______________________________________________________________________________
# 5. Affichage

plt.ylabel(' Profondeur ')
plt.title('Tracé de rayons dans le cas du profil de c à gradient constant' )
plt.legend()
plt.savefig('Tracé_analytique_et_caustique',dpi=130)
plt.show()
plt.savefig('Tracé_des_rayons_2D', dpi = 130)

    

#_______________________________________________________________________________
# 6. Graphe 1 : valeur propre moyenne en fonction de sigma (tous les rayons)

plt.figure(figsize=(8, 5))
for i in range(nb_ray):
    plt.plot(sigma_list[i], lam_moy_list[i], label="rayon " + str(i))

plt.axhline(SEUIL, color="black", linestyle="--", label="seuil")  # ligne du seuil
plt.yscale("symlog", linthresh=1)   # échelle log qui accepte les valeurs négatives
plt.xlabel("sigma")
plt.ylabel("valeur propre moyenne  tr(N)/2")
plt.title("Graphe 1 : tous les rayons")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("graphe1_sigma.png", dpi=130)   # enregistre l'image


#_______________________________________________________________________________
# 7. Graphe 2 : valeur propre moyenne en fonction de z (rayons suspects)

plt.figure(figsize=(8, 5))
for i in suspects:
    plt.plot(z_list[i], lam_moy_list[i], label="rayon " + str(i))
    # point rouge au premier point suspect : c'est la "profondeur d'apparition"
    k = Point_début[i]
    plt.plot(z_list[i][k], lam_moy_list[i][k], "ro")

plt.axhline(SEUIL, color="black", linestyle="--", label="seuil")
plt.yscale("symlog", linthresh=1)
plt.xlabel("z (profondeur)")
plt.ylabel("valeur propre moyenne  tr(N)/2")
plt.title("Graphe 2 : rayons suspects, en fonction de z")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("graphe2_z.png", dpi=130)


#_______________________________________________________________________________
# 8. Résultat écrit : Profodeur d'apparition

print("Rayons suspects :", suspects)
print("rayon | sigma_debut | z_debut")
for i in suspects:
    k = Point_début[i]
    print(i, "|", round(sigma_list[i][k], 3), "|", round(z_list[i][k], 3))

if len(suspects) > 0:
    z_min = min(z_list[i][Point_début[i]] for i in suspects)
    print("Profondeur d'apparition (la plus petite) : z =", round(z_min, 3))

plt.show() 




