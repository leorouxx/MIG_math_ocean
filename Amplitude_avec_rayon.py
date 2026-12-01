import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import scipy.integrate as itg
import sys
import math

from profil_celerite import ProfilCelerite
c = ProfilCelerite.from_csv("celerite_c2.csv")

ds = 5e-6
dx = 1e-8
dy = 1e-8
dz = 1e-8
w  = 6e5
epsilon = 5e-5
S_SPAN = 0.03
NB_RAYON = 5
NB_FRONT_D_ONDE = 1
NB_RAYON_AFFICHE = 4
PAS_AFFICHAGE = 50
norm_p_min=1e-10

# Used to check if every vector of the BCR is sain. 
debug = False

def c_2(x, y, z):
    #print(c(-z)**-2)
    return c(-z)**(-2)

def c_0(x, y, z):
    return c(-z)

# df/dx (x,z)
def gradx(f, x, y, z):
    return (f(x+dx, y, z) - f(x, y, z))/dx

def grady(f, x,y,z):
    return (f(x, y+dy, z) - f(x, y, z))/dy

def gradz(f, x,y,z):
    return (f(x, y, z+dz) - f(x, y, z))/dz

def etape(X, Y, Z, c_2, i):
    X[i] = 2 * X[i-1] - X[i-2] + 2 * w**2 * gradx(c_2, X[i-2], Y[i-2], Z[i-2]) * ds**2
    Y[i] = 2 * Y[i-1] - Y[i-2] + 2 * w**2 * grady(c_2, X[i-2], Y[i-2], Z[i-2]) * ds**2
    Z[i] = 2 * Z[i-1] - Z[i-2] + 2 * w**2 * gradz(c_2, X[i-2], Y[i-2], Z[i-2]) * ds**2

# renvoie l'étape d'après
def Runge_Kutta_etape(R_n, func):
    k1 = func(R_n.copy())
    k2 = func(R_n.copy() + k1 * ds/2)
    k3 = func(R_n.copy() + k2 * ds/2)
    k4 = func(R_n.copy() + k3 * ds)
    return R_n.copy() + (k1 + 2*k2 + 2*k3 + k4) * ds / 6

def temps(X,Y,Z,c_2):
    T = np.zeros(np.shape(X))
    for i in tqdm(range(len(X)-1)):
        T[i+1] = T[i] + 2 * w * c_2(X[i+1],Y[i+1],Z[i+1]) * ds      #*((X[i+1]-X[i])**2 + (Y[i+1]-Y[i])**2 + (Z[i+1]-Z[i])**2)**0.5)
    return np.array(T)


def sigma(X,Y,Z):
    sig = [np.zeros(np.shape(X[0]))]
    for i in tqdm(range(len(X)-1)):
        sig.append(sig[-1]+ ((X[i+1]-X[i])**2 + (Y[i+1]-Y[i])**2 + (Z[i+1]-Z[i])**2)**0.5)
    return np.array(sig)

def theta(X,Y,Z, tau):
    th = [np.zeros(np.shape(X[0]))] # \theta_0 = 0
    for i in tqdm(range(len(X)-3)): # tau est de taille -3
        th.append(th[-1]+ tau[i]*((X[i+1]-X[i])**2 + (Y[i+1]-Y[i])**2 + (Z[i+1]-Z[i])**2)**0.5) # d(sigma) = ((X[i+1]-X[i])**2 + (Y[i+1]-Y[i])**2 + (Z[i+1]-Z[i])**2)**0.5
    return np.array(th)

# renvoie le front t=t
def front_d_onde(X,Y,Z,Temps, t):
    indices = np.zeros(len(Temps[0]),dtype=int)
    plus_proche = abs(Temps[0]-t)
    
    for i in range(len(Temps)):
        indices[abs(Temps[i]-t) < plus_proche] = i
        plus_proche[abs(Temps[i]-t) < plus_proche] = abs(Temps[i]-t)[abs(Temps[i]-t) < plus_proche]
        

    return (np.array([X[indices[i], i] for i in range(len(indices))]),
            np.array([Y[indices[i], i] for i in range(len(indices))]), 
            np.array([Z[indices[i], i] for i in range(len(indices))]))

# dR/ds = equation(R)
def equation(R): # R = [x, y, z, px, py, pz, t]
    dR=[2 * R[3], 2 * R[4], 2 * R[5]] #2*p = q_dot

    x, y, z = R[0], R[1], R[2]
    dR.append(w**2 * gradx(c_2, x, y, z))# p_dot
    dR.append(w**2 * grady(c_2, x, y, z))
    dR.append(w**2 * gradz(c_2, x, y, z))

    dR.append(2 * w * c_2(x, y, z)) # t_dot
    return np.array(dR)

def sphere(center = (0, 0, -2000), radius = 10, Nphi=10, Ntheta=20, phi0 = 0, phi1=np.pi, theta=2*np.pi):
    phi = np.linspace(phi0, phi1, Nphi)
    theta = np.linspace(0, theta, Ntheta)

    phi, theta = np.meshgrid(phi, theta)

    phi = phi.reshape(Nphi*Ntheta)
    theta = theta.reshape(Nphi*Ntheta)

    x = center[0] + radius * np.sin(phi) * np.cos(theta)
    y = center[1] + radius * np.sin(phi) * np.sin(theta)
    z = center[2] + radius * np.cos(phi)

    px = -w * (x - center[0])/(radius * c_0(x, y,z))
    py = -w * (y - center[1])/(radius * c_0(x, y,z))
    pz = -w * (z - center[2])/(radius * c_0(x, y,z))

    return (x,y,z, px, py, pz) 

def plan(x_largeur=10,y_largeur=10, centre=(0,0), z_0=-2000, N=10):
    x_0 = np.linspace(centre[0]-x_largeur/2, centre[0]+x_largeur/2, N)
    y_0 = np.linspace(centre[1]-y_largeur/2, centre[1]+y_largeur/2, N)
    x,y = np.meshgrid(x_0,y_0)
    z = z_0 + np.zeros(N*N)
    return x.reshape(N*N), y.reshape(N*N), z

def derivee_alpha0(var_alpha): # x1 = x, x2 = y
    x, y, z, p1, p2, p3 = var_alpha[0], var_alpha[1], var_alpha[2], var_alpha[3], var_alpha[4], var_alpha[5]
    d_alpha = [2*p1, 2*p2, 2*p3, w**2 * gradx(c_2, x, y, z), w**2 * grady(c_2, x, y, z), w**2 * gradz(c_2, x, y ,z)]
    d_alpha.append( (2 * c_2(x, y, z)) * p3 * (p2 * gradx(c_0, x, y, z) - p1 * grady(c_0, x, y, z))
                    / (p1**2 + p2**2)) 
    return np.array(d_alpha)

def derivee_alpha1(var_alpha): # x1 = y, x2 = z
    x, y, z, p3, p1, p2 = var_alpha[0],var_alpha[1],var_alpha[2],var_alpha[3],var_alpha[4],var_alpha[5]
    d_alpha = [2*p2, 2*p3, 2*p1, w**2 * grady(c_2, x, y, z), w**2 * gradz(c_2, x, y, z), w**2 * gradx(c_2, x, y ,z)]
    d_alpha.append( (2 * c_2(x, y, z)) * p3 * (p2 * grady(c_0, x, y, z) - p1 * gradz(c_0, x, y, z))
                    / (p1**2 + p2**2))     
    return np.array(d_alpha)

def derivee_alpha2(var_alpha): #x1 = z, x2 = x
    x,y,z,p2,p3,p1=var_alpha[0],var_alpha[1],var_alpha[2],var_alpha[3],var_alpha[4],var_alpha[5]
    d_alpha = [2*p3, 2*p1, 2*p2, w**2 * gradz(c_2, x, y, z), w**2 * gradx(c_2, x, y, z), w**2 * grady(c_2, x, y ,z)]
    d_alpha.append( (2 * c_2(x, y, z)) * p3 * (p2 * gradz(c_0, x, y, z) - p1 * gradx(c_0, x, y, z))
                    / (p1**2 + p2**2))     
    return np.array(d_alpha)

def alpha(base_nb, der_alpha, sum_impulse, coord_ray, ind, BCR_new, BCR_n_1): # base_nb choisit la permutation de la base cartésienne de départ
    if  sum_impulse < norm_p_min: # cas limite
        BCR_new[base_nb,ind]= BCR_n_1[base_nb,ind]
        raise SystemError 
    else :
        ray_bcr = np.array([coord_ray[0], 
                            coord_ray[1], 
                            coord_ray[2], 
                            coord_ray[3], 
                            coord_ray[4],
                            coord_ray[5], 
                            BCR_n_1[base_nb, ind]])
        
        BCR_new[base_nb, ind] = Runge_Kutta_etape(ray_bcr, der_alpha)[6]
    
def impulse_for_new_base(num_sum_p2_max, p): 

    return (p[(0 + num_sum_p2_max)%3], 
            p[(1 + num_sum_p2_max)%3], 
            p[(2 + num_sum_p2_max)%3])

def calcul_new_base(x, y, z, p1, p2, p3, angle_alpha):

    racine = np.linalg.norm(np.array([p1, p2]))
    eps1 = (c_0(x, y, z)/w) * np.array([ p1 * p3 / racine, 
                                         p2 * p3 / racine, 
                                         -racine ])

    eps2 = np.array([ -p2 / racine, p1 / racine, 0])

    e1 = np.cos(angle_alpha)*eps1 - np.sin(angle_alpha)*eps2 #e1
    e2 = np.sin(angle_alpha)*eps1 + np.cos(angle_alpha)*eps2 #e2

    p = np.array([p1, p2, p3])
    t = p/np.linalg.norm(p)

    return t, e1, e2



def base_centree_rayon(R_n, BCR_n_1):

    BCR_new = np.zeros_like(BCR_n_1) #12, NB_RAYON

    for ind in range(len(R_n[0, :])):  #ind est l'indice du rayon
        coord_ray = R_n[:, ind]  #PREND LES COORDONNÉES DU RAYON D'INDICE IND
        x, y, z = coord_ray[0], coord_ray[1], coord_ray[2]

        p = coord_ray[3:6]
        px, py, pz = coord_ray[3], coord_ray[4], coord_ray[5]

        sum_p2=[np.linalg.norm(p[[0, 1]]) , #p1**2 + p2**2
                np.linalg.norm(p[[1, 2]]) , #p2**2 + p3**2
                np.linalg.norm(p[[2, 0]])   #p3**2 + p1**2
        ]       

        alpha(0, derivee_alpha0, sum_p2[0], coord_ray, ind, BCR_new, BCR_n_1) 
        alpha(1, derivee_alpha1, sum_p2[1], coord_ray, ind, BCR_new, BCR_n_1)
        alpha(2, derivee_alpha2, sum_p2[2], coord_ray, ind, BCR_new, BCR_n_1)

        # Repr Choice
        nb_sum_p2_max = sum_p2.index(np.max(sum_p2))

        p1, p2, p3 = impulse_for_new_base(nb_sum_p2_max, p) 

        alpha_star = BCR_new[nb_sum_p2_max, ind]

        t, e1, e2 = calcul_new_base(x, y, z, p1, p2, p3, alpha_star)

        t = impulse_for_new_base( 3 - nb_sum_p2_max, t) # Not completly sure that should be here
        e1 = impulse_for_new_base( 3 - nb_sum_p2_max, e1) #It put the coordinate back to the classic carthesian order (x, y, z)
        e2 = impulse_for_new_base( 3 - nb_sum_p2_max, e2) #Needed at least for the plotting. I dont know for the other computation

        BCR_new[3:6, ind] = t
        BCR_new[6:9, ind] = e1
        BCR_new[9:12, ind] = e2

    return BCR_new
#=======================================================================
#CALCUL AMPLITUDE
#=======================================================================

def Hess_c_n(f_c, epsilon, R_n, e1x, e1y, e1z, e2x, e2y, e2z):
    """
    Calcule la matrice Hessienne projetée S (2, 2, n) pour une fonction continue f_c(x, y, z).
   
    f_c     : fonction de célérité (ex: c_0 ou c_2) prenant (x, y, z)
    epsilon : pas physique de dérivation (ex: 5e-5)
    R_n     : coordonnées physiques (x, y, z) des rayons, shape (3, n)
    """
    # Sécurité : vectorise f_c au cas où c(-z) n'accepte que des scalaires
    f_vec = np.vectorize(f_c)
   
    x, y, z = R_n[0], R_n[1], R_n[2]
    c_centre = f_vec(x, y, z)

    # Dérivées secondes pures
    c_xx = (f_vec(x + epsilon, y, z) + f_vec(x - epsilon, y, z) - 2 * c_centre) / (epsilon ** 2)
    c_yy = (f_vec(x, y + epsilon, z) + f_vec(x, y - epsilon, z) - 2 * c_centre) / (epsilon ** 2)
    c_zz = (f_vec(x, y, z + epsilon) + f_vec(x, y, z - epsilon) - 2 * c_centre) / (epsilon ** 2)

    # Dérivées secondes croisées
    c_xy = (f_vec(x + epsilon, y + epsilon, z) - f_vec(x + epsilon, y - epsilon, z)
          - f_vec(x - epsilon, y + epsilon, z) + f_vec(x - epsilon, y - epsilon, z)) / (4 * epsilon ** 2)

    c_xz = (f_vec(x + epsilon, y, z + epsilon) - f_vec(x + epsilon, y, z - epsilon)
          - f_vec(x - epsilon, y, z + epsilon) + f_vec(x - epsilon, y, z - epsilon)) / (4 * epsilon ** 2)

    c_yz = (f_vec(x, y + epsilon, z + epsilon) - f_vec(x, y + epsilon, z - epsilon) - f_vec(x, y - epsilon, z + epsilon) + f_vec(x, y - epsilon, z - epsilon)) / (4 * epsilon ** 2)

    # Assemblage de H de shape (3, 3, n)
    H = np.array([[c_xx, c_xy, c_xz],
                  [c_xy, c_yy, c_yz],
                  [c_xz, c_yz, c_zz]])

    # Base locale orthogonale (e1, e2) de shape (3, n)
    e1 = np.array([e1x, e1y, e1z])
    e2 = np.array([e2x, e2y, e2z])
    E = np.stack([e1, e2])  # (2, 3, n)

    # Projection sur le plan normal au rayon : S = E * H * E^T
    S = np.einsum('ain,ijn,bjn->abn', E, H, E)  # (2, 2, n)
    return S

def f_riccati(M_f_n, S_f_n, c_val):
    """Dérivée dM/dsigma = S - c * M^2"""
    # c_val est de shape (N, 1, 1), M et S de shape (N, 2, 2)
    return S_f_n - c_val[:, None, None] * np.matmul(M_f_n, M_f_n)

   
def M_nouveau (M_f_n, S_f_n, c, f_riccati, d_sigma_n): #Euleur explicite
    return M_f_n + d_sigma_n[:,None,None] * f_riccati(M_f_n, S_f_n , c)


def amplitude_n(c_vect, a_n, M_n, R_n, ds, f_riccati, epsilon, e1x, e1y, e1z, e2x, e2y, e2z, c_new):
    c_n = c_new.copy()
    c_new = c_vect(R_n[0], R_n[1], R_n[2])
    dsigma_n = 2*w*ds/c_new 

    S_n = -(1.0 / (c_new[:, None, None]**2)) * np.moveaxis(Hess_c_n(c_vect, epsilon, R_n, e1x, e1y, e1z, e2x, e2y, e2z), -1, 0) #change la config de la matrcie en (n,2,2)

    #calcul des M des rayons à l'instant d'après
    M_new = M_nouveau (M_n, S_n, c_new, f_riccati, dsigma_n)
    # Fonction qui calcule l'amplitude du rayon ind à l'instant n
    # N : nombre de rayon
    # on veut a[n,ind]
    # A0 : tableau array de ind éléments contenant les amplitudes initiales de tous les rayons #les mettre à 1?
    #an est un tableau de taille ind avec les amplitudes des rayons à l'instant de la boucle
    Muu, Mvv = M_new[:, 0, 0], M_new[:, 1, 1]
    #a_new = a_n*np.sqrt(c_new/c_n)*np.exp(-1/2*c_new*(Muu + Mvv)*dsigma_n) #Amplitude en decibel
    a_new = 0.4343 * (-1/2*c_new*(Muu + Mvv)*dsigma_n)+ np.log10 (np.sqrt(c_new/c_n)) + a_n
    #attention à ne pas oublier d'enregistrer les valeurs tout les 500 pts
    return a_new, M_new, c_new




# Conditions initiales
Nphi = round(NB_RAYON**0.5)
Ntheta = NB_RAYON // Nphi
NB_RAYON = Nphi*Ntheta

X0,Y0,Z0, Px0,Py0,Pz0 = sphere(radius=10, Nphi=Nphi, Ntheta=Ntheta, phi0=3*np.pi/7,  phi1=7*np.pi/10, theta=2, center=(0,0,-2000))


NB_POINTS = round(S_SPAN/ds)//PAS_AFFICHAGE

c_vect = np.vectorize(c_0)

R = np.zeros((NB_POINTS, 7, NB_RAYON))
BCR = np.zeros((NB_POINTS, 12, NB_RAYON)) # 0-2 angles / 3-11 les axes
M = np.zeros((NB_POINTS, NB_RAYON, 2, 2))
A = np.zeros((NB_POINTS, NB_RAYON))
C = np.zeros((NB_POINTS, NB_RAYON)) #La celerite au points du rayon

R[0, :, :] = np.array([X0, Y0, Z0, Px0, Py0, Pz0, np.zeros(NB_RAYON)])
C[0, :] = c_vect(R[0,0,:],R[0,1,:],R[0,2,:])
R0 = 10.0                    # le rayon de la sphère
#INIT
for ind in range(NB_RAYON):  #ind est l'indice du rayon
    x, y, z = X0[ind], Y0[ind], Z0[ind]
    px, py, pz = Px0[ind], Py0[ind], Pz0[ind]
    p = np.array([px, py, pz])

    sum_p2=[ px**2 + py**2 ,
             py**2 + pz**2 ,
             pz**2 + px**2 ]

    nb_sum_p2_max = sum_p2.index(np.max(sum_p2))  # (x, y, z) #should work
    
    #BCR
    p1, p2, p3 = impulse_for_new_base(nb_sum_p2_max, p)
    t, e1, e2 = calcul_new_base(x, y, z, p1, p2, p3, 0) 

    t = impulse_for_new_base(3-nb_sum_p2_max, t)
    e1 = impulse_for_new_base(3-nb_sum_p2_max, e1)
    e2 = impulse_for_new_base(3-nb_sum_p2_max, e2)

    BCR[0, 3:6, ind] = t
    BCR[0, 6:9, ind] = e1
    BCR[0, 9:12, ind] = e2
    
    #Amplitude A0 à 1 pour tout les rayons, initialisation de M0 
    A[0, ind] = 120

    M[0, ind, 0, 0] = -1/(C[0, ind]*R0)
    M[0, ind, 1, 1] = -1/(C[0, ind]*R0)
    M[0,ind,0,1] = 0 #1/rayon
    M[0,ind,1,0] = 0 #1/rayon

R_n = R[0]
BCR_n = BCR[0, :, :] 
A_n = A[0, :]
M_n = M[0,:,:,:]
C_n = C[0,:]



#COMPUTE
for i in tqdm(range(1, NB_POINTS * PAS_AFFICHAGE-1)): #! WEIRD

    # CHECK IF EVERYTHING ALRIGHT
    if debug : 
        p = R_n[3:6, 0]
        t = BCR_n[3:6, 0]
        e1 = BCR_n[6:9, 0]
        e2 =  BCR_n[9:12, 0]

        if np.dot(t, e1) >= 1e-6:
            sys.exit(f"{i}-th: t not orthogonal to e1 on the first ray")
        if np.dot(t, e2) >= 1e-6:
            sys.exit(f"{i}-th: t not orthogonal to e2 on the first ray")
        if np.linalg.norm(np.cross(t, p)) >= 1e-6:
            sys.exit(f"{i}-th: t not colinar with p on the first ray")
        if np.abs(np.linalg.norm(t) -1) >= 1e-6:
            sys.exit(f"{i}-th: t norm is not 1")
        if np.abs(np.linalg.norm(e1) - 1) >= 1e-6:
            sys.exit(f"{i}-th: e1 norm is not 1")
        if np.abs(np.linalg.norm(e2) - 1) >= 1e-6:
            sys.exit(f"{i}-th: e2 norm is not 1")

    # Compute next step
    res = Runge_Kutta_etape(R_n, equation)
    BCR_n = base_centree_rayon(res, BCR_n)
    A_n, M_n, C_n = amplitude_n(c_vect, A_n, M_n, res, ds, f_riccati, epsilon, BCR_n[6], BCR_n[7], BCR_n[8], BCR_n[9], BCR_n[10], BCR_n[11], C_n)

    if i%PAS_AFFICHAGE == 0:
        #print(f"shape R_n = {res.shape} \n Shape A_n = {A_n.shape} \n Shape M_n = {M_n.shape}")
        R[i//PAS_AFFICHAGE] = res
        BCR[i//PAS_AFFICHAGE] = BCR_n
        A[i//PAS_AFFICHAGE] = A_n
        M[i//PAS_AFFICHAGE] = M_n


    R_n = res.copy()

X = R[:, 0, :]
Y = R[:, 1, :]
Z = R[:, 2, :]

Temps = R[:, 6, :]
# print(f'{Temps = }')
# print(f'{X = }')

t_max = np.min(Temps[-1])

print("Génération du plot :")

import plotly.graph_objects as go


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

global_mask = Z <= 0
c_min = np.min(A[global_mask])
c_max = np.max(A[global_mask])
for i in tqdm(range(NB_RAYON)):

    # Mask
    mask = Z[:, i] <= 0

    # Positions
    X_filtered = X[mask, i]
    Y_filtered = Y[mask, i]
    Z_filtered = Z[mask, i]
    A_log_filtered = A[mask, i]


    # Plot points
    fig.add_trace(go.Scatter3d(
        x=X_filtered,
        y=Y_filtered,
        z=Z_filtered,
        mode='markers',
        marker=dict(
            size=5,
            color=A_log_filtered,         # Valeurs d'amplitude
            colorscale='Hot',     # Palette (ex: 'Viridis', 'Jet', 'Plasma', 'Hot')
            cmin=c_min,               # Borne min commune à tous les rayons
            cmax=c_max,               # Borne max commune à tous les rayons
            colorbar=dict(title="Amplitude") if i == 0 else None, # Une seule barre de légende
            showscale=(i == 0)        # Affiche l'échelle uniquement pour le 1er rayon
        ),
        showlegend=False
    ))

    # Extract basis vectors
    #print(BCR[:, 3:6, i])

    T = normalize_vectors(BCR[mask, 3:6, i])
    E1 = normalize_vectors(BCR[mask, 6:9, i])
    E2 = normalize_vectors(BCR[mask, 9:12, i])

    # Add vectors at EVERY filtered point
    add_vectors(vectors['T'], X_filtered, Y_filtered, Z_filtered, T)
    add_vectors(vectors['E1'], X_filtered, Y_filtered, Z_filtered, E1)
    add_vectors(vectors['E2'], X_filtered, Y_filtered, Z_filtered, E2)


# Plot the three complete vector fields
# for name, color in [('T', 'red'), ('E1', 'blue'), ('E2', 'green')]:

#     fig.add_trace(go.Scatter3d(
#         x=vectors[name]['x'],
#         y=vectors[name]['y'],
#         z=vectors[name]['z'],
#         mode='lines',
#         line=dict(color=color, width=1),
#         showlegend=False
#     ))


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
# --- Tracé de l amplitude ---
# ==========================================
# 2. TRACÉ DES 4 GRAPHIQUES SÉPARÉS (MATPLOTLIB)
# ==========================================
s = np.arange(NB_POINTS) * (ds * PAS_AFFICHAGE)

# Choix du nombre de colonnes (par exemple 2 ou 3 colonnes max)
n_cols = min(3, NB_RAYON)  # Mettre min(2, NB_RAYON) si tu préfères 2 colonnes
n_rows = math.ceil(NB_RAYON / n_cols)

# Création dynamique de la grille (hauteur ajustée au nombre de lignes)
fig_mpl, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows), sharex=True)

# S'assure que `axes` est toujours une liste 1D, même si NB_RAYON == 1
axes = np.atleast_1d(axes).flatten()

for i in range(NB_RAYON):
    axes[i].plot(s, A[:, i], color=f"C{i % 10}", linewidth=1.5)
    axes[i].set_title(f"Rayon {i+1}")
    axes[i].set_ylabel("Decibel")
    axes[i].grid(True, linestyle='--', alpha=0.7)

# Masque les graphiques vides en trop (ex: si NB_RAYON = 5 sur une grille 2x3)
for j in range(NB_RAYON, len(axes)):
    axes[j].set_visible(False)

# Affiche le label 's' sur le dernier graphique visible de chaque colonne
for i in range(max(0, NB_RAYON - n_cols), NB_RAYON):
    axes[i].set_xlabel("s")
    axes[i].tick_params(labelbottom=True)  # Force l'affichage des graduations de s

fig_mpl.suptitle(f"Évolution logarithmique des {NB_RAYON} amplitudes en fonction de s", fontsize=14)
plt.tight_layout()
plt.show()
