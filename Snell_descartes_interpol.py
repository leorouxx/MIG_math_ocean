import Structure2 as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import math
import random

"""def determiner_position_indice(self,t,c):
    #self : objet rayon, t : temps, c : profil de celerite
    temps=self.temps
    pos=0
    indice=0
    b=False
    for i in range(len(temps)-1):
        if temps[i]<=t and temps[i+1]>t:
            pos=[self.x[i],self.z[i]]
            t0=temps[i]
            indice=i
            b=True
    if not b:
        pos=[self.x[len(self.x)-1],self.z[len(self.z)-1]] #si le temps est trop grand, on donne la dernière position du rayon
        t0=t
    theta=self.angle[indice]
    s = -1 if (self.z[indice] > self.z[indice + 1]) else 1
    pos[0] = pos[0] + (t-t0)*c[indice]*np.sin(theta)
    pos[1] = pos[1] + s*(t-t0)*c[indice]*np.cos(theta)
    return (pos,b,indice)"""


def determiner_position_indice(self,t,c=None):
    """Position du rayon à l'instant t. Renvoie (pos,b) avec b=False si t n'est pas dans la durée de vie du rayon.
    c et s ne servent plus (gardés pour ne pas modifier les appels) : on utilise la célérité réellement
    employée sur le segment (self.vitesse) et le sens de parcours est déduit des z du segment."""
    temps=self.temps
    for k in range(len(temps)-1):
        if temps[k]<=t<temps[k+1]:
            sens=1 if self.z[k+1]>self.z[k] else -1 #sens de parcours en z sur ce segment
            d=(t-temps[k])*self.vitesse[k]          #distance parcourue depuis le début du segment
            theta=self.angle[k]
            x=self.x[k]+sens*d*np.sin(theta)        #x2-x1=(z2-z1)*tan(theta) : le signe de dx suit celui de dz
            z=self.z[k]+sens*d*np.cos(theta)
            return ([x,z],True,k)
    return ([self.x[-1],self.z[-1]],False,-1)

def derrive(self,t):
    """renvoie le vecteur derriveé normalisé"""
    temps=self.temps
    pos=0
    indice=0
    b=False
    for k in range(len(temps) - 1):
        if temps[k]<=t<temps[k+1]: #sens de parcours en z sur ce segment         #distance parcourue depuis le début du segment
            theta=self.angle[k]
            x=np.sin(theta)        #x2-x1=(z2-z1)*tan(theta) : le signe de dx suit celui de dz
            z=np.cos(theta)
            return ([x,z],True)
    return ([self.x[-1],self.z[-1]],False)

def rotation_90_g(pos):
    z = pos[1]
    x = pos[0]
    return([-z,x])


def pts_pour_interpol(ray,t,c,z):
    """ray est le tableau construit pour les fonctions trajet_rayon. Pour un temps t donné,
    dans un profil de celerite c et pour des layers l, 
    cette fonction renvoie dans un dictionnaire ayant pour indice la zonne de layer
    (en indiquant le z0 le moins haut, soit le plus proche du fond)"""
    out = {}
    for r in ray:
        pos,b,indice = determiner_position_indice(r,t,c)
        #récupération de la condition pour la dérivée
        pos_tang,b2 = derrive(r,t)
        pos_normal = rotation_90_g(pos_tang)
        if b:
            to_search = r.z[indice + 1] if (r.z[indice] > r.z[indice + 1]) else r.z[indice]
            key = np.where(z == to_search)
            key = key[0][0]
            print(key)
            if key in out: #on s'assure que la clé existe
                out[key].append([pos,pos_normal])
            else:
                out[key] = [[pos,pos_normal]]
    return out




def affiche2(ray,cm,dico,z,xmax):
    """à l'aide d'un tableau de rayons (préalabement généré par un des fonctions tir_rayons_trajet) et d'une colormap,
    affiche l'énergie de manière linéaire sur le trajet des rayons. ajout des points de dico et visualisation des lignes de niveau"""
    cmap = cm
    fig, ax = plt.subplots()
    norm = plt.Normalize(vmin=0, vmax=1)

    x = np.array([-xmax,xmax])
    for niv in z[:-1]:
        z2 = niv*np.array([1,1])
        ax.plot(x,z2,color='black')
    
    for rayon in ray[::-1]:
         # Création de la collection de segments
        points=[[rayon.x[i],rayon.z[i]] for i in range(len(rayon.x)-1)]
        points_bis=[[rayon.x[i],rayon.z[i]] for i in range(1,len(rayon.x))]
        
        segments = np.stack([points, points_bis], axis=1)
        #print(segments)
        lc = LineCollection(
        segments,
        cmap=cmap,
        norm=norm
        )

        # Chaque segment prend la couleur de l'énergie de son point de départ
        lc.set_array(rayon.energie[:-1])
        #print(rayon.energie[:-1])

        ax.add_collection(lc)

    for k in dico.keys():
        print(dico[k][1])
        x = [dico[k][i][0][0] for i in range(len(dico[k]))]
        y = [dico[k][i][0][1] for i in range(len(dico[k]))]
        x0 = x[0]
        ax.plot(x, y, "x")

    #print(len(dico))
    ax.autoscale()
    ax.set_aspect('equal')
    ax.set_xlim(-xmax, xmax)
    #ax.set_ylim(-3, 3)
    """fig.xlabel("x (m)")
    fig.ylabel("z (m)")
    fig.title("Emin", fontsize=16, fontweight='bold')"""
    cbar = plt.colorbar(lc, ax=ax)
    cbar.set_label("Énergie")
    #plt.plot(rayon.x,rayon.z,color=cmap(rayon.energie[-1]) )
    plt.show()

def distance_N2(p, q):
    """Distance euclidienne entre deux points [x, y]."""
    return math.hypot(p[0] - q[0], p[1] - q[1])

def barycentre(groupe):
    """Point moyen des premiers éléments d'un groupe non vide de couples."""
    n = len(groupe)
    return [sum(c[0][0] for c in groupe) / n,
            sum(c[0][1] for c in groupe) / n]

def kmeans_2(couples, max_iter=100):
    """
    Sépare une liste de couples (point, autre) en deux groupes (k-moyennes, k=2).
    Seul le premier élément de chaque couple, le point [x, y], est utilisé
    pour le calcul. Les couples sont renvoyés entiers.
    """
    # centres initiaux : les points de deux couples tirés au hasard
    c1, c2 = (c[0] for c in random.sample(couples, 2))

    if (len(couples) <= 1):
        return False,0,0
    for _ in range(max_iter):
        g1, g2 = [], []
        for couple in couples:                 # affectation au centre le plus proche
            if distance_N2(couple[0], c1) <= distance_N2(couple[0], c2):
                g1.append(couple)
            else:
                g2.append(couple)

        n1 = barycentre(g1) if g1 else c1      # recalcul des centres
        n2 = barycentre(g2) if g2 else c2

        if n1 == c1 and n2 == c2:              # convergence
            break
        c1, c2 = n1, n2

    return (True, g1, g2)

def valid_critere_repartition(g1,g2,pas):
    """défini la validite entre deux groupes issus d'un k_mean (qualifie si il est necessaire de les separer pour l'interpolation)"""
    min = 1000000
    for a in g1:
        for b in g2:
            d = distance_N2(a[0],b[0])
            if d < min:
                min = d
    return (d > pas)

def dico_interpolations(dico,z,ray,c):
    """renvoie les interpolations par zonne dans un dico, avec chaque interpolation borné par le layer (voir oprion hermite spline)"""
    to_interpol = {} #je vais mettre dans la clé du dictionnaire toutes les infos nécessaires de la zone, en valeur 
    for k in dico.keys():
        bool, g1, g2 = kmeans_2(dico[k])
        zmin = z[k]
        zmax = z[k+1]
        pas = zmin - zmax
        if bool and valid_critere_repartition(g1,g2,pas):
            to_interpol[(0,c[k],zmin,zmax)] = g1
            to_interpol[(1,c[k],zmin,zmax)] = g2
        else:
            to_interpol[(2,c[k],zmin,zmax)] = dico[k]
    return to_interpol

def interpol_in_layer(group,params):
    type,c,zmin,zmax = params
    if (type < 2):
        pass


"""
def front_donde(to_interpol):
    courbe = []#ensemble de fonctions que je vais stocker ?
    for k in to_interpol.keys():
        courbe.append(interpol_in_layer(to_interpol[k],k))

    return courbe
"""




def source_spherique(R,amin,amax,nb,x0,z0):
    """donne un tableau composé de triplets (angle,x,z) qui donne les conditions initiales de nb rayons
    issus du cercle de rayon r et de centre (x0,z0) également répartis entre l'a,gle minimal amin et
    l'angle maximal amax. Ils partent dans le sens s (voir la classe rayon pour la définition de sens)"""

    out = []
    ang = np.linspace(amin,amax,nb)
    for theta in ang:
        out.append((theta,x0 + R*np.sin(theta),z0 + R*np.cos(theta)))

    return out

def entrelacer(tab1: np.ndarray, tab2: np.ndarray) -> np.ndarray:
    n = min(len(tab1), len(tab2))

    resultat = np.empty(len(tab1) + len(tab2), dtype=np.result_type(tab1, tab2))
    resultat[:2*n:2] = tab1[:n]
    resultat[1:2*n:2] = tab2[:n]

    if len(tab1) > n:
        resultat[2*n:] = tab1[n:]
    elif len(tab2) > n:
        resultat[2*n:] = tab2[n:]

    return resultat

def launch_source(CIs,c,p,layers,maxshot,s,nb_maxrayons):
    """à l'aide d'un tableau de conditions initiales de la forme (theta0,x0,z0), génère le tableau ray de
    tout les rayons issus (voir fonctions tir_trajet_rayon pour définition). On tire dans un profil de
    célérité c, de masse volumique p, réparti dans les zones delimites par les elements d'indices
    i et i+1 de layer (layer contient donc un elt de plus que celerite et desnsite).  On
    autorise au plus maxshot rencontres avec des interfaces, et on fait partir du bateau si s = -1, du fond si s = 1.
    On arrête la simulation dès que le rayon touche la surface ou le fond. On limite le nombre total de rayons
    crées à maxrayon."""
    rays = np.array([])
    for ci in CIs:
        recup = st.tir_rayons_trajet_reflexion([ci[0]],ci[1],ci[2],c,p,layers,maxshot,s,nb_maxrayons)
        rays = entrelacer(rays,np.array(recup))
    
    return rays