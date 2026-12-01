import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from profil_celerite import ProfilCelerite
import Snell_descartes_courbure_corrige as sdc

Emin = 0.005 #arbitraire

def charger_profil_c():
    c = ProfilCelerite.from_csv("celerite_c2.csv")

    """
    Attention à bien se placer dans le dossier qui contient profil_celerite.py et celerite_c2.csv.

    z est un float ou un array de floats
    c(z)            # célérité
    c.d1(z)         # dc/dz
    c.d2(z)         # d²c/dz²
    """

    z = 3000.0
    return(c)

class Rayon:
    def __init__(self,x,z,e,ang,s,i,a=1):
        self.x = [x]
        self.z = [z]
        self.energie = [e]
        self.angle = [ang] #on travaille entre -pi/2 et pi/2
        self.sens = s #1 si le rayon est suivant les z ascendants (remonte), -1 si selon les z descendants
        self.indice = i #indice de déplacement dans le layer - indique la position du dernier choc sur un layer
        self.temps=[0]
        self.vitesse=[]
        self.amplitude_l = [a]
        self.energie_l = [a*a]

    
    def x_final(self,pas): #il faudra upadte le z aussi
        x1=self.x[len(self.x)-1]
        theta1 = self.angle[len(self.angle)-1]
        x2=x1+pas*np.tan(theta1)
        self.x.append(x2)

    def z_final(self,pas): #il faudra upadte le z aussi
        z1=self.z[-1]
        self.z.append(z1 + self.sens*pas)
    
def update_lafite_descartes_e(self,c1,c2,p1,p2,z1,delta_theta0,c,layers,p):
    """met à jour l'objet rayon au passage d'une interface caractérisée par la célérité de l'onde (c) et la masse volumique (p).
    on arrive sur 1, et peut donc être potentiellement réfléchi jusqu'à z0 ou traverser et atteindre z2
    (actuellement le rayon doit être en z1). renvoie le rayon crée si ce n'est pas une réflexion totale et un booléen
    new valant true dans ce cas"""
    #print(f'z0 : {z0}, self.z[-1] :{self.z[-1]}')
    #assert(z0 == self.z[-1]) #bien positionné autour des layers

    z0 = self.z[-1]
    theta1 = self.angle[-1]  
    energie1=self.energie[len(self.energie)-1]
    temps1=self.temps[-1]
    temps2 = temps1 + abs(z1-z0)/(c1*np.cos(theta1))
    self.vitesse.append(c1)
    old_a = self.amplitude_l[-1] #valeur de l'energie juste avant le passage de la dernière interface

    k,_,_ = sdc.calcul_courburetrouver_courbure(
        temps1,
        self,
        delta_theta0,
        c,
        layers,
        p,
        dist_min=None,
        mesure_d=None,
        max_iter=40,
        delta_theta_min=1e-10,
        maxshot=None,
        nb_maxrayons=7,
        dt=0.01,
        max_iter_dt=20) #trouve la courbure au temps1 - juste après le passage de l'interface

    new_a = (old_a)/np.sqrt(1 + temps2*k)
    self.amplitude_l.append(new_a)
    self.energie_l.append(new_a*new_a)

    if ((c2>c1) and (abs(theta1) >= np.arcsin(c1/c2))): #cas de la réflexion totale - on change le sens de notre rayon - energie inchangée
        #print(z1-z0,np.tan(theta1))
        self.indice += self.sens
        self.sens = -1 if (self.sens == 1) else 1
        self.angle.append(-theta1) #réflexion
        #print("here !")
        self.z.append(z1)
        x1=self.x[len(self.x)-1]
        x2=x1 + (z1-z0)*np.tan(theta1) # a corriger ? - devrait bien se passer avec le fait que tout est algébrique
        #pas de mise à jour de l'énergie (on suppose que lon ne perd rien à la réflexion)
        self.x.append(x2)
        self.energie.append(energie1)
        self.temps.append(temps2)
        return (False,0) #pas un rayon en 2eme elt mais python s'en fiche

    #mise à jour du rayon courant (celui qui est réfringé)
    #print("c2/c1",(c2/c1),"sin(theta1)",((c2/c1)*np.sin(theta1)))
    theta2 = np.arcsin((c2/c1)*(np.sin(theta1))) 
    y1=p1*c1
    y2=p2*c2
    T = (4*y1*y2*(np.cos(theta1)*np.cos(theta2)))/((y1*np.cos(theta1)+y2*np.cos(theta2))**2)
    #print(f'T : {T}')
    energie2 = energie1*T

    self.energie.append(energie2)
    x1 = self.x[len(self.x)-1]
    x2 = x1 + (z1 - z0)*np.tan(theta1)
    self.z.append(z1)
    self.temps.append(temps2)
    self.x.append(x2)
    self.angle.append(theta2)
    self.indice += self.sens
    return (False,0)

def update_descartes_energie(self,c1,c2,p1,p2,z1):
    """met à jour l'objet rayon au passage d'une interface caractérisée par la célérité de l'onde (c) et la masse volumique (p).
    on arrive sur 1, et peut donc être potentiellement réfléchi jusqu'à z0 ou traverser et atteindre z2
    (actuellement le rayon doit être en z1). renvoie le rayon crée si ce n'est pas une réflexion totale et un booléen
    new valant true dans ce cas
    ! ne marche que avec un trajet direct !"""
    #print(f'z0 : {z0}, self.z[-1] :{self.z[-1]}')
    #assert(z0 == self.z[-1]) #bien positionné autour des layers

    z0 = self.z[-1]
    theta1 = self.angle[-1]  
    energie1=self.energie[len(self.energie)-1]
    temps1=self.temps[-1]
    temps2 = temps1 + abs(z1-z0)/(c1*np.cos(theta1))
    self.vitesse.append(c1)
    #print(theta1)

    if ((c2>c1) and (abs(theta1) >= np.arcsin(c1/c2))): #cas de la réflexion totale - on change le sens de notre rayon - energie inchangée
        #print(z1-z0,np.tan(theta1))
        self.sens = -1 if (self.sens == 1) else 1
        self.angle.append(-theta1) #réflexion
        #print("here !")
        self.z.append(z1)
        x1=self.x[len(self.x)-1]
        x2=x1 + (z1-z0)*np.tan(theta1) # a corriger ? - devrait bien se passer avec le fait que tout est algébrique
        #pas de mise à jour de l'énergie (on suppose que lon ne perd rien à la réflexion)
        self.x.append(x2)
        self.energie.append(energie1)
        self.temps.append(temps2)
        return (False,0) #pas un rayon en 2eme elt mais python s'en fiche

    #mise à jour du rayon courant (celui qui est réfringé)
    #print("c2/c1",(c2/c1),"sin(theta1)",((c2/c1)*np.sin(theta1)))
    theta2 = np.arcsin((c2/c1)*(np.sin(theta1))) 
    y1=p1*c1
    y2=p2*c2
    T = (4*y1*y2*(np.cos(theta1)*np.cos(theta2)))/((y1*np.cos(theta1)+y2*np.cos(theta2))**2)
    #print(f'T : {T}')
    energie2 = energie1*T
    energie3 = (1 - T)*energie1

    if (energie2 > Emin) and (energie3 > Emin): #les deux rayons survivent
        self.energie.append(energie2)
        x1 = self.x[len(self.x)-1]
        x2 = x1 + (z1 - z0)*np.tan(theta1)
        self.z.append(z1)
        self.temps.append(temps2)
        self.x.append(x2)
        self.angle.append(theta2)
        self.indice += self.sens

        #mise à jour du rayon réfléchi (création et renvoi) - def rayon : x,z,e,ang,s,i
        theta3 = -theta1
        sens = 1 if (self.sens == -1) else -1
        rayon2 = Rayon(x2,z1,energie3,theta3,sens,0)
        rayon2.temps = [temps2] 

        return (True,rayon2)
    
    if (energie2 > Emin): #rayon réfléchi trop faible

        self.energie.append(energie2)
        x1 = self.x[len(self.x)-1]
        x2 = x1 + (z1 - z0)*np.tan(theta1)
        self.z.append(z1)
        self.temps.append(temps2)
        self.x.append(x2)
        self.angle.append(theta2)
        self.indice += self.sens
        return (False,0)
    
    if (energie3 > Emin): #si le rayon réfringé est trop faible
        self.indice += self.sens
        self.sens = -1 if (self.sens == 1) else 1
        self.angle.append(-theta1) #réflexion
        #print("here !")
        self.z.append(z1)
        x1=self.x[len(self.x)-1]
        x2=x1 + (z1-z0)*np.tan(theta1) # a corriger ? - devrait bien se passer avec le fait que tout est algébrique
        #pas de mise à jour de l'énergie (on suppose que lon ne perd rien à la réflexion)
        self.x.append(x2)
        self.energie.append(energie1)
        self.temps.append(temps2)
        return (False,0)
    
    #sinon aucun rayon ne survit plusloin - on lui donne un indice négatif pour l'arrêter
    self.indice = -3
    x1=self.x[len(self.x)-1]
    x2=x1 + (z1-z0)*np.tan(theta1)
    self.x.append(x2)
    self.z.append(z1)
    return(False,0)

def tir_rayons_trajet_reflexion(theta0,x0,z0,c,p,layers,maxshot,s,nb_maxrayons):
    """Affichage en prenant compte des réflexions et des rayons crées du parcours de rayons partant de (x0,z0) dans
    un profil de célérité c, de masse volumique p, réparti dans les zones delimites par les elements d'indices
    i et i+1 de layer (layer contient donc un elt de plus que celerite et densite).  On
    autorise au plus maxshot rencontres avec des interfaces, et on fait partir du bateau si s = -1, du fond si s = 1.
    On arrête la simulation dès que le rayon touche la surface ou le fond. On limite le nombre total de rayons
    crées à maxrayon.
    ATTENTION : layer doit être dans le sens croissant
    ATTENTION : z0 doit être une des deux bornes du tableau layers"""
    assert(len(p) == len(c))
    assert(len(p) + 1 == len(layers))

    ray = [] #va contenir tout les rayons à afficher

    rec = 0
    maxi = (len(c) - 1)
    i = 0 if (s == 1) else (maxi)
    for thet in theta0: #initialisation des rayons
        r = Rayon(x0,z0,1,thet,s,i)
        ray.append(r)
    
    #décalage du départ des z car il comporte un elt de plus que les c/p
    j = 0 if (s == 1) else 1 
    

    rec_count = 0
    ray_ind = 0 #suis le rayon dont on trace le trajet
    while (ray_ind < len(ray)): #tant qu'il y a encore des rayons à tracer
        rayon1 = ray[ray_ind]
        #print("len ray :",len(ray))
        ray_ind += 1
        i = rayon1.indice
        #print("indice :",i,"z :",layers[i])     
        rec_count = 0
        s = rayon1.sens
        while (0 <= i + s) and (i + s <= maxi) and (rec_count < maxshot): #on s'assure que l'on reste bien dans l'eau
            rec_count += 1
            #c1,c2,p1,p2,z0,z1,z2
            new,rayon2 = update_descartes_energie(rayon1,c[i],c[i+s],p[i],p[i+s],layers[i+j+s]) #update des x,z dans la fonction
            if new and (len(ray) <= nb_maxrayons):
                ray.append(rayon2)
                rayon2.indice = i + rayon1.sens #i contient la valeur du tour précédent, pas la actualisée
            
            s = rayon1.sens
            i = rayon1.indice #mise à jour de la variable i - pour la facilité de lecture
        if (rayon1.indice > 0):
            pas = layers[i+j] - layers[i+s+j]
            rayon1.x_final(pas)
            rayon1.z_final(pas)
    
    return ray

def tir_rayons_trajet_direct(theta0,x0,z0,c,p,layers,maxshot,s,nb_maxrayons):
    """Affichage sans prendre en compte les réflexions et les rayons crées du parcours de rayons partant de (x0,z0) dans
    un profil de célérité c, de masse volumique p, réparti dans les zones delimites par les elements d'indices
    i et i+1 de layer (layer contient donc un elt de plus que celerite et densite). On
    autorise au plus maxshot rencontres avec des interfaces, et on fait partir du bateau si s = -1, du fond si s = 1.
    On arrête la simulation dès que le rayon touche la surface ou le fond. On limite le nombre total de rayons
    crées à maxrayon.
    ATTENTION : layer doit être dans le sens croissant
    ATTENTION : z0 doit être une des deux bornes du tableau layers"""
    assert(len(p) == len(c))
    assert(len(p) + 1 == len(layers))

    ray = [] #va contenir tout les rayons à afficher

    rec = 0
    maxi = (len(c) - 1)
    i = 0 if (s == 1) else (maxi)
    for thet in theta0: #initialisation des rayons
        r = Rayon(x0,z0,1,thet,s,i)
        ray.append(r)
    print("suite",len(ray))
    
    j = 0 if (s == 1) else 1 #décalage du départ des z car il comporte un elt de plus que les c/p

    rec_count = 0
    ray_ind = 0 #suis le rayon dont on trace le trajet
    while (ray_ind < len(ray)): #tant qu'il y a encore des rayons à tracer
        rayon1 = ray[ray_ind]
        #print("angle",rayon1.angle)
        #print("len ray :",len(ray))
        ray_ind += 1
        len(ray)
        i = rayon1.indice
        #print("indice :",i,"z :",layers[i])     
        rec_count = 0
        s = rayon1.sens
        while (0 <= i + s) and (i + s <= maxi) and (rec_count < maxshot): #on s'assure que l'on reste bien dans l'eau
            rec_count += 1
            #c1,c2,p1,p2,z0,z1,z2
            new,rayon2 = update_descartes_energie(rayon1,c[i],c[i+s],p[i],p[i+s],layers[i+j+s]) #update des x,z dans la fonction
            s = rayon1.sens
            i = rayon1.indice #mise à jour de la variable i - pour la facilité de lecture

        if (rayon1.indice > 0):
            pas = layers[i+j+s] - layers[i+j]
            rayon1.x_final(pas)
            rayon1.z_final(pas)
        
    return ray

def tir_rayons_trajet_direct_lafite(theta0,x0,z0,c,p,layers,maxshot,s,delta_theta0):
    """Affichage sans prendre en compte les réflexions et les rayons crées du parcours de rayons partant de (x0,z0) dans
    un profil de célérité c, de masse volumique p, réparti dans les zones delimites par les elements d'indices
    i et i+1 de layer (layer contient donc un elt de plus que celerite et densite). On
    autorise au plus maxshot rencontres avec des interfaces, et on fait partir du bateau si s = -1, du fond si s = 1.
    On arrête la simulation dès que le rayon touche la surface ou le fond. On limite le nombre total de rayons
    crées à maxrayon.
    ATTENTION : layer doit être dans le sens croissant
    ATTENTION : z0 doit être une des deux bornes du tableau layers"""
    assert(len(p) == len(c))
    assert(len(p) + 1 == len(layers))

    ray = [] #va contenir tout les rayons à afficher

    rec = 0
    maxi = (len(c) - 1)
    i = 0 if (s == 1) else (maxi)
    for thet in theta0: #initialisation des rayons
        r = Rayon(x0,z0,1,thet,s,i)
        ray.append(r)
    
    
    j = 0 if (s == 1) else 1 #décalage du départ des z car il comporte un elt de plus que les c/p

    rec_count = 0
    ray_ind = 0 #suis le rayon dont on trace le trajet
    while (ray_ind < len(ray)): #tant qu'il y a encore des rayons à tracer
        rayon1 = ray[ray_ind]
        #print("angle",rayon1.angle)
        #print("len ray :",len(ray))
        ray_ind += 1
        i = rayon1.indice
        #print("indice :",i,"z :",layers[i])     
        rec_count = 0
        s = rayon1.sens
        while (0 <= i + s) and (i + s <= maxi) and (rec_count < maxshot): #on s'assure que l'on reste bien dans l'eau
            rec_count += 1
            #c1,c2,p1,p2,z0,z1,z2
            new,rayon2 = update_lafite_descartes_e(rayon1,c[i],c[i+s],p[i],p[i+s],layers[i+j+s],delta_theta0,c,layers,) #update des x,z dans la fonction
            s = rayon1.sens
            i = rayon1.indice #mise à jour de la variable i - pour la facilité de lecture

        if (rayon1.indice > 0):
            pas = layers[i+j] - layers[i+s+j]
            rayon1.x_final(pas)
            rayon1.z_final(pas)
        
        return ray

def affiche(ray,cm,pos=[]):
    """à l'aide d'un tableau de rayons (préalabement généré par un des fonctions tir_rayons_trajet) et d'une colormap,
    affiche l'énergie de manière linéaire sur le trajet des rayons"""
    cmap = cm
    fig, ax = plt.subplots()
    norm = Normalize(vmin=0, vmax=1)

    if pos!=[]:
        xs, zs = zip(*pos) #séparer les x et z
        ax.scatter(xs, zs, s=10, c='blue')
    
    for rayon in ray[::-1]:
         # Création de la collection de segments
        points=[[rayon.x[i],rayon.z[i]] for i in range(len(rayon.x)-1)]
        points_bis=[[rayon.x[i],rayon.z[i]] for i in range(1,len(rayon.x))]
        
        #xs,zs=zip(*points)
        #ax.scatter(xs,zs)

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
    ax.autoscale()
    #ax.set_aspect('equal')
    xmax = 10000
    #ax.set_xlim(-xmax, xmax)
    #ax.set_ylim(-3, 3)
    """fig.xlabel("x (m)")
    fig.ylabel("z (m)")
    fig.title("Emin", fontsize=16, fontweight='bold')"""
    cbar = plt.colorbar(lc, ax=ax)
    cbar.set_label("Énergie")
    #plt.plot(rayon.x,rayon.z,color=cmap(rayon.energie[-1]) )
    plt.show()

def determiner_position(self,t,c=None,s=None):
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
            return (x,z,True)
    return (self.x[-1],self.z[-1],False)


def positionnement(theta0,t,x0,z0,c,p,layers,maxshot,nb_maxrayons): 
    """Positionnement depuis le bateau, d'où s=-1"""
    ray=tir_rayons_trajet_reflexion([theta0],x0,z0,c,p,layers,maxshot,-1,nb_maxrayons)
    pos=[]
    #print("tmax : ",ray[0].temps[-1])
    #t=ray[0].temps[-1]/2 #a modifier, juste pour test
    for rayon in ray:
        position=determiner_position(rayon,t,c,-1)
        if position[1]:
            pos.append(position[0])
            #print(pos)
    #return pos
    return (pos,ray)



def calcul_variations(theta_list,t_liste,dtheta,dt,metrique,x0,z0,c,p,z,maxshot,nb_maxrayons,nb_rayons,nb_temps):
    """attention : metrique doit s'appliquer à une liste de positions (liste de listes de taille 2)"""
    dico={}
    for theta in theta_list:
        angles=np.linspace(theta-dtheta,theta+dtheta,nb_rayons)
        for t in t_liste:
            temps=np.linspace(t-dt,t+dt,nb_temps)
            positions=[]
            rayons=[]
            for theta0 in angles:
                for tp in temps:
                    (pos,ray)=positionnement(theta0,tp,x0,z0,c,p,z,maxshot,nb_maxrayons)
                    positions+=pos
                    rayons+=ray
            affiche(rayons,plt.cm.Reds,positions)
            dico[(theta,t)]=metrique(positions)
    print(dico)
    return dico