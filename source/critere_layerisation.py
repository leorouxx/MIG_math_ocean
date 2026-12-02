import numpy as np
from profil_celerite import c as c_fonction
import matplotlib.pyplot as plt

def delta_c(R,theta):
    return 1500*np.sqrt(R*4*np.cos(theta)**4/(np.cos(2*theta)**2))

#z=np.linspace(-1,3000,3001)
#c=c_fonction(z)
#plt.plot(z,c)
#plt.show()

def angle(distance_bateau,profondeur):
    assert profondeur!=0 , "profondeur nulle, impossible de calculer l'angle !"
    return np.arctan(distance_bateau*2/profondeur)


def creation_profil(theta_max,profondeur_max,R,pas):
    """theta_max est l'angle maximal à partir duquel il peut y avoir réflexion"""
    #c_fonction = charger_profil_c()
    z=[0]
    c=[c_fonction(profondeur_max-0)]
    delta=delta_c(R,theta_max)
    while z[-1]<profondeur_max:
        i=1
        #print("c[-1] : ",c[-1])
        if z[-1]+i*pas>profondeur_max:
                z.append(profondeur_max)
                c.append(c_fonction(0))
                c=c[:-1]
                return (z,c)    
        #print("c_fonction + pas",c_fonction(profondeur_max-(z[-1]+i*pas)))
        while (abs(c[-1]-c_fonction(profondeur_max-(z[-1]+i*pas)))<delta) and i<1000:
            i+=1
        if i==1:
            print("impossible de créer un profil correct, mettre un plus petit pas !")
            return "impossible de créer un profil correct, mettre un plus petit pas !"
        i-=1
        c.append(c_fonction(profondeur_max-z[-1]-i*pas))
        z.append(z[-1]+i*pas)
    c=c[:-1]
    return (z,c)

def test():
    R=0.001
    pas=0.1
    profondeur_max=3000
    theta_max=angle(4000,3000)
    (z,c)=creation_profil(theta_max, profondeur_max, R, pas)
    print("z : ",z)
    print("c : ",c)
    print(len(z))

#test()
