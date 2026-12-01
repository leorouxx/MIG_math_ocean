import rayon_without_bcr as bcr
import Structure2 as st
import numpy as np
import matplotlib.pyplot as plt
import charger_profil_Exail as exa

def z_conv(z,profondeur_max=3000):
    return -(profondeur_max - z)

def trace_rayons(nb_rayons, phi0, phi1, radius, center=(0,0,-3000)):
    profondeur_max = -center[2]
    x0 = center[0]

    phi = np.linspace(phi0, phi1, nb_rayons)
    rayons_g3_temp = bcr.genere_rayons(nb_rayons,phi0,phi1,center,radius,nb_rayons,Ntheta=1)
    

    # parametres du groupe2
    dz = 2*radius
    n = int(profondeur_max / dz)
    z = np.array(exa.charger_layerisation(profondeur_max))
    z = 3000 - z
    print(z)
    z = z[::-1]
    cother = st.charger_profil_c()
    c = cother(z)
    c = c[:-1]
    p = np.full(len(c), 1000.0)
    s = 1
    maxshot = n*2
    nb_maxrayons = 3000 #param fantôme

    rayons_g2 = st.tir_rayons_trajet_direct(phi,x0,0,c,p,z,maxshot,s,nb_maxrayons)
    #nettoyage rayons_g3
    #X = R[:, 0, :]
    #Y = R[:, 1, :]
    #Z = R[:, 2, :]
    #coord 1 - temps ! R[i] = etat de tout les points
    #  après s pas de i

    rayons_g3 = []
    for i in range(len(rayons_g3_temp[0,0,:])):
        ray_i = rayons_g3_temp[:,:,i]
        ind = np.where(ray_i[:,2] >= 0)
        if len(ind[0]) != 0:
            ind = ind[0][0]
            ray_i = ray_i[:ind,:]
        rayons_g3.append(ray_i)

    assert(len(rayons_g2) == len(rayons_g3))
    return rayons_g2,rayons_g3

def affiche_ray(rayons_g2,rayons_g3):
    #affichage
    fig,ax = plt.subplots()
    for i in range(len(rayons_g2)):
        ray2 = rayons_g2[i]
        ray3 = rayons_g3[i]
        z = np.array(ray2.z)
        #print(z)
        z2 = z_conv(z)
        #print("z2",z2)
        #print("z3",ray3[:,2])
        #print("x3",ray3[:,0])
        ax.plot(ray2.x,z2,color='blue')
        ax.plot(ray3[:,0],ray3[:,2],color='hotpink')

    plt.show()

def affiche_ecarts(sortie):
    fig,ax = plt.subplots()
    i = 0
    for (t,e) in sortie:
        l = "rayon" + str(i)
        i+=1
        ax.plot(t,e,label=l)
    ax.legend()
    plt.show()

def calc_distance(rayons_g2,rayons_g3):
    sortie = [] #couple temps,ecart
    for i in range(len(rayons_g2)):
        ray2 = rayons_g2[i]
        ray3 = rayons_g3[i]
        temps = ray3[:,6]
        #print(temps)
        ecart = []
        for k in range(len(temps)):
            t = temps[k]
            #print(ray3.shape)
            x3 = ray3[k,0]
            z3 = ray3[k,2]
            x2,z2,b = st.determiner_position(ray2,t)
            z2 = z_conv(z2)

            if not b:
                temps = temps[:k]
                break
            e = np.sqrt((x2-x3)**2 + (z2 - z3)**2)
            ecart.append(e)
        
        sortie.append((temps,ecart)) #stockage
    return sortie
                


r2,r3 = trace_rayons(36,-(np.pi/2.1),np.pi/2.1,10)
sortie = calc_distance(r2,r3)
affiche_ecarts(sortie)
affiche_ray(r2,r3)
