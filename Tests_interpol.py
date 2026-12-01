import Structure2 as st
import numpy as np
import matplotlib.pyplot as plt
import Snell_descartes_interpol as intp

#test avec un rayon qui part de (0,0) et qui remonte
def test1():
    theta0 = [(np.pi/4),(np.pi/3)]
    x0 = 0
    z0 = 0
    s = 1
    profondeur_max = 3000
    dz = 10
    N = int(profondeur_max/dz)
    z = (np.arange(N+1))*dz
    c = 1500 - 100*np.exp(-((z-1500)/600)**2) + 0.015*z
    c = c[:-1]
    #c = np.array([1500 for _ in range(N)]) 
    p = np.array([1000 for _ in range(N)])
    print(c)
    ray = st.tir_rayons_trajet_reflexion(theta0,0,0,c,p,z,500,1,1000)
    st.affiche(ray,plt.cm.Reds)

def test2():
    theta0 = [(np.pi/4),(np.pi/3)]
    x0 = 0
    z0 = 0
    s = 1
    profondeur_max = 3000
    dz = 10
    N = int(profondeur_max/dz)
    print(N)
    z = (np.arange(N+1))*dz
    c = 1000 + 2*z
    c = c[:-1]
    #c = np.array([1500 for _ in range(N)]) 
    p = np.array([1000 for _ in range(N)])
    #print(c)
    ray = st.tir_rayons_trajet_reflexion(theta0,0,0,c,p,z,500,1,2000)
    st.affiche2(ray,plt.cm.Reds)

def test3():
    theta0 = np.linspace((np.pi/-2.1),(np.pi/2.1),100)
    x0 = 0
    z0 = 0
    s = 1
    profondeur_max = 3000
    dz = 10
    N = int(profondeur_max/dz)
    print(N)
    z = (np.arange(N+1))*dz
    c = 1500 - 100*np.exp(-((z-1500)/600)**2) + 0.015*z
    c = c[:-1]
    #c = np.array([1500 for _ in range(N)]) 
    p = np.array([1000 for _ in range(N)])
    #print(c)
    ray = st.tir_rayons_trajet_reflexion(theta0,0,0,c,p,z,100000,1,12000)
    st.affiche(ray,plt.cm.Reds)

def test4():
    theta0=[np.pi/2.1]
    x0=0
    z0=3000
    s=-1
    t = 1
    profondeur_max=3000
    dz=10
    N=int(profondeur_max/dz)
    print(N)
    z=(np.arange(N+1))*dz
    c = 1500 - 100*np.exp(-((z-1500)/600)**2) + 0.015*z
    c = c[:-1]
    p = np.array([1000 for _ in range(N)])
    #print(c)
    pos = st.positionnement(theta0,t,x0,z0,c,p,z,1000,1000)
    print(pos)
    ray = st.tir_rayons_trajet_reflexion(theta0,x0,z0,c,p,z,1000,-1,1000)
    st.affiche(ray,plt.cm.Reds,pos)


def test_sphere(r,amin,amax,nb,x0,z0):
    s = 1
    profondeur_max = 6000
    dz = 10
    N = int(profondeur_max/dz)
    print(N)
    z = (np.arange(N+1))*dz
    c = 1500 - 100*np.exp(-((z-1500)/600)**2) + 0.015*z
    c = c[:-1]
    p = np.array([1000 for _ in range(N)])
    cis = intp.source_spherique(r,amin,amax,nb,x0,z0)

    ray = intp.launch_source(cis,c,p,z,100000,1,12000)
    st.affiche(ray,plt.cm.Reds)

def test_sphere_2_faux_profil(r,amin,amax,nb,x0,z0):
    s = 1
    profondeur_max = 6000
    dz = 100
    N = int(profondeur_max/dz)
    print(N)
    z = (np.arange(N+1))*dz
    c = 1500 - 100*np.exp(-((z - (profondeur_max/2))/600)**2) + 0.015*z
    c = c[:-1]
    p = np.array([1000 for _ in range(N)])
    cis = intp.source_spherique(r,amin,amax,nb,x0,z0)

    ray = intp.launch_source(cis,c,p,z,1000,1,12000)
    t = 3 #secondes
    dico = intp.pts_pour_interpol(ray,t,c,z)
    intp.affiche2(ray,plt.cm.Reds,dico,z,30000)


def test_sphere_2_vrai_profil(r,amin,amax,nb,x0,z0):
    s = 1
    profondeur_max = 3000
    dz = 100
    N = int(profondeur_max/dz)
    print(N)
    z = (np.arange(N+1))*dz
    cother = st.charger_profil_c()
    c = cother(profondeur_max - z)
    c = c[:-1]
    p = np.array([1000 for _ in range(N)])
    cis = intp.source_spherique(r,amin,amax,nb,x0,z0)

    ray = intp.launch_source(cis,c,p,z,1000,1,12000)
    t = 3 #secondes
    dico = intp.pts_pour_interpol(ray,t,c,z)
    intp.affiche2(ray,plt.cm.Reds,dico,z,15000)

test4()