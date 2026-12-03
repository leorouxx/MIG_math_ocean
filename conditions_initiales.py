import numpy as np
from const import CONST, c, grad_c_2, grad_c

def sphere(w, c, center = (0, 0, -4000), radius = 10, Nphi=10, Ntheta=20, phi0 = 0, phi1=np.pi, theta0 = 0, theta1 =2*np.pi):
    phi = np.linspace(phi0, phi1, Nphi)
    theta = np.linspace(theta0, theta1, Ntheta)

    phi, theta = np.meshgrid(phi, theta)

    phi = phi.reshape(Nphi*Ntheta)
    theta = theta.reshape(Nphi*Ntheta)

    x = center[0] + radius * np.sin(phi) * np.cos(theta)
    y = center[1] + radius * np.sin(phi) * np.sin(theta)
    z = center[2] + radius * np.cos(phi)

    px = - w * (x - center[0])/(radius * np.vectorize(c)(x, y,z))
    py = - w * (y - center[1])/(radius * np.vectorize(c)(x, y,z))
    pz = - w * (z - center[2])/(radius * np.vectorize(c)(x, y,z))

    return (x,y,z, px, py, pz) 


def CI(nb_process):
    Nphi = 64
    Ntheta = 1
    phi0 = 0 #np.pi/2 - 0.1 #3*np.pi/7
    phi1 = np.pi #/2 + 0.1
    theta1 = 0
    radius = 1
    nb_rayon = Nphi*Ntheta

    X_0, Y_0, Z_0, P_x_0, P_y_0, P_z_0 = sphere(CONST[4], c, radius= radius, Nphi=Nphi, 
                                                Ntheta=Ntheta, phi0=phi0,  phi1=phi1, theta1=theta1, center=(0,0,-3000))
    
    M_0 = np.array ([[1/(c(X_0[0],Y_0[0],Z_0[0])* radius),0],[0,1/(c(X_0[0],Y_0[0],Z_0[0])* radius)]])
    a_0 = 120
    return [
            [
                (nb_rayon * (i + 1))//nb_process - (nb_rayon * i)//nb_process,
    
                X_0[(nb_rayon * i) // nb_process : (nb_rayon * (i + 1)) // nb_process], 
                Y_0[(nb_rayon * i) // nb_process : (nb_rayon * (i + 1)) // nb_process], 
                Z_0[(nb_rayon * i) // nb_process : (nb_rayon * (i + 1)) // nb_process], 
    
                P_x_0[(nb_rayon * i) // nb_process : (nb_rayon * (i + 1)) // nb_process], 
                P_y_0[(nb_rayon * i) // nb_process : (nb_rayon * (i + 1)) // nb_process], 
                P_z_0[(nb_rayon * i) // nb_process : (nb_rayon * (i + 1)) // nb_process], 
    
                CONST, 
                c, 
                grad_c_2, 
                grad_c, 
                i,
                M_0, 
                a_0, 
                False,
                [i for i in range((nb_rayon * i) // nb_process, (nb_rayon * (i + 1)) // nb_process)]
            ] 
    
            for i in range(nb_process)]

