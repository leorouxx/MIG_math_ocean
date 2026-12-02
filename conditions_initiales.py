import numpy as np
from const import CONST, c, grad_c_2, grad_c

def sphere(w, c, center = (0, 0, -2000), radius = 10, Nphi=10, Ntheta=20, phi0 = 0, phi1=np.pi, theta0 = 0, theta1 =2*np.pi):
    phi = np.linspace(phi0, phi1, Nphi)
    theta = np.linspace(theta0, theta1, Ntheta)

    phi, theta = np.meshgrid(phi, theta)

    phi = phi.reshape(Nphi*Ntheta)
    theta = theta.reshape(Nphi*Ntheta)

    x = center[0] + radius * np.sin(phi) * np.cos(theta)
    y = center[1] + radius * np.sin(phi) * np.sin(theta)
    z = center[2] + radius * np.cos(phi)

    px = - w * (x - center[0])/(radius * c(x, y,z))
    py = - w * (y - center[1])/(radius * c(x, y,z))
    pz = - w * (z - center[2])/(radius * c(x, y,z))

    return (x,y,z, px, py, pz) 


def CI():
    nb_rayon = 10
    X_0, Y_0, Z_0, P_x_0, P_y_0, P_z_0 = sphere(CONST[4], c, radius= 10, Nphi=1, Ntheta=10, phi0=np.pi/2,  phi1=7*np.pi/10, theta1=2, center=(0,0,-2000))
    M_0 = - np.array ([[1/(c(X_0[0],Y_0[0],Z_0[0])* 10),0],[0,1/(c(X_0[0],Y_0[0],Z_0[0])* 10)]])
    a_0 = 120
    return [nb_rayon, X_0, Y_0, Z_0, P_x_0, P_y_0, P_z_0,
            CONST, c, grad_c_2, grad_c, 0, M_0, a_0]

