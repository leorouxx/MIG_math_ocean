from numba import njit
import numpy as np
from profil_celerite import c_nb
#from interface.celerite import ChampCelerite
#from functools import lru_cache

# DÉFINITION DES CONSTANTES

CONST = np.array([
    5e-4, # ds 
    1e-4, # dx 
    1e-4, # dy 
    1e-4, # dz data/data0
    6e4, # w  

    50, # S_SPAN
    200, # PAS_ENREGISTRE

    1e-10, # norm_p_min
    1e-4  # epsilon
], dtype=np.float64)
#champ_celerite = ChampCelerite()



#@lru_cache
@njit
def c(x,y,z):
    #return 1520 * (1 - 1e-4*z)**-2
    return c_nb(-z)

@njit
def grad_c_2_x(x, y, z):
    return (c(x + CONST[1], y, z)**-2 - c(x, y, z)**-2) / CONST[1]

@njit
def grad_c_2_y(x, y, z):
    return (c(x, y + CONST[2], z)**-2 - c(x, y, z)**-2) / CONST[2]

@njit
def grad_c_2_z(x, y, z):
    return (c(x, y, z + CONST[3])**-2 - c(x, y, z)**-2) / CONST[3]

grad_c_2 = (grad_c_2_x, grad_c_2_y, grad_c_2_z)

@njit
def grad_c_x(x, y, z):
    return (c(x + CONST[1], y, z) - c(x, y, z)) / CONST[1]

@njit
def grad_c_y(x, y, z):
    return (c(x, y + CONST[2], z) - c(x, y, z)) / CONST[2]

@njit
def grad_c_z(x, y, z):
    return (c(x, y, z + CONST[3]) - c(x, y, z)) / CONST[3]

grad_c = (grad_c_x, grad_c_y, grad_c_z)
