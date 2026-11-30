from profil_celerite import ProfilCelerite
c_0 = ProfilCelerite.from_csv("celerite_c2.csv")

# DÉFINITION DES CONSTANTES

CONST = [
    1e-3, # ds 
    1e-8, # dx 
    1e-8, # dy 
    1e-8, # dz 
    6e5, # w  

    30, # S_SPAN
    500, # PAS_ENREGISTRE

    1e-10, # norm_p_min
]

def c(x,y,z):
    return c_0(-z)


def grad_c_2_x(x, y, z, CONST, c):
    return (c(x + CONST[1], y, z)**-2 - c(x, y, z)**-2) / CONST[1]

def grad_c_2_y(x, y, z, CONST, c):
    return (c(x, y + CONST[2], z)**-2 - c(x, y, z)**-2) / CONST[2]

def grad_c_2_z(x, y, z, CONST, c):
    return (c(x, y, z + CONST[3])**-2 - c(x, y, z)**-2) / CONST[3]

grad_c_2 = [grad_c_2_x, grad_c_2_y, grad_c_2_z]

def grad_c_x(x, y, z, CONST, c):
    return (c(x + CONST[1], y, z) - c(x, y, z)) / CONST[1]

def grad_c_y(x, y, z, CONST, c):
    return (c(x, y + CONST[2], z) - c(x, y, z)) / CONST[2]

def grad_c_z(x, y, z, CONST, c):
    return (c(x, y, z + CONST[3]) - c(x, y, z)) / CONST[3]

grad_c = [grad_c_x, grad_c_y, grad_c_z]
