import matplotlib.pyplot as plt
import gsw_stripped as gsw

import numpy as np
from celerite import ChampCelerite

if __name__ == "__main__":
    champ = ChampCelerite("model_1.json", "sea_grid.json")
    print("field loaded")

    N = 100
    plt.figure()

    for X, Y in [
        (200, -200),
        (700, -20),
        (0, 0),
        (2451, 2900)
    ]:
        Z = np.linspace(10, 3000, N)


        c = [champ.get_celerite([X,Y,z]) for z in Z]

        ### régression

        t_moy = np.array([champ._build_design_matrix(np.array([[X,Y,z]]), z_ref = champ.model["z_ref"]) @
                champ.model["beta"] 
                    for z in Z])
        
        p = champ.COEFF_P * Z

        SP = np.array([gsw.SP_from_C(champ.CONDUCTIVITY, t_moy[i], p[i]) for i in range(N)])
        SP = np.squeeze(SP)

        SA = gsw.SA_from_SP(SP, p, champ.LONGITUDE, champ.LATITUDE)         # salinité absolue (g/kg)

        c_moy = np.array([gsw.sound_speed_t_exact(SA[i], t_moy[i], p[i]) for i in range(N)])
        c_moy = np.squeeze(c_moy)
    
        plt.plot(c,-Z)
        
    plt.plot(c_moy,-Z)

    plt.show()

