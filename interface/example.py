import matplotlib.pyplot as plt
import gsw_stripped as gsw

import numpy as np
from celerite import ChampCelerite

if __name__ == "__main__":
    champ = ChampCelerite("model_1.json", "sea_grid.json")

    N = 500
    plt.figure()

    X = np.linspace(-1500,1500,20)
    Y = np.linspace(-1500,1500,20)
    Z = np.linspace(10, 3000, N)

    for x,y in zip(X,Y):

        c = [champ.get_celerite([x,y,z]) for z in Z]
    
    
        # ### résgresion

        # t_moy = np.array([champ._build_design_matrix(np.array([[x,y,z]]), z_ref = champ.model["z_ref"]) @
        #         champ.model["beta"] 
        #             for z in Z])
        
        # p = champ.COEFF_P * Z

        # SP = np.array([gsw.SP_from_C(champ.CONDUCTIVITY, t_moy[i], p[i]) for i in range(N)])
        # SP = np.squeeze(SP)

        # SA = gsw.SA_from_SP(SP, p, champ.LONGITUDE, champ.LATITUDE)         # salinité absolue (g/kg)

        # c_moy = np.array([gsw.sound_speed_t_exact(SA[i], t_moy[i], p[i]) for i in range(N)])
        # c_moy = np.squeeze(c_moy)

    
        plt.plot(c,-Z)

    plt.show()
    raise SystemExit

