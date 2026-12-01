import numpy as np
from profil_celerite import ProfilCelerite
c = ProfilCelerite.from_csv("celerite_c2.csv")

"""
Attention à bien se placer dans le dossier qui contient profil_celerite.py et celerite_c2.csv.

z est un float ou un array de floats
c(z)            # célérité
c.d1(z)         # dc/dz
c.d2(z)         # d²c/dz²
"""

z = 3000.0
print(c(z), c.d1(z), c.d2(z))