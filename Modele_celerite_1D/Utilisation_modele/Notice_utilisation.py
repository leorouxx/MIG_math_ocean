import numpy as np
import matplotlib.pyplot as plt
from profil_celerite import c
import pandas as pd

"""
Attention à bien se placer dans le dossier qui contient profil_celerite.py et profil_krigeage.npz.

z est un float ou un array de floats compris entre 30 et 3000 m.
c(z)            # célérité
"""

z = np.linspace(30, 3000, 1000)
plt.plot(c(z), -z)
plt.show()