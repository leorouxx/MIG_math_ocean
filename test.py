from profil_celerite import c_nb
import matplotlib.pyplot as plt
import numpy as np

X = np.linspace(-4000, 1, 1_000)
Y = np.vectorize(c_nb)(-X)

plt.figure()
plt.plot(Y, X)
plt.show()
