import numpy as np
import matplotlib.pyplot as plt
from profil_celerite import c
import pandas as pd

dir_ctd  = '/home/mig26/MIG_OCEAN_2026_ifremer_ulyx_data/mig_ocean_plongees_ulyx/Sensors_ctd'
df  = pd.read_csv(dir_ctd+'/sensors_ctd_data_DEMO-ULYX_2024_PL16.csv')
df = df[df["depth"]>30]
plt.scatter(df["sound_velocity"], -df["depth"], color='k', s = 0.5)
z = np.linspace(30, 3000, 1000)
plt.plot(c(z), -z)
plt.show()