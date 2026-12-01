import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df1 = pd.read_csv("/home/mig26/MIG_OCEAN_2026_ifremer_ulyx_data/mig_ocean_plongees_ulyx/Sensors_ctd/sensors_ctd_data_DEMO-ULYX_2024_PL16.csv")
df2 = pd.read_csv("/home/mig26/MIG_OCEAN_2026_ifremer_ulyx_data/mig_ocean_plongees_ulyx/Sensors_final/sensors_ctd_data_DEMO-ULYX_2024_PL16.csv")

plt.scatter(df1["timestamp"], df1["temperature"], color='b', s=0.8)
plt.scatter(df2["timestamp"], df2["temperature"], color='r', s=0.8)
print(df1.head())
print(df2.head())
plt.show()