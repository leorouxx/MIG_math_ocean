import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


dir_fusion = "Sensors_fusion"

plongees = ["03","14","16"]

fusion_data = {
    p: pd.read_csv(f"{dir_fusion}/sensors_fusiond_data_DEMO-ULYX_2024_PL{p}.csv")
    for p in plongees
}


df = fusion_data["03"]


shallow_water = df["depth"] < 100

df_2 = df #[shallow_water]

plt.plot(df_2["sound_velocity"], - np.sqrt(df_2["depth"]), )
plt.show()
