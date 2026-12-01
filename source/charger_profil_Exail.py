import pandas as pd
import os






def charger_layerisation(profondeur_max):
    df = pd.read_csv("ProfileUSBL.csv", header=None, skipinitialspace=True)
    #print(df)
    df.info()
    col=df[1]
    z=[col[0]]
    i=1
    while (i<len(col)) and (z[-1]<profondeur_max):
        z.append(col[i])
        i+=1
    print(z)
    return z