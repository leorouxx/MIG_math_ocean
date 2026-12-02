import numpy as np
import matplotlib.pyplot as plt
import json


def read_dict_from_json(filename: str) -> dict:
    """Read a JSON file and reconstruct NumPy arrays."""

    def numpy_decoder(obj):
        if "__numpy_array__" in obj:
            return np.array(obj["data"], dtype=obj["dtype"])
        return obj

    with open(filename, "r") as f:
        data = json.load(f, object_hook=numpy_decoder)

    return data


random_field = read_dict_from_json("sea_grid.json")

# Récupération des coordonnées
coords = random_field["coords"]

x = coords[:, 0]
y = coords[:, 1]
z = coords[:, 2]

# Visualisation 3D
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

# Affichage des points
ax.scatter(x, y, z, s=2, alpha=0.5, c="royalblue")

# Labels
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_title("Grille 3D")

plt.tight_layout()
plt.show()
