from pathlib import Path

import lasio
import matplotlib.pyplot as plt
import numpy as np

import geomatrix

# File location
las_path = Path(
    "/home/ashraf/Desktop/GeoMatrix/data/"
    "_Gorgonichthys_1_suite3_supercombo_log_Gorgonichthys1_suite2_CMR.las"
)

# Check file
if not las_path.exists():
    raise FileNotFoundError(las_path)

# Read LAS
las = lasio.read(las_path)

print("=" * 65)
print("GEOMATRIX - GORGONICHTHYS-1 WELL LOG VISUALIZATION")
print("=" * 65)

print("\nGeoMatrix version:", geomatrix.__version__)
print("GeoMatrix location:", geomatrix.__file__)

print("\nWell information:")
print(las.well)

print("\nCurve information:")
for curve in las.curves:
    print(f"{curve.mnemonic:12s} | {curve.unit:10s} | {curve.descr}")

# Convert data to arrays
data = las.df()
depth = data.index.to_numpy()

# Select numerical curves, excluding depth
curves = [c for c in data.columns if np.issubdtype(data[c].dtype, np.number)]

if not curves:
    raise ValueError("No numerical curves found.")

# Plot
n = len(curves)

fig, axes = plt.subplots(
    1,
    n,
    figsize=(max(12, 2.5 * n), 11),
    sharey=True,
    squeeze=False,
)

axes = axes.ravel()

for ax, curve in zip(axes, curves):
    values = data[curve].to_numpy()

    ax.plot(values, depth, linewidth=0.7)
    ax.set_title(curve, fontweight="bold")
    ax.set_xlabel(curve)
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()

axes[0].set_ylabel("Depth")

fig.suptitle(
    "Gorgonichthys-1 | Well Log Composite",
    fontsize=15,
    fontweight="bold",
)

plt.tight_layout()

output = Path.home() / "Desktop" / "Gorgonichthys1_log_plot.png"
plt.savefig(output, dpi=300, bbox_inches="tight")

print("\nPlot saved:", output)

plt.show()
