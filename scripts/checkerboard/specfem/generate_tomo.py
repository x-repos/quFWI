"""Generate SPECFEM2D tomography file for checkerboard velocity model.

Velocity model: constant background 3000 m/s with 3x3 checkerboard anomaly
(+/-300 m/s) anchored at top-right corner of inversion box.
Acoustic medium (Vs=0), constant density (rho=1.0).
"""

import sys

import numpy as np

# Domain (meters)
ORIGIN_X, END_X = 0.0, 1500.0
ORIGIN_Z, END_Z = 0.0, 500.0

# Grid spacing (2m for sharp transition)
SPACING_X = 2.0
SPACING_Z = 2.0

NX = int((END_X - ORIGIN_X) / SPACING_X) + 1  # 751
NZ = int((END_Z - ORIGIN_Z) / SPACING_Z) + 1  # 251

# Material properties
RHO = 1.0   # matching Rasht-Behesht rho=1.0
VS = 0.0    # acoustic medium


def velocity_model(x_m, z_m):
    """Compute Vp(x,z) in m/s — checkerboard pattern."""
    x_km = x_m / 1000.0
    z_km = z_m / 1000.0

    # Constant background
    vp_km = 3.0

    # Checkerboard: 3x3, anchored at top-right corner of inversion box
    cb_x0, cb_x1 = 0.85, 1.20  # 0.35 km wide
    cb_z0, cb_z1 = 0.15, 0.40  # 0.25 km tall
    n_cells_x, n_cells_z = 3, 3

    checker = np.sin(n_cells_x * np.pi * (x_km - cb_x0) / (cb_x1 - cb_x0)) * \
              np.sin(n_cells_z * np.pi * (z_km - cb_z0) / (cb_z1 - cb_z0))

    # Mask: only apply inside checkerboard region (sharp tanh edges)
    mask_x = 0.5 * (1 + np.tanh(200 * (x_km - cb_x0))) * \
             0.5 * (1 + np.tanh(200 * (cb_x1 - x_km)))
    mask_z = 0.5 * (1 + np.tanh(200 * (z_km - cb_z0))) * \
             0.5 * (1 + np.tanh(200 * (cb_z1 - z_km)))
    mask = mask_x * mask_z

    vp_km += 0.3 * checker * mask

    return vp_km * 1000.0  # m/s


def main():
    x = np.linspace(ORIGIN_X, END_X, NX)
    z = np.linspace(ORIGIN_Z, END_Z, NZ)

    # Compute velocity on grid
    vp_grid = np.zeros((NZ, NX))
    for j in range(NZ):
        for i in range(NX):
            vp_grid[j, i] = velocity_model(x[i], z[j])

    vp_min, vp_max = vp_grid.min(), vp_grid.max()
    print(f"Tomo grid: NX={NX}, NZ={NZ}")
    print(f"Vp range: {vp_min:.1f} - {vp_max:.1f} m/s")
    print(f"Vs: {VS:.1f} m/s (acoustic)")
    print(f"Rho: {RHO:.1f}")

    # Write tomo file
    outfile = sys.argv[1] if len(sys.argv) > 1 else "DATA/tomo_checkerboard.dat"
    with open(outfile, "w") as f:
        # Header
        f.write(f"{ORIGIN_X} {ORIGIN_Z} {END_X} {END_Z}\n")
        f.write(f"{SPACING_X} {SPACING_Z}\n")
        f.write(f"{NX} {NZ}\n")
        f.write(f"{vp_min} {vp_max} {VS} {VS} {RHO} {RHO}\n")
        # Data: x varies fastest, then z
        for j in range(NZ):
            for i in range(NX):
                f.write(f"{x[i]:.1f} {z[j]:.1f} {vp_grid[j,i]:.2f} {VS:.1f} {RHO:.1f}\n")

    print(f"Written to {outfile}")


if __name__ == "__main__":
    main()
