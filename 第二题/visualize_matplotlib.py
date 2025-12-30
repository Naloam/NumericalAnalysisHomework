# visualize_matplotlib.py - Plot our VTK (CELL_DATA) with matplotlib
# Usage:
#   python visualize_matplotlib.py --dir output
#   python visualize_matplotlib.py --file output/step_000500_t_0.500000.vtk

import argparse
import glob
import os
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt


def read_vtk_cell_data_temperature(path: str) -> Tuple[int, int, np.ndarray]:
    """Read legacy VTK STRUCTURED_GRID with CELL_DATA Temperature.

    Returns (Nx, Ny, T[Ny, Nx]) for cell-centered values.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    nxp = nyp = None
    n_cells = None

    # Parse DIMENSIONS
    for line in lines:
        if line.strip().startswith("DIMENSIONS"):
            parts = line.strip().split()
            nxp, nyp = int(parts[1]), int(parts[2])
            break

    if nxp is None or nyp is None:
        raise RuntimeError("DIMENSIONS not found")

    Nx = nxp - 1
    Ny = nyp - 1

    # Find CELL_DATA
    cell_data_line = None
    for i, line in enumerate(lines):
        if line.strip().startswith("CELL_DATA"):
            cell_data_line = i
            n_cells = int(line.strip().split()[1])
            break

    if cell_data_line is None or n_cells is None:
        raise RuntimeError("CELL_DATA not found")

    # Find LOOKUP_TABLE after SCALARS
    start = None
    for i in range(cell_data_line, len(lines)):
        if lines[i].strip().startswith("LOOKUP_TABLE"):
            start = i + 1
            break

    if start is None:
        raise RuntimeError("LOOKUP_TABLE not found")

    vals = []
    for line in lines[start:]:
        s = line.strip()
        if not s:
            continue
        # stop if next section begins
        if s.startswith("FIELD"):
            break
        try:
            vals.append(float(s))
        except ValueError:
            continue
        if len(vals) >= n_cells:
            break

    if len(vals) != n_cells:
        raise RuntimeError(f"Temperature count mismatch: got {len(vals)} expected {n_cells}")

    T = np.array(vals, dtype=float).reshape((Ny, Nx))
    return Nx, Ny, T


def pick_latest_vtk(directory: str) -> str:
    files = sorted(glob.glob(os.path.join(directory, "step_*.vtk")))
    if not files:
        raise RuntimeError(f"No step_*.vtk found in: {directory}")
    # last filename corresponds to last step
    return files[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=str, default="", help="VTK file path")
    ap.add_argument("--dir", type=str, default="output", help="Directory containing step_*.vtk")
    ap.add_argument("--levels", type=int, default=21, help="Contour levels count")
    ap.add_argument("--vmin", type=float, default=None, help="Color min (default: data min)")
    ap.add_argument("--vmax", type=float, default=None, help="Color max (default: data max)")
    ap.add_argument("--save", type=str, default="temperature_visualization.png", help="Output png")
    args = ap.parse_args()

    vtk_path = args.file if args.file else pick_latest_vtk(args.dir)
    Nx, Ny, T = read_vtk_cell_data_temperature(vtk_path)

    x = np.linspace(0.0, 1.0, Nx)
    y = np.linspace(0.0, 1.0, Ny)
    X, Y = np.meshgrid(x, y)

    vmin = np.min(T) if args.vmin is None else args.vmin
    vmax = np.max(T) if args.vmax is None else args.vmax

    levels = np.linspace(vmin, vmax, max(2, args.levels))

    plt.figure(figsize=(18, 6))

    # (a) contourf + contour lines
    plt.subplot(1, 3, 1)
    cf = plt.contourf(X, Y, T, levels=levels, cmap="hot", extend="both")
    cl = plt.contour(X, Y, T, levels=levels, colors="black", linewidths=0.4, alpha=0.45)
    plt.clabel(cl, inline=True, fontsize=7, fmt="%1.1f")
    plt.title("(a) Temperature Contours")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis("equal")
    plt.grid(True, alpha=0.25)
    cbar = plt.colorbar(cf)
    cbar.set_label("Temperature")

    # (b) heatmap
    plt.subplot(1, 3, 2)
    im = plt.imshow(
        T,
        cmap="hot",
        origin="lower",
        extent=[0.0, 1.0, 0.0, 1.0],
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
    )
    plt.contour(X, Y, T, colors="white", linewidths=0.4, alpha=0.5)
    plt.title("(b) Temperature Heatmap")
    plt.xlabel("x")
    plt.ylabel("y")
    cbar = plt.colorbar(im)
    cbar.set_label("Temperature")

    # (c) centerline
    plt.subplot(1, 3, 3)
    center_j = Ny // 2
    center_line = T[center_j, :]
    plt.plot(x, center_line, "b-", linewidth=2.2, label=f"y≈{y[center_j]:.3f}")
    plt.fill_between(x, 0.0, center_line, alpha=0.25)
    plt.grid(True, alpha=0.3)
    plt.title("(c) Centerline Temperature")
    plt.xlabel("x")
    plt.ylabel("Temperature")
    plt.legend(loc="best")

    plt.figtext(
        0.5,
        0.02,
        f"File: {os.path.basename(vtk_path)} | Grid: {Nx}x{Ny} | Min={T.min():.3g} Max={T.max():.3g} Mean={T.mean():.3g}",
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="lightgray", alpha=0.7),
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(args.save, dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
