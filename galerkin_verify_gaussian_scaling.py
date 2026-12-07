"""
Verification of kinetic energy scaling for the unsteady Stokes solver.

Mathematical problem
--------------------
    du/dt - mu * Laplacian(u) + grad(p) = f
    div(u) = 0
    u = 0 on the boundary
    u(x, 0) = 0

Verification objectives
-----------------------
- Verify the quadratic dependence of kinetic energy on forcing amplitude.
- Compare kinetic energy histories for different forcing amplitudes.
- Examine the effect of Gaussian forcing location.
- Compute the limiting kinetic energy for constant Gaussian forcing.

Postprocessing methods
----------------------
- Load previously computed Galerkin FEM simulation results.
- Compare kinetic energies for forcing amplitudes of 1 and 100.
- Verify the expected kinetic energy scaling factor of 10^4.
- Estimate steady-state kinetic energy by averaging over the final 10%
  of the simulation.
- Check whether the kinetic energy has reached a steady-state plateau.

Outputs
-------
- Kinetic energy history plots.
- Final-time kinetic energies.
- Kinetic energy scaling ratios.
- Relative scaling errors.
"""


from pathlib import Path
import csv
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

N = 64
DT = 0.005
MODE = "G_0" #Options are "G_0" for Gaussian center at (0.5, 0.5) or "G_1" for Gaussian center at (0.75, 0.75)

PLATEAU_FRACTION = 0.1
PLATEAU_TOL = 1e-6

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    BASE_DIR
    / "results"
    / "galerkin_constant_gaussian"
    / f"N_{N}"
    / MODE
)

OUTPUT_DIR = DATA_DIR / "steady_energy_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DISCOVER ALL SIMULATION FILES
# ============================================================

files = sorted(
    DATA_DIR.glob(
        f"constant_gaussian_N_{N}_dt_{DT:g}_xc_*_yc_*_fs_*.npz"
    )
)

if not files:
    raise FileNotFoundError(
        f"No simulation files found in {DATA_DIR}"
    )

print(f"Found {len(files)} simulation files.")


# ============================================================
# EXTRACT STEADY-STATE ENERGY ESTIMATES
# ============================================================

results = []

for filename in files:

    with np.load(filename) as data:

        t = data["times"]
        E = data["energies"]

        xc, yc = data["center"]
        fs = float(data["forcing_multiplier"])

    # Final transient kinetic energy.
    E_final = E[-1]

    # Identify the final 10% of the simulation.
    plateau_mask = (
        t >= t[-1] - PLATEAU_FRACTION * (t[-1] - t[0])
    )

    E_plateau = E[plateau_mask]

    # Mean energy over the plateau.
    E_steady = np.mean(E_plateau)

    # Relative variation over the plateau.
    plateau_variation = (
        np.ptp(E_plateau) / abs(E_steady)
        if E_steady != 0 else np.nan
    )

    plateau_reached = (
        len(E_plateau) >= 2
        and plateau_variation < PLATEAU_TOL
    )

    # Normalize by the square of the forcing multiplier.
    E_normalized = (
        E_steady / fs**2 if fs != 0 else np.nan
    )

    results.append({
        "xc": float(xc),
        "yc": float(yc),
        "forcing_multiplier": fs,
        "T_final": t[-1],
        "E_final": E_final,
        "E_steady_estimate": E_steady,
        "E_normalized": E_normalized,
        "plateau_variation": plateau_variation,
        "plateau_reached": plateau_reached,
    })


# Sort by Gaussian center and forcing multiplier.
results.sort(
    key=lambda r: (
        r["xc"],
        r["yc"],
        r["forcing_multiplier"]
    )
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 100)
print("STEADY-STATE KINETIC ENERGY ESTIMATES")
print("=" * 100)

for r in results:

    print(
        f"\nGaussian center: "
        f"({r['xc']:g}, {r['yc']:g})"
    )

    print(
        f"Forcing multiplier:     "
        f"{r['forcing_multiplier']:g}"
    )

    print(
        f"Final kinetic energy:   "
        f"{r['E_final']:.10e}"
    )

    print(
        f"Steady energy estimate: "
        f"{r['E_steady_estimate']:.10e}"
    )

    print(
        f"Normalized energy:      "
        f"{r['E_normalized']:.10e}"
    )

    print(
        f"Plateau variation:      "
        f"{r['plateau_variation']:.4e}"
    )

    print(
        f"Plateau reached:        "
        f"{r['plateau_reached']}"
    )


# ============================================================
# SAVE RESULTS TO CSV
# ============================================================

with open(
    OUTPUT_DIR / "steady_kinetic_energies.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


# ============================================================
# GROUP RESULTS BY GAUSSIAN CENTER
# ============================================================

grouped = {}

for r in results:

    center = (r["xc"], r["yc"])
    fs = r["forcing_multiplier"]

    grouped.setdefault(center, {})[fs] = r


# ============================================================
# COMPARE FORCING MULTIPLIERS
# ============================================================

print("\n" + "=" * 100)
print("ENERGY SCALING BY GAUSSIAN CENTER")
print("=" * 100)

for center, runs in grouped.items():

    if 1.0 not in runs or 100.0 not in runs:
        print(f"Missing simulation pair for {center}")
        continue

    E1 = runs[1.0]["E_steady_estimate"]
    E100 = runs[100.0]["E_steady_estimate"]

    if E1 <= 0:
        print(f"Invalid baseline energy for {center}")
        continue

    ratio = E100 / E1
    relative_error = abs(ratio / 1e4 - 1)

    print(f"\nCenter: {center}")
    print(f"E_steady (fs=1):   {E1:.10e}")
    print(f"E_steady (fs=100): {E100:.10e}")
    print(f"Energy ratio:      {ratio:.10e}")
    print(f"Scaling error:     {relative_error:.4e}")


# ============================================================
# PLOT: STEADY ENERGY VS GAUSSIAN CENTER
# ============================================================

centers = sorted(grouped)

multipliers = sorted({
    r["forcing_multiplier"] for r in results
})

x = np.arange(len(centers))

fig, ax = plt.subplots(figsize=(8, 5))

width = 0.8 / len(multipliers)

for i, fs in enumerate(multipliers):

    energies = [
        grouped[center][fs]["E_normalized"]
        if fs in grouped[center] else np.nan
        for center in centers
    ]

    offset = (i - (len(multipliers) - 1) / 2) * width

    ax.bar(
        x + offset,
        energies,
        width=width,
        label=rf"$f_s={fs:g}$"
    )

ax.set_xticks(x)

ax.set_xticklabels([
    f"({xc:g}, {yc:g})"
    for xc, yc in centers
])

ax.set_xlabel("Gaussian center")

ax.set_ylabel(
    r"Normalized steady kinetic energy $E_{\mathrm{ss}}/f_s^2$"
)

ax.set_title(
    "Effect of Gaussian Center on Steady-State Kinetic Energy"
)

ax.ticklabel_format(
    axis="y",
    style="sci",
    scilimits=(0, 0)
)

ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "steady_energy_by_center.png",
    dpi=300
)

fig.savefig(
    OUTPUT_DIR / "steady_energy_by_center.pdf"
)

plt.close(fig)

# ============================================================
# PLOT: KINETIC ENERGY EVOLUTION FOR EACH GAUSSIAN CENTER
# ============================================================

for center, runs in sorted(grouped.items()):

    xc, yc = center

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, (fs, r) in enumerate(sorted(runs.items())):

        # Load the corresponding simulation data.
        filename = DATA_DIR / (
            f"constant_gaussian_N_{N}_dt_{DT:g}"
            f"_xc_{xc:g}_yc_{yc:g}_fs_{fs:g}.npz"
        )

        with np.load(filename) as data:

            t = data["times"]
            E = data["energies"]

        # Steady-state kinetic energy estimate.
        E_steady = r["E_steady_estimate"]

        # Exclude zero energy for logarithmic plotting.
        valid = (t > 0) & (E > 0)

        color = f"C{i % 10}"

        # Plot transient kinetic energy.
        ax.semilogy(
            t[valid],
            E[valid],
            color=color,
            linewidth=2,
            label=rf"$f_s={fs:g}$"
        )

        # Plot estimated steady-state kinetic energy.
        ax.axhline(
            E_steady,
            color=color,
            linestyle=":",
            linewidth=2,
            label=(
                rf"$E_{{\mathrm{{ss}}}}$, "
                rf"$f_s={fs:g}$"
            )
        )

    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Kinetic energy $E(t)$")

    ax.set_title(
        "Kinetic Energy Under Constant Gaussian Forcing\n"
        f"Gaussian center: ({xc:g}, {yc:g})"
    )

    ax.legend()
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()

    stem = (
        f"kinetic_energy_comparison_N_{N}_dt_{DT:g}"
        f"_xc_{xc:g}_yc_{yc:g}"
    )

    fig.savefig(
        OUTPUT_DIR / f"{stem}.png",
        dpi=300
    )

    plt.close(fig)

    print(f"Saved kinetic energy plot for center {center}")

# ============================================================
# PRINT FINAL KINETIC ENERGIES
# ============================================================

print("\n" + "=" * 80)
print("FINAL KINETIC ENERGIES")
print("=" * 80)

print(
    f"{'Gaussian center':<22}"
    f"{'Forcing multiplier':<22}"
    f"{'Final kinetic energy':<25}"
)

print("-" * 80)

for center, runs in sorted(grouped.items()):

    xc, yc = center

    for fs, r in sorted(runs.items()):

        center_str = f"({xc:g}, {yc:g})"

        print(
            f"{center_str:<22}"
            f"{fs:<22g}"
            f"{r['E_final']:<25.10e}"
        )

print("=" * 80)

print(f"\nResults saved in: {OUTPUT_DIR.resolve()}")

