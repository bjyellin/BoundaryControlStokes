"""
Unsteady incompressible Stokes solver using Galerkin FEM.

Mathematical problem
--------------------
    du/dt - mu * Laplacian(u) + grad(p) = f
    div(u) = 0

    Homogeneous Dirichlet velocity boundary conditions
    on the unit square.

Numerical methods
-----------------
- Taylor-Hood P2-P1 finite elements.
- Backward Euler time discretization.
- Constant-pressure nullspace treatment.
- PETSc MINRES solver with block preconditioning.

Supported experiments
---------------------
temporal_convergence:
    Manufactured solution verification using L2 and H1
    seminorm velocity errors under time-step refinement.

zero_forcing:
    Unforced kinetic energy decay.
    Comparison of final-time kinetic energies with
    continuous-time and backward Euler spectral references.
    Verification of spectral truncation error.

constant_gaussian:
    Single, double, and alternating Gaussian forcing.
    Investigation of kinetic energy scaling with forcing
    magnitude for multiple Gaussian centers.

Configuration
-------------
Select the experiment using EXPERIMENT.

Set N, MU, T_FINAL, and DT_VALUES to specify the
mesh resolution, viscosity, final time, and time steps.

For Gaussian forcing, configure FORCING_MODES,
GAUSSIAN_CENTERS, GAUSSIAN_SIGMA, GAUSSIAN_AMPLITUDE,
FORCING_MULTIPLIERS, and ALTERNATE_PERIOD.

Spectral verification requires the Stokes eigenpairs
and velocity mass matrix generated on the same mesh
with matching velocity degree-of-freedom ordering.

Outputs
-------
- Velocity snapshots.
- Kinetic energy histories.
- Temporal convergence data.
- Observed temporal convergence rates.
- Spectral verification results and relative errors.
- NPZ and CSV files organized by experiment under results/.

Additional plotting and velocity animation functions
are provided for visualization.

Usage
-----
    python galerkin_time_convergence.py
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from mpi4py import MPI
from petsc4py import PETSc

import ufl
import matplotlib.animation as animation
from basix.ufl import element
from dolfinx import default_real_type, fem
from dolfinx.mesh import CellType, create_rectangle, locate_entities_boundary
from dolfinx.fem import (
    Constant, Function, functionspace, dirichletbc,
    locate_dofs_topological, extract_function_spaces,
)
from dolfinx.fem.petsc import LinearProblem, create_vector

from scipy.sparse import load_npz



# # ============================================================
# # EXPERIMENT CONFIGURATION
# # ============================================================
# N = 64
# MU = 1.0
# T_FINAL = 1.0
# DT_VALUES = [0.1, 0.05, 0.025, 0.0125, 0.00625]
# OUTPUT_DIR = Path("results/galerkin_time_convergence/N_{}".format(N))

# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================
EXPERIMENT = "constant_gaussian"
# Options:
#   "temporal_convergence"
#   "zero_forcing"
#   "constant_gaussian"

N = 64
MU = 1.0
T_FINAL = 1.0


#All forcing modes are FORCING_MODES = ["G_0", "0_G", "G1_G2", "alt_G1_G2" ]
FORCING_MODES = [
    "G_0" 
]

ALTERNATE_PERIOD = 0.25

EIGEN_DIR = Path(f"results/stokes_eigenfunctions/N_{N}")

if EXPERIMENT == "temporal_convergence":
    DT_VALUES = [0.1, 0.05, 0.025, 0.0125, 0.00625]
    OUTPUT_DIR = Path(f"results/galerkin_time_convergence/N_{N}")

elif EXPERIMENT == "zero_forcing":
    DT_VALUES = [0.01, 0.005, 0.0025, 0.00125]
    OUTPUT_DIR = Path(f"results/galerkin_zero_forcing/N_{N}")

elif EXPERIMENT == "constant_gaussian":
    DT_VALUES = [0.005]
    OUTPUT_DIR = Path(f"results/galerkin_constant_gaussian/N_{N}")
    
    GAUSSIAN_CENTERS = [
    (0.25, 0.25),
    (0.5, 0.5),
    (0.75, 0.75),
]
    GAUSSIAN_SIGMA = 0.08
    GAUSSIAN_AMPLITUDE = 1

    FORCING_MULTIPLIERS = [1.0, 100.0]

    FORCING_MODES = ["G_0"]

else:
    raise ValueError(f"Unknown experiment: {EXPERIMENT}")


def solve_for_dt(
    msh, V, Q, bcs, dt, experiment,
    forcing_mode=None,
    gaussian_center=None,
    forcing_multiplier=1.0,
):
    """Run one Galerkin/backward Euler experiment for a given dt."""
    if dt <= 0 or T_FINAL <= 0:
        raise ValueError("dt and T_FINAL must be positive")

    nsteps = int(round(T_FINAL / dt))
    if not np.isclose(nsteps * dt, T_FINAL):
        raise ValueError("T_FINAL must be an integer multiple of dt")

    x = ufl.SpatialCoordinate(msh)
    time = Constant(msh, PETSc.ScalarType(0.0))
    mu = Constant(msh, PETSc.ScalarType(MU))

    # Common initial condition
    psi = ufl.sin(ufl.pi * x[0])**2 * ufl.sin(ufl.pi * x[1])**2
    u0 = ufl.as_vector((psi.dx(1), -psi.dx(0)))

    #Initialize u_prev
    u_prev = Function(V)

    if experiment == "temporal_convergence":
        u_exact = ufl.exp(-time) * u0
        forcing = -u_exact - mu * ufl.div(ufl.grad(u_exact))

    elif experiment == "zero_forcing":
        u_exact = None
        forcing = Constant(
            msh, np.zeros(msh.geometry.dim, dtype=PETSc.ScalarType)
        )

    elif experiment == "constant_gaussian":
        u_exact = None

        # xc, yc = GAUSSIAN_CENTER
        # xc2 , yc2 = 1.0 - xc, 1.0 - yc
        # sigma = GAUSSIAN_SIGMA
        # r2 = ((x[0] - xc)**2 + (x[1] - yc)**2)
        # r22 = ((x[0] - xc2)**2 + (x[1] - yc2)**2)
        # G = GAUSSIAN_AMPLITUDE * ufl.exp(-r2 / (2.0 * sigma**2))
        # G2 = GAUSSIAN_AMPLITUDE * ufl.exp(-r2 / (2.0 * (sigma/2.0)**2))
        # forcing = 100*ufl.as_vector((G, 0.0))

        # u_prev.x.array[:] = 0.0
        xc, yc = gaussian_center
        xc2, yc2 = 1.0 - xc, 1.0 - yc
        sigma = GAUSSIAN_SIGMA

        r1_sq = (x[0] - xc) ** 2 + (x[1] - yc) ** 2
        r2_sq = (x[0] - xc2) ** 2 + (x[1] - yc2) ** 2

        G1 = GAUSSIAN_AMPLITUDE * ufl.exp(-r1_sq / (2.0 * sigma**2))
        G2 = GAUSSIAN_AMPLITUDE * ufl.exp(-r2_sq / (2.0 * (sigma ** 2)))

        w1 = Constant(msh, PETSc.ScalarType(0.0))
        w2 = Constant(msh, PETSc.ScalarType(0.0))

        if forcing_mode == "G_0":
            w1.value = PETSc.ScalarType(1.0)
            w2.value = PETSc.ScalarType(0.0)
        elif forcing_mode == "0_G":
            w1.value = PETSc.ScalarType(0.0)
            w2.value = PETSc.ScalarType(1.0)
        elif forcing_mode == "G1_G2":
            w1.value = PETSc.ScalarType(1.0)
            w2.value = PETSc.ScalarType(1.0)
        elif forcing_mode == "alt_G1_G2":
            # Initial weights at t = 0; updated dynamically in the time loop
            w1.value = PETSc.ScalarType(1.0)
            w2.value = PETSc.ScalarType(0.0)
        else:
            raise ValueError(f"Unknown forcing_mode: {forcing_mode}")

        if forcing_mode in ("G_0", "0_G"):
            forcing = forcing_multiplier * ufl.as_vector(
                (w1 * G1, w2 * G1)
            )
        else:
            forcing = forcing_multiplier * ufl.as_vector(
                (w1 * G1, w2 * G2)
            )

        u_prev.x.array[:] = 0.0

    else:
        raise ValueError(f"Unknown experiment: {experiment}")

    if experiment in ("temporal_convergence", "zero_forcing"):
        u_prev.interpolate(
            fem.Expression(u0, V.element.interpolation_points)
        )

    u_prev.x.scatter_forward()

    # Compile once; this form uses the current values of u_prev.
    energy_form = fem.form(
        0.5 * ufl.inner(u_prev, u_prev) * ufl.dx
    )

    def compute_energy():
        local = fem.assemble_scalar(energy_form)
        total = msh.comm.allreduce(local, op=MPI.SUM)
        return float(np.real(total))

    times = [0.0]
    energies = [compute_energy()]

    u, p = ufl.TrialFunction(V), ufl.TrialFunction(Q)
    v, q = ufl.TestFunction(V), ufl.TestFunction(Q)

    a_ufl = [
        [
            ((1.0 / dt) * ufl.inner(u, v)
             + mu * ufl.inner(ufl.grad(u), ufl.grad(v))) * ufl.dx,
            ufl.inner(p, ufl.div(v)) * ufl.dx,
        ],
        [
            ufl.inner(ufl.div(u), q) * ufl.dx,
            None,
        ],
    ]
    L_ufl = [
        (ufl.inner(forcing, v)
         + (1.0 / dt) * ufl.inner(u_prev, v)) * ufl.dx,
        ufl.ZeroBaseForm((q,)),
    ]
    p_mass = fem.form(ufl.inner(p, q) * ufl.dx)
    a00 = fem.form(a_ufl[0][0])
    P = [[a00, None], [None, p_mass]]

    problem = LinearProblem(
        a_ufl, L_ufl,
        kind="nest", bcs=bcs, P=P,
        petsc_options_prefix="galerkin_time_convergence_",
        petsc_options={
            "ksp_type": "minres",
            "ksp_rtol": 1e-10,
            "pc_type": "fieldsplit",
            "pc_fieldsplit_type": "additive",
            "fieldsplit_0_ksp_type": "preonly",
            "fieldsplit_0_pc_type": "gamg",
            "fieldsplit_1_ksp_type": "preonly",
            "fieldsplit_1_pc_type": "jacobi",
        },
    )

    null_vec = create_vector(extract_function_spaces(fem.form(L_ufl)), "nest")
    null_vecs = null_vec.getNestSubVecs()
    null_vecs[0].set(0.0)
    null_vecs[1].set(1.0)
    null_vec.normalize()
    nsp = PETSc.NullSpace().create(vectors=[null_vec])
    problem.A.setNullSpace(nsp)

    problem.A.getNestSubMatrix(0, 0).setOption(PETSc.Mat.Option.SPD, True)
    problem.P_mat.getNestSubMatrix(0, 0).setOption(PETSc.Mat.Option.SPD, True)
    problem.P_mat.getNestSubMatrix(1, 1).setOption(PETSc.Mat.Option.SPD, True)

    nsteps = int(round(T_FINAL / dt))
    if not np.isclose(nsteps * dt, T_FINAL):
        raise ValueError("T_FINAL must be an integer multiple of dt")

    # #Time stepping loop
    # for n in range(nsteps):
    #     time.value = PETSc.ScalarType((n + 1) * dt)
    #     u_h, p_h = problem.solve()
    #     if problem.solver.getConvergedReason() <= 0:
    #         raise RuntimeError(f"Linear solver failed for dt={dt}, step={n+1}")
    #     u_h.x.scatter_forward()
    #     u_prev.x.array[:] = u_h.x.array
    #     u_prev.x.scatter_forward()

    #     times.append((n+1)*dt)
    #     energies.append(compute_energy())

    # # The Constant 'time' now equals T_FINAL.
    # e = u_h - u_exact
    # l2_local = fem.assemble_scalar(fem.form(ufl.inner(e, e) * ufl.dx))
    # h1_local = fem.assemble_scalar(
    #     fem.form(ufl.inner(ufl.grad(e), ufl.grad(e)) * ufl.dx)
    # )
    # l2 = np.sqrt(msh.comm.allreduce(l2_local, op=MPI.SUM))
    # h1_semi = np.sqrt(msh.comm.allreduce(h1_local, op=MPI.SUM))
    # return float(l2), float(h1_semi), times, energies

    # ========================================================
    # TIME STEPPING
    # ========================================================
    velocity_snapshots = [u_prev.x.array.copy()] # Store initial velocity snapshot
    for n in range(nsteps):
        t = (n + 1) * dt
        time.value = PETSc.ScalarType(t)

        if experiment == "constant_gaussian" and forcing_mode == "alt_G1_G2":
            phase = int(np.floor(t / ALTERNATE_PERIOD)) % 2
            if phase == 0:
                w1.value = PETSc.ScalarType(1.0)
                w2.value = PETSc.ScalarType(0.0)
            else:
                w1.value = PETSc.ScalarType(0.0)
                w2.value = PETSc.ScalarType(1.0)

        u_h, p_h = problem.solve()

        if problem.solver.getConvergedReason() <= 0:
            raise RuntimeError(
                f"Linear solver failed for dt={dt}, step={n + 1}"
            )

        u_h.x.scatter_forward()

        # Store the new velocity before evaluating its energy.
        u_prev.x.array[:] = u_h.x.array
        u_prev.x.scatter_forward()

        times.append(t)
        energies.append(compute_energy())
        velocity_snapshots.append(u_prev.x.array.copy()) # Store velocity snapshot

    result = {
        "dt": dt,
        "times": np.asarray(times),
        "energies": np.asarray(energies),
        "velocity_snapshots": np.stack(velocity_snapshots)
    }

    # Exact-solution errors are meaningful only for the MMS test.
    if experiment == "temporal_convergence":
        e = u_prev - u_exact

        l2_local = fem.assemble_scalar(
            fem.form(ufl.inner(e, e) * ufl.dx)
        )
        h1_local = fem.assemble_scalar(
            fem.form(ufl.inner(ufl.grad(e), ufl.grad(e)) * ufl.dx)
        )

        result["L2_error"] = float(np.sqrt(np.real(
            msh.comm.allreduce(l2_local, op=MPI.SUM)
        )))
        result["H1_semi_error"] = float(np.sqrt(np.real(
            msh.comm.allreduce(h1_local, op=MPI.SUM)
        )))

    return result

def save_temporal_convergence(results):
    dts = np.array([r["dt"] for r in results])
    l2s = np.array([r["L2_error"] for r in results])
    h1s = np.array([r["H1_semi_error"] for r in results])

    np.savez_compressed(
        OUTPUT_DIR / f"temporal_convergence_data_N_{N}.npz",
        dt_values=dts,
        L2_errors=l2s,
        H1_semi_errors=h1s,
        N=N,
        T_final=T_FINAL,
        mu=MU,
    )

    np.savetxt(
        OUTPUT_DIR / f"errors_N_{N}.csv",
        np.column_stack((dts, l2s, h1s)),
        delimiter=",",
        header="dt,u_L2,u_H1_seminorm",
        comments="",
    )

    print("\nObserved convergence rates:")
    for i in range(1, len(dts)):
        r2 = np.log(l2s[i-1] / l2s[i]) / np.log(dts[i-1] / dts[i])
        r1 = np.log(h1s[i-1] / h1s[i]) / np.log(dts[i-1] / dts[i])
        print(f"dt={dts[i]:.6f}: L2 rate={r2:.3f}, H1 rate={r1:.3f}")


def save_zero_forcing(results):
    for r in results:
        dt = r["dt"]
        times = r["times"]
        energies = r["energies"]

        stem = f"zero_forcing_energy_N_{N}_dt_{dt:g}"

        np.savez_compressed(
            OUTPUT_DIR / f"{stem}.npz",
            times=times,
            energies=energies,
            initial_velocity=r["velocity_snapshots"][0],
            final_velocity=r["velocity_snapshots"][-1],
            N=N,
            dt=dt,
            T_final=T_FINAL,
            mu=MU,)

        np.savetxt(
            OUTPUT_DIR / f"{stem}.csv",
            np.column_stack((times, energies)),
            delimiter=",",
            header="time,kinetic_energy",
            comments="",
        )

        print(f"\nZero forcing: dt={dt}")
        print(f"Initial kinetic energy: {energies[0]:.8e}")
        print(f"Final kinetic energy:   {energies[-1]:.8e}")
        print(f"Maximum energy increase: "
              f"{max(0.0, np.max(np.diff(energies))):.3e}")
        
def compute_spectral_reference(initial_velocity):
    """
    Compute the Stokes spectral projection coefficients
    of the initial velocity.

    Assumes that the saved eigenvectors and mass matrix
    use the same velocity DOF ordering as initial_velocity.
    """

    eigen_file = EIGEN_DIR / "stokes_eigenpairs.npz"
    mass_file = EIGEN_DIR / "mass_matrix.npz"

    with np.load(eigen_file) as data:
        eigenvalues = data["eigenvalues"]
        eigenvectors = data["eigenvectors"]

    M = load_npz(mass_file)

    U0 = np.asarray(initial_velocity).reshape(-1)

    # Check dimensions
    if M.shape != (len(U0), len(U0)):
        raise ValueError(
            "Mass matrix and initial velocity dimensions "
            "do not match."
        )

    # Ensure eigenvectors are stored as columns
    if eigenvectors.shape[0] != len(U0):
        eigenvectors = eigenvectors.T

    if eigenvectors.shape != (len(U0), len(eigenvalues)):
        raise ValueError(
            "Eigenvector dimensions do not match."
        )

    # Sort eigenpairs in ascending eigenvalue order
    order = np.argsort(eigenvalues)

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order].copy()

    # Mass-normalize each eigenvector
    for j in range(len(eigenvalues)):
        Uj = eigenvectors[:, j]

        norm_M = np.sqrt(
            np.real(np.vdot(Uj, M @ Uj))
        )

        eigenvectors[:, j] /= norm_M

    # Compute spectral projection coefficients
    coefficients = eigenvectors.conj().T @ (M @ U0)

    # Kinetic energy associated with each eigenmode
    modal_energies = 0.5 * np.abs(coefficients)**2

    # Initial kinetic energy
    E0 = 0.5 * np.real(np.vdot(U0, M @ U0))

    print("\nStokes spectral reference:")
    print(f"Initial kinetic energy: {E0:.12e}")

    print(
        f"{'Mode':>6} "
        f"{'Eigenvalue':>18} "
        f"{'Coefficient':>18} "
        f"{'Modal energy':>18}"
    )

    for j in range(len(eigenvalues)):
        print(
            f"{j+1:6d} "
            f"{eigenvalues[j]:18.10f} "
            f"{coefficients[j]:18.10e} "
            f"{modal_energies[j]:18.10e}"
        )

    print(f"\nFirst eigenvalue: {eigenvalues[0]:.12f}")
    print(f"First-mode energy: {modal_energies[0]:.12e}")

    print(
        "Fraction of initial energy captured: "
        f"{np.sum(modal_energies) / E0:.8f}"
    )

    # Verify mass orthonormality
    gram = eigenvectors.conj().T @ (M @ eigenvectors)

    orthogonality_error = np.max(
        np.abs(gram - np.eye(len(eigenvalues)))
    )

    print(
        f"Mass orthonormality error: "
        f"{orthogonality_error:.12e}"
    )

    return {
        "eigenvalues": eigenvalues,
        "coefficients": coefficients,
        "modal_energies": modal_energies,
        "E0": E0,
    }

def verify_spectral_truncation(spectral):

    eigenvalues = spectral["eigenvalues"]
    E0 = spectral["E0"]

    E_ref = compute_continuous_energy_reference(
        [T_FINAL], spectral
    )[0]

    # Upper bound on the neglected modal energy
    tail_bound = E0 * np.exp(
        -2.0 * MU * eigenvalues[-1] * T_FINAL
    )

    relative_tail_bound = tail_bound / E_ref

    print("\nSpectral truncation verification")
    print(f"Number of eigenmodes: {len(eigenvalues)}")
    print(f"Largest eigenvalue: {eigenvalues[-1]:.12e}")
    print(f"Reference energy: {E_ref:.12e}")
    print(f"Spectral tail bound: {tail_bound:.12e}")
    print(f"Relative tail bound: {relative_tail_bound:.12e}")

def compute_continuous_energy_reference(times, spectral):
    """
    Evaluate the truncated continuous-time Stokes
    spectral energy reference.
    """

    times = np.atleast_1d(times)

    eigenvalues = spectral["eigenvalues"]
    modal_energies = spectral["modal_energies"]

    decay = np.exp(
        -2.0 * MU
        * np.outer(times, eigenvalues)
    )

    return decay @ modal_energies

def compute_backward_euler_energy_reference(
    times, dt, spectral
):
    """
    Evaluate the truncated backward Euler spectral
    energy reference at discrete time levels.
    """

    times = np.atleast_1d(times)

    eigenvalues = spectral["eigenvalues"]
    modal_energies = spectral["modal_energies"]

    nsteps = np.rint(times / dt).astype(int)

    if not np.allclose(times, nsteps * dt):
        raise ValueError("Times must be discrete time levels.")

    decay = np.exp(
        -2.0 * np.outer(
            nsteps,
            np.log1p(MU * eigenvalues * dt)
        )
    )

    return decay @ modal_energies

def plot_zero_forcing_energy_decay(results):
    """
    Compare unforced kinetic energy decay for different
    time-step sizes using regular sampling in time.
    """

    lambda_1 = 52.3447153359
    dt_sample = 0.01

    fig, ax = plt.subplots(figsize=(9, 6))

    for r in results:
        dt = r["dt"]
        times = r["times"]
        energies = r["energies"]

        stride = int(round(dt_sample / dt))

        ax.semilogy(
            times[::stride],
            energies[::stride],
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=rf"Galerkin FEM, $\Delta t={dt:g}$"
        )

    # Continuous Stokes energy decay bound
    E0 = results[0]["energies"][0]

    t_ref = np.linspace(0, T_FINAL, 1001)

    E_bound = E0 * np.exp(
        -2.0 * MU * lambda_1 * t_ref
    )

    ax.semilogy(
        t_ref,
        E_bound,
        "k--",
        linewidth=2,
        label="Continuous Stokes energy bound"
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Kinetic Energy")
    ax.set_title(
        "Unforced Kinetic Energy Decay\n"
        rf"$N={N}$, $\mu={MU:g}$"
    )

    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    filename = OUTPUT_DIR / f"energy_decay_comparison_N_{N}.png"

    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {filename}") 

def plot_final_time_kinetic_energy(results):
    """
    Plot final-time kinetic energy versus time-step size.
    """

    dts = np.array([r["dt"] for r in results])
    final_energies = np.array([
        r["energies"][-1] for r in results
    ])

    order = np.argsort(dts)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.loglog(
        dts[order],
        final_energies[order],
        "o-",
        linewidth=2,
        label="Galerkin FEM"
    )

    ax.set_xlabel(r"Time-step size $\Delta t$")
    ax.set_ylabel(r"Final kinetic energy $E(1)$")

    ax.set_title(
        "Final-Time Kinetic Energy Under Time-Step Refinement"
    )

    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    filename = OUTPUT_DIR / f"final_time_energy_N_{N}.png"

    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\nFinal-time kinetic energies:")
    print(f"{'dt':>12} {'E(T)':>20}")

    for dt, energy in zip(dts, final_energies):
        print(f"{dt:12.6f} {energy:20.12e}")

    print(f"\nSaved: {filename}")
# def save_constant_gaussian(results, V):
#     for r in results:
#         dt = r["dt"]
#         stem = (f"constant_gaussian_N_{N}_dt_{dt:g}"
#                 f"_xc_{GAUSSIAN_CENTER[0]:g}_yc_{GAUSSIAN_CENTER[1]:g}")

#         np.savez_compressed(
#             OUTPUT_DIR / f"{stem}.npz",
#             times=r["times"],
#             energies=r["energies"],
#             velocity_snapshots=r["velocity_snapshots"],
#             xy=V.tabulate_dof_coordinates()[:, :2],
#             N=N,
#             dt=dt,
#             T_final=T_FINAL,
#             mu=MU,
#             center=np.asarray(GAUSSIAN_CENTER),
#             sigma=GAUSSIAN_SIGMA,
#             amplitude=GAUSSIAN_AMPLITUDE,
#             forcing_multiplier=FORCING_MULTIPLIER,
#         )

def save_constant_gaussian(
    results, V, mode,
    gaussian_center,
    forcing_multiplier,
):

    mode_dir = OUTPUT_DIR / mode
    mode_dir.mkdir(parents=True, exist_ok=True)

    for r in results:
        dt = r["dt"]

        stem = (
            f"constant_gaussian_N_{N}_dt_{dt:g}"
            f"_xc_{gaussian_center[0]:g}"
            f"_yc_{gaussian_center[1]:g}"
            f"_fs_{forcing_multiplier:g}")

        np.savez_compressed(
            mode_dir / f"{stem}.npz",
            times=r["times"],
            energies=r["energies"],
            velocity_snapshots=r["velocity_snapshots"],
            xy=V.tabulate_dof_coordinates()[:, :2],
            N=N,
            dt=dt,
            T_final=T_FINAL,
            mu=MU,
            center=np.asarray(gaussian_center),
            sigma=GAUSSIAN_SIGMA,
            amplitude=GAUSSIAN_AMPLITUDE,
            forcing_multiplier=forcing_multiplier,
            forcing_mode=mode,
            alternate_period=ALTERNATE_PERIOD,
        )

def animate_velocity_snapshots(
    velocity_snapshots, times, V, dt, output_dir, mode):
    comm = V.mesh.comm

    if comm.size != 1:
        raise NotImplementedError(
            "This animation function expects a serial DOLFINx run."
        )

    output_dir = Path(output_dir) / mode
    output_dir.mkdir(parents=True, exist_ok=True)

    snapshots = np.asarray(velocity_snapshots)
    times = np.asarray(times)

    # Assumes a blocked, two-component nodal Lagrange velocity space.
    if V.dofmap.index_map_bs != 2:
        raise ValueError("Expected a blocked 2D vector function space.")

    xy = V.tabulate_dof_coordinates()[:, :2]

    if snapshots.shape != (len(times), 2 * len(xy)):
        raise ValueError("Snapshot shape does not match times and velocity DOFs.")

    velocity = snapshots.reshape(len(times), len(xy), 2)
    triangulation = mtri.Triangulation(xy[:, 0], xy[:, 1])

    for component in range(2):
        values = velocity[:, :, component]
        vmax = np.max(np.abs(values))
        vmax = vmax if vmax > 0 else 1.0
        levels = np.linspace(-vmax, vmax, 41)

        fig, ax = plt.subplots()
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        contour = ax.tricontourf(
            triangulation, values[0], levels=levels, cmap="RdBu_r"
        )
        fig.colorbar(contour, ax=ax, label=f"u{component + 1}")
        title = ax.set_title("")

        def update(step):
            nonlocal contour
            contour.remove()
            contour = ax.tricontourf(
                triangulation, values[step],
                levels=levels, cmap="RdBu_r"
            )
            title.set_text(
                f"u{component + 1}, t={times[step]:.3f}, dt={dt:g}"
            )

        ani = animation.FuncAnimation(
            fig, update, frames=len(times), blit=False
        )
        
        xc, yc = GAUSSIAN_CENTER

        center_dir = output_dir / f"center_{xc:g}_{yc:g}"

        component_dir = center_dir / f"R{component + 1}"
        component_dir.mkdir(parents=True, exist_ok=True)

        gif_file = component_dir / f"u{component + 1}_dt_{dt:g}.gif"

        ani.save(
            gif_file,
            writer=animation.PillowWriter(fps=20)
        )

        print(f"Saved: {gif_file}")
        
        plt.close(fig)

def main():
    comm = MPI.COMM_WORLD
    msh = create_rectangle(
        comm, [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
        (N, N), CellType.triangle,
    )
    gdim = msh.geometry.dim
    P2 = element("Lagrange", msh.basix_cell(), degree=2,
                 shape=(gdim,), dtype=default_real_type)
    P1 = element("Lagrange", msh.basix_cell(), degree=1,
                 dtype=default_real_type)
    V = functionspace(msh, P2)
    Q = functionspace(msh, P1)

    def boundary(x):
        return (np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
                | np.isclose(x[1], 0.0) | np.isclose(x[1], 1.0))

    facets = locate_entities_boundary(msh, msh.topology.dim - 1, boundary)
    dofs = locate_dofs_topological(V, msh.topology.dim - 1, facets)
    bc = dirichletbc(np.zeros(gdim, dtype=PETSc.ScalarType), dofs, V)

    results = []

    if EXPERIMENT == "constant_gaussian":

        for mode in FORCING_MODES:

            for center in GAUSSIAN_CENTERS:

                for fs in FORCING_MULTIPLIERS:

                    results = []

                    for dt in DT_VALUES:

                        if comm.rank == 0:
                            print(
                                f"\nRunning {EXPERIMENT}"
                                f"\nMode: {mode}"
                                f"\nCenter: {center}"
                                f"\nForcing multiplier: {fs}"
                                f"\nN: {N}"
                                f"\ndt: {dt}"
                            )

                        results.append(
                            solve_for_dt(
                                msh, V, Q, [bc],
                                dt, EXPERIMENT,
                                forcing_mode=mode,
                                gaussian_center=center,
                                forcing_multiplier=fs,
                            )
                        )

                    if comm.rank == 0:

                        save_constant_gaussian(
                            results,
                            V,
                            mode,
                            gaussian_center=center,
                            forcing_multiplier=fs,
                        )
    else:
        # results = []
        for dt in DT_VALUES:
            if comm.rank == 0:
                print(f"Running {EXPERIMENT}: N={N}, dt={dt}")

            results.append(
                solve_for_dt(msh, V, Q, [bc], dt, EXPERIMENT)
            )

        if comm.rank == 0:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            if EXPERIMENT == "temporal_convergence":
                save_temporal_convergence(results)
            # elif EXPERIMENT == "zero_forcing":
            #     save_zero_forcing(results)
            #     plot_zero_forcing_energy_decay(results)
            #     plot_final_time_kinetic_energy(results)
            elif EXPERIMENT == "zero_forcing":
                save_zero_forcing(results)

                # Extract initial velocity from the time-dependent solver
                initial_velocity = results[0]["velocity_snapshots"][0]

                # Compute eigenvalues and modal energy coefficients
                spectral = compute_spectral_reference(initial_velocity)

                verify_spectral_truncation(spectral)

                # Compute continuous-time reference at T_FINAL
                E_ref = compute_continuous_energy_reference(
                    [T_FINAL], spectral
                )[0]

                print(
                    f"\nContinuous-time reference at "
                    f"T={T_FINAL:g}: {E_ref:.12e}"
                )

                # Compare FEM results with spectral references
                print("\nFinal-time energy verification:")

                print(
                    f"{'dt':>12} "
                    f"{'FEM energy':>20} "
                    f"{'BE reference':>20} "
                    f"{'Continuous ref.':>20}"
                )

                for r in results:

                    dt = r["dt"]
                    E_FEM = r["energies"][-1]

                    E_BE = compute_backward_euler_energy_reference(
                        [T_FINAL], dt, spectral
                    )[0]


                    rel_error_BE = abs(E_FEM - E_BE) / abs(E_BE)
                    rel_error_cont = abs(E_FEM - E_ref) / abs(E_ref)

                    print(
                        f"{'dt':>12} "
                        f"{'FEM energy':>20} "
                        f"{'BE reference':>20} "
                        f"{'Continuous ref.':>20} "
                        f"{'Rel. error BE':>15} "
                        f"{'Rel. error cont.':>15}"
                    )

                    print(
                        f"{dt:12.6f} "
                        f"{E_FEM:20.12e} "
                        f"{E_BE:20.12e} "
                        f"{E_ref:20.12e}"
                        f"{rel_error_BE:15.6e} "
                        f"{rel_error_cont:15.6e}"
                    )

                # Temporarily disable plotting
                # plot_zero_forcing_energy_decay(results)
                # plot_final_time_kinetic_energy(results)

    # results = []
    # L2_errors = []
    # H1_semi_errors = []
    
    

    # for dt in DT_VALUES:
    #     print("Running for dt =", dt)
    #     l2, h1_semi, times, energies = solve_for_dt(msh, V, Q, [bc], dt)

    #     L2_errors.append(l2)
    #     H1_semi_errors.append(h1_semi)

    #     results.append((dt, l2, h1_semi, energies))

    #     # if comm.rank == 0:
    #     #     print(
    #     #         f"dt={dt:.6f}  "
    #     #         f"L2={l2:.8e}  "
    #     #         f"H1_semi={h1_semi:.8e}"
    #     #     )

    # if comm.rank != 0:
    #     return

    # OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # results = np.asarray(results)

    # dts, l2s, h1s = results.T

    # # Save results as NumPy arrays
    # # Save convergence data
    # np.savez_compressed(
    #     OUTPUT_DIR / f"temporal_convergence_data_N_{N}.npz",
    #     dt_values=dts,
    #     L2_errors=l2s,
    #     H1_semi_errors=h1s,
    #     N=N,
    #     T_final=T_FINAL,
    #     mu=MU,
    # )

    # # Save CSV
    # np.savetxt(
    #     OUTPUT_DIR / f"errors_N_{N}.csv",
    #     results,
    #     delimiter=",",
    #     header="dt,u_L2,u_H1_seminorm",
    #     comments=""
    # )

    # print("\nObserved convergence rates:")
    # for i in range(1, len(dts)):
    #     r2 = np.log(l2s[i-1] / l2s[i]) / np.log(dts[i-1] / dts[i])
    #     r1 = np.log(h1s[i-1] / h1s[i]) / np.log(dts[i-1] / dts[i])
    #     print(f"dt={dts[i]:.6f}: L2 rate={r2:.3f}, H1 rate={r1:.3f}")

    

if __name__ == "__main__":
    main()
