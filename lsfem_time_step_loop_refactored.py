"""
Time-Dependent Stokes Solver: LSFEM Experiment Driver

Purpose:
    Solve the time-dependent incompressible Stokes equations
    on the unit square using the velocity-vorticity-pressure
    least-squares finite element method (LSFEM) with backward
    Euler time discretization.

    The default finite element spaces are continuous piecewise
    linear elements for vorticity and pressure and continuous
    piecewise quadratic elements for velocity.

Available experiments:
    - mms_smooth: Smooth manufactured solution.
    - mms_localized: Localized manufactured solution.
    - constant_gaussian: Constant Gaussian forcing.
    - alternating_gaussian: Alternating Gaussian forcing.
    - zero_forcing: Kinetic energy decay of unforced flow.

Numerical verification:
    - Spatial convergence for manufactured solutions.
    - Evolution of velocity, pressure, and vorticity errors.
    - Kinetic energy evolution under Gaussian forcing.
    - Quadratic scaling of kinetic energy with forcing magnitude.
    - Comparison of final-time kinetic energies with independently
      computed steady LSFEM reference energies.
    - Kinetic energy decay for the unforced Stokes equations.

Configuration:
    Select experiments using RUN_EXPERIMENTS.
    Set mesh resolutions and output options in EXPERIMENTS.
    Set T_final, dt, and mu to specify the final simulation time,
    time-step size, and viscosity, respectively.

    For constant Gaussian forcing, the code automatically loops
    over GAUSSIAN_CENTERS and FORCING_MULTIPLIERS.
    For alternating Gaussian forcing, T_switch specifies the
    duration for which each Gaussian remains active.

Outputs:
    - NumPy (.npz) files containing energy and error histories.
    - Spatial convergence and time-evolution plots.
    - Velocity fields in XDMF format.
    - Optional velocity snapshots and visualization frames.
    - LaTeX tables comparing steady and unsteady kinetic energies.

Dependencies:
    solver.py
    problem_settings.py
    LSFEMStokesVorticityPressure.py

Usage:
    python lsfem_time_step_loop_refactored.py

    Numerical results are saved under the results/ directory.
"""

import numpy as np
import matplotlib.pyplot as plt
import basix.ufl
import ufl
import os
from dolfinx import fem, mesh
from problem_settings import Stokes_Problem 
from pathlib import Path
from mpi4py import MPI
from solver import setup_and_solve_stokes
import dolfinx.fem.petsc
import dolfinx
from problem_settings import weighted
from LSFEMStokesVorticityPressure import LSFEMStokesVorticityPressureClass

# -----------------------------------------------------------------------------
# 1. Experiment configuration
# -----------------------------------------------------------------------------

# Add/remove names here to choose which experiments to run.
RUN_EXPERIMENTS = ["constant_gaussian"] #["mms_smooth", "mms_localized", "alternating_gaussian", "constant_gaussian", "zero_forcing"]
# For both manufactured-solution tests and the Gaussian experiment, use:
# RUN_EXPERIMENTS = ["mms_smooth", "mms_localized", "alternating_gaussian"]

EXPERIMENTS = {
    "mms_smooth": {
        "N_values": [8, 16, 32, 64],
        "compute_errors": True,
        "compute_energy": False,
        "save_snapshots": False,
        "save_velocity_frames": False,
    },
    "mms_localized": {
        "N_values": [8, 16, 32, 64],
        "compute_errors": True,
        "compute_energy": False,
        "save_snapshots": False,
        "save_velocity_frames": False,
    },
    "alternating_gaussian": {
        "N_values": [64],
        "compute_errors": False,
        "compute_energy": True,
        "save_snapshots": True,
        "save_velocity_frames": True,
    },
    "constant_gaussian": {
        "N_values": [128],
        "compute_errors": False,
        "compute_energy": True,
        "save_snapshots": False,
        "save_velocity_frames": False,
    },
    "zero_forcing": {
        "N_values": [64],
        "compute_errors": False,
        "compute_energy": True,
        "save_snapshots": True,
        "save_velocity_frames": True,
    },

} 



# Time discretization
T_final = 1.0
dt = 0.005#0.025 / 4
T_switch = 0.2  # Duration for which each Gaussian remains active
mu = 1.0 #Viscosity

# Save a Gaussian velocity/forcing snapshot every this many time steps.
SNAPSHOT_EVERY_N_STEPS = 4

# Finite element degrees: omega / pressure / velocity
DEGREE_OMEGA = 1
DEGREE_P = 1
DEGREE_U = 2

# Gaussian parameters used to reconstruct the forcing for snapshot plots.
# These must match the forcing definition used by the PDE assembled in solver.py
# / problem_settings.py. The arrays computed here are for postprocessing only.

#Gaussian parameters for constant forcing

GAUSSIAN_CENTERS = [(0.5, 0.5), (0.25,0.25), (0.75,0.75)]

GAUSSIAN_CENTER = GAUSSIAN_CENTERS[0]

GAUSSIAN_AMPLITUDE = 1.0

FORCING_MULTIPLIERS = [1.0, 100.0]
FORCING_MULTIPLIER = FORCING_MULTIPLIERS[0]

#Centers used for the alternating Gaussian experiment.
GAUSSIAN_CENTER_1 = (0.25, 0.25)
GAUSSIAN_CENTER_2 = (0.75, 0.75)
GAUSSIAN_SIGMA = 0.08


# Steady LSFEM kinetic energies for unit-amplitude forcing
STEADY_REFERENCE_ENERGIES = {
    (0.5, 0.5): 3.671000295441e-7,
    (0.25, 0.25): 2.576777605882e-7,
    (0.75, 0.75): 2.576777605880e-7,
}

OUTPUT_ROOT = Path("results")

# from error_analysis import compute_errors


# Replace None with the compute_errors function already defined in your project.
# For example, if it lives in error_calculations.py, add:
# from error_calculations import compute_errors
# and set COMPUTE_ERRORS = compute_errors.


# -----------------------------------------------------------------------------
# 2. Small reusable helper functions
# -----------------------------------------------------------------------------

def create_mixed_function_space(domain):
    """Create the mixed (vorticity, pressure, velocity) finite element space."""
    cell = domain.basix_cell()

    element_omega = basix.ufl.element("Lagrange", cell, DEGREE_OMEGA)
    element_p = basix.ufl.element("Lagrange", cell, DEGREE_P)
    element_u = basix.ufl.element(
        "Lagrange", cell, DEGREE_U, shape=(domain.geometry.dim,)
    )
    mixed_element = basix.ufl.mixed_element(
        [element_omega, element_p, element_u]
    )
    return fem.functionspace(domain, mixed_element)


def initialize_previous_velocity(W, domain, case):
    """Initialize u_prev from rest or from the MMS exact solution at t=0."""
    V_u, _ = W.sub(2).collapse()
    u_prev = fem.Function(V_u)

    if case in ("mms_smooth", "mms_localized"):
        if not hasattr(Stokes_Problem, "u_ex"):
            raise AttributeError(
                "The MMS problem must provide Stokes_Problem.u_ex(x, t=...)."
            )
        x = ufl.SpatialCoordinate(domain)
        u_initial_expression = fem.Expression(
            Stokes_Problem.u_ex(x, t=0.0),
            V_u.element.interpolation_points,
        )
        u_prev.interpolate(u_initial_expression)
        u_prev.x.scatter_forward()

    elif case == "zero_forcing":
        x = ufl.SpatialCoordinate(domain)

        psi = (
            ufl.sin(np.pi*x[0])**2
            * ufl.sin(np.pi*x[1])**2
        )

        grad_psi = ufl.grad(psi)

        u_initial_expression = ufl.as_vector((
            grad_psi[1],
            -grad_psi[0]
        ))

        # Compile the UFL expression for interpolation
        V, _ = W.sub(2).collapse()
        interpolation_points = V.element.interpolation_points

        u_initial_compiled = fem.Expression(
            u_initial_expression,
            interpolation_points
        )

        u_prev.interpolate(u_initial_compiled)
        u_prev.x.scatter_forward()
    else:
        # The alternating Gaussian experiment starts from a fluid at rest.
        u_prev.x.array[:] = 0.0
        u_prev.x.scatter_forward()

    return u_prev


def create_velocity_visualization_function(domain):
    """Create a first-order vector function for output and postprocessing."""
    V_vis = fem.functionspace(
        domain, ("Lagrange", 1, (domain.geometry.dim,))
    )
    u_vis = fem.Function(V_vis)
    u_vis.name = "Velocity"
    return u_vis


def compute_velocity_energy(u_vis):
    """Return component-wise and total kinetic energy (with MPI reduction)."""
    dx = ufl.dx(domain=u_vis.function_space.mesh)
    u1 = u_vis.sub(0)
    u2 = u_vis.sub(1)

    E1_local = fem.assemble_scalar(fem.form(u1**2 * dx))
    E2_local = fem.assemble_scalar(fem.form(u2**2 * dx))

    comm = u_vis.function_space.mesh.comm
    E1 = comm.allreduce(E1_local, op=MPI.SUM)
    E2 = comm.allreduce(E2_local, op=MPI.SUM)

    return E1, E2, 0.5 * (E1 + E2)


def evaluate_gaussian_forcing(coordinates, t, T_switch):
    """Evaluate the active scalar Gaussian forcing at visualization dofs.

    This is used to store/plot the forcing alongside velocity snapshots. It
    does not alter the PDE right-hand side assembled by setup_and_solve_stokes.
    Keep its parameters and switching convention synchronized with the source
    term in problem_settings.py / solver.py.
    """
    x = coordinates[:, 0]
    y = coordinates[:, 1]

    x1, y1 = GAUSSIAN_CENTER_1
    x2, y2 = GAUSSIAN_CENTER_2
    sigma2_factor = 2.0 * GAUSSIAN_SIGMA**2

    G1 = 20*np.exp(-((x - x1)**2 + (y - y1)**2) / sigma2_factor)
    G2 = 20*np.exp(-((x - x2)**2 + (y - y2)**2) / sigma2_factor)

    # G1 is active on [0,T_switch), G2 on [T_switch,2*T_switch), then repeat.
    switch_index = int(np.floor(t / T_switch + 1.0e-12))
    active_force = G1 if switch_index % 2 == 0 else G2
    zero_force = np.zeros_like(active_force)
    return active_force, zero_force


def save_gaussian_snapshot(snapshot_data, u_vis, t, T_switch):
    """Append one velocity/forcing snapshot to the in-memory snapshot data."""
    coordinates = u_vis.function_space.tabulate_dof_coordinates()
    velocity_values = u_vis.x.array.reshape((-1, 2))
    f1_values, f2_values = evaluate_gaussian_forcing(
        coordinates, t, T_switch
    )

    snapshot_data[float(t)] = {
        "coordinates": coordinates[:, :2].copy(),
        "u1": velocity_values[:, 0].copy(),
        "u2": velocity_values[:, 1].copy(),
        "f1": f1_values.copy(),
        "f2": f2_values.copy(),
    }


def save_velocity_frame(u_vis, case, t, frame_dir, step):
    """Save a contour plot of velocity magnitude for an individual time step."""
    coordinates = u_vis.function_space.tabulate_dof_coordinates()
    velocity_values = u_vis.x.array.reshape((-1, 2))
    velocity_magnitude = np.linalg.norm(velocity_values, axis=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    contour = ax.tricontourf(
        coordinates[:, 0],
        coordinates[:, 1],
        velocity_magnitude,
        levels=100,
        cmap="viridis",
    )
    fig.colorbar(contour, ax=ax, label="Velocity magnitude")
    ax.set_title(f"{case_titles[case]}: Velocity magnitude, t={t:.3f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    fig.savefig(frame_dir / f"frame_{step:05d}.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

def experiment_suffix(case):
    if case == "constant_gaussian":
        xc, yc = GAUSSIAN_CENTER
        return (
            f"_xc_{xc}_yc_{yc}"
            f"_sigma_{GAUSSIAN_SIGMA}"
            f"_fs_{FORCING_MULTIPLIER}"
        )
    return ""


def save_error_history(case, N, histories, time_history):
    """Save all MMS error histories for one mesh resolution."""
    output_dir = OUTPUT_ROOT / case / "errors"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{case}_error_history_N{N}.npz"

    np.savez(
        output_file,
        time_history=np.asarray(time_history),
        **{name: np.asarray(values) for name, values in histories.items()},
    )
    print(f"Saved error histories: {output_file.resolve()}")


def save_energy_history(case, N, time_history, E1_history, E2_history,
                        kinetic_energy_history, T_switch, dt):
    """Save component and total energy histories for one mesh resolution."""
    output_dir = OUTPUT_ROOT / case / "energy"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / (
    f"{case}_energy_N{N}_Ts{T_switch}_dt{dt}_mu_{mu}"
    f"{experiment_suffix(case)}.npz")

    np.savez(
        output_file,
        time_history=np.asarray(time_history),
        u1_energy=np.asarray(E1_history),
        u2_energy=np.asarray(E2_history),
        kinetic_energy=np.asarray(kinetic_energy_history),
        T_switch=T_switch,
        dt=dt,
    )
    print(f"Saved energy histories: {output_file.resolve()}")


def plot_energy_history(case, N, time_history, E1_history, E2_history,
                        kinetic_energy_history, T_final, T_switch, dt):
    """Plot the velocity-component energies and total kinetic energy."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time_history, E1_history, label=r"$\int_\Omega u_1^2\,dx$")
    ax.plot(time_history, E2_history, label=r"$\int_\Omega u_2^2\,dx$")
    ax.plot(time_history, kinetic_energy_history,
            label="Kinetic energy", linestyle="--")

    switching_times = np.arange(T_switch, T_final, T_switch)
    # for index, switch_time in enumerate(switching_times):
    #     ax.axvline(
    #         x=switch_time,
    #         color="red",
    #         linestyle=":",
    #         linewidth=1.2,
    #         label="Forcing switch" if index == 0 else None,
    #     )

    ax.set_xlabel("Time")
    ax.set_ylabel("Energy")
    if case == "constant_gaussian":
        ax.set_title(
            f"LSFEM: Constant Gaussian Forcing\n"
            f"Center = {GAUSSIAN_CENTER}, "
            rf"$c={FORCING_MULTIPLIER:g}$, "
            rf"$\sigma={GAUSSIAN_SIGMA}$" "\n"
            rf"$N={N}$, $\Delta t={dt}$, $\mu={mu}$"
        )
    else:
        ax.set_title(
            f"LSFEM: {case_titles[case]}: Velocity Energy\n"
            rf"$N={N}$, $\Delta t={dt}$, $\mu={mu}$"
        )
    ax.grid(True)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
    )
    fig.tight_layout()

    output_dir = OUTPUT_ROOT / case / "energy"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / (
    f"{case}_energy_N{N}_Ts{T_switch}_dt{dt}_mu_{mu}"
    f"{experiment_suffix(case)}.png")
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved energy plot: {output_file.resolve()}")

def plot_steady_state_convergence(
    energy_file,
    steady_energy,
    early_time=0.12,
    lambda_1=52.3,
):
    """
    Plot transient kinetic energy and its approach to steady state.

    energy_file: path to saved .npz energy history
    steady_energy: independently computed steady-state KE
    early_time: upper time limit for the early-time plot
    lambda_1: smallest Stokes eigenvalue (reference timescale)
    """

    data = np.load(energy_file)

    times = data["time_history"]
    energies = data["kinetic_energy"]

    output_dir = Path(energy_file).parent
    tau = 1.0 / (mu * lambda_1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Full-time convergence
    ax = axes[0]

    ax.plot(times, energies, linewidth=2, label=r"$E(t)$")
    ax.axhline(
        steady_energy,
        linestyle="--",
        color="black",
        label=r"Steady-state $E_s$",
    )

    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Kinetic energy $E(t)$")
    ax.set_title("Full-time energy evolution")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Early-time convergence
    ax = axes[1]

    mask = times <= early_time + 1e-12

    ax.plot(
        times[mask],
        energies[mask],
        "o-",
        markersize=3,
        linewidth=1.5,
        label=r"$E(t)$",
    )

    ax.axhline(
        steady_energy,
        linestyle="--",
        color="black",
        label=r"Steady-state $E_s$",
    )

    ax.axvline(
        tau,
        linestyle=":",
        color="red",
        label=rf"$1/(\mu\lambda_1)={tau:.4f}$",
    )

    ax.set_xlim(0, early_time)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Kinetic energy $E(t)$")
    ax.set_title("Early-time relaxation")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    output_file = output_dir / "steady_state_convergence.png"

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_file}")


def save_snapshot_history(case, N, snapshot_data, T_switch):
    """Save all stored Gaussian velocity and forcing snapshots."""
    if not snapshot_data:
        return

    output_dir = OUTPUT_ROOT / case / "snapshots"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{case}_snapshots_N{N}_Ts{T_switch}.npz"

    times = np.array(sorted(snapshot_data))
    first = snapshot_data[float(times[0])]

    np.savez_compressed(
        output_file,
        times=times,
        coordinates=first["coordinates"],
        u1=np.stack([snapshot_data[float(t)]["u1"] for t in times]),
        u2=np.stack([snapshot_data[float(t)]["u2"] for t in times]),
        f1=np.stack([snapshot_data[float(t)]["f1"] for t in times]),
        f2=np.stack([snapshot_data[float(t)]["f2"] for t in times]),
    )
    print(f"Saved snapshots: {output_file.resolve()}")


# -----------------------------------------------------------------------------
# 3. Run one experiment on one mesh
# -----------------------------------------------------------------------------

# def run_one_mesh(case, N, settings):

#     problem_dir = OUTPUT_ROOT / case
#     problem_dir.mkdir(parents=True, exist_ok=True)

#     print(f"\n===== {case}: N={N} =====")

#     # Initialize error tracking only for MMS experiments
#     if settings["compute_errors"]:

#         h_values = []
#         final_u_L2 = []
#         final_u_H1_semi = []
#         final_u_H1 = []

#         error_dir = OUTPUT_ROOT / case / "errors"
#         error_dir.mkdir(parents=True, exist_ok=True)

#         error_file = error_dir / f"{case}_error_history_N{N}.npz"

#         error_metrics = {
#             "u_L2": {
#                 "history": "u_L2_history",
#                 "ylabel": r"$\|u-u_h\|_{L^2(\Omega)}$",
#                 "title": "Velocity L2 error over time",
#             },
#             "u_H1_semi": {
#                 "history": "u_H1_semi_history",
#                 "ylabel": r"$|u-u_h|_{H^1(\Omega)}$",
#                 "title": "Velocity H1 seminorm error over time",
#             },
#             "u_H1": {
#                 "history": "u_H1_history",
#                 "ylabel": r"$\|u-u_h\|_{H^1(\Omega)}$",
#                 "title": "Velocity H1 error over time",
#             },
#             "p_L2": {
#                 "history": "p_L2_history",
#                 "ylabel": r"$\|p-p_h\|_{L^2(\Omega)}$",
#                 "title": "Pressure L2 error over time",
#             },
#             "p_grad_L2": {
#                 "history": "p_grad_L2_history",
#                 "ylabel": r"$\|\nabla(p-p_h)\|_{L^2(\Omega)}$",
#                 "title": "Pressure gradient error over time",
#             },
#             "omega_L2": {
#                 "history": "omega_L2_history",
#                 "ylabel": r"$\|\omega-\omega_h\|_{L^2(\Omega)}$",
#                 "title": "Vorticity L2 error over time",
#             },
#         }



#     domain = mesh.create_unit_square(
#         MPI.COMM_WORLD,
#         N,
#         N,
#         cell_type=mesh.CellType.triangle,
#     )
#     W = create_mixed_function_space(domain)
#     u_prev = initialize_previous_velocity(W, domain, case)
#     u_vis = create_velocity_visualization_function(domain)

#     # Histories are initialized once per mesh, not once per time step.
#     time_history = []

#     if settings["compute_errors"]:
#         error_histories = {
#             "u_L2_history": [],
#             "u_H1_semi_history": [],
#             "u_H1_history": [],
#             "p_L2_history": [],
#             "p_grad_L2_history": [],
#             "omega_L2_history": [],
#             "pressure_error_mean_history": [],
#             "p_gauge_L2_history": [],
#         }
#     E1_history = []
#     E2_history = []
#     kinetic_energy_history = []
#     snapshot_data = {}

#     # if settings["compute_errors"] and COMPUTE_ERRORS is None:
#     #     raise RuntimeError(
#     #         "This experiment requests MMS errors, but COMPUTE_ERRORS is None. "
#     #         "Import your existing compute_errors function near the top of this file "
#     #         "and assign it to COMPUTE_ERRORS."
#     #     )

#     frame_dir = OUTPUT_ROOT / "frames" / f"{case}_N{N}"
#     if settings["save_velocity_frames"] and domain.comm.rank == 0:
#         frame_dir.mkdir(parents=True, exist_ok=True)

#     xdmf_dir = OUTPUT_ROOT / "xdmf"
#     if domain.comm.rank == 0:
#         xdmf_dir.mkdir(parents=True, exist_ok=True)
#     domain.comm.barrier()
#     xdmf_filename = xdmf_dir / f"{case}_N{N}.xdmf"

#     num_steps_float = T_final / dt
#     num_steps = int(round(num_steps_float))
#     if not np.isclose(num_steps_float, num_steps):
#         raise ValueError("T_final must be an integer multiple of dt.")
    
#     # ----------------------------------------------------
#     # 1. PRE-COMPILE ERROR FORMS ONCE (Place this here, right before the loop)
#     # ----------------------------------------------------
#     if settings["compute_errors"]:
        
#         dx = ufl.dx(domain=domain)
#         comm = domain.comm

#         # Create Functions to hold exact solutions at the current time t
#         if step == 1:
#         x_coord = ufl.SpatialCoordinate(domain)
#         omega_ex_func = fem.Function(w_solution.sub(0).ufl_function_space())
#         p_ex_func = fem.Function(w_solution.sub(1).ufl_function_space())
#         u_ex_func = fem.Function(w_solution.sub(2).ufl_function_space())

#         omega_h = w_solution.sub(0)
#         p_h = w_solution.sub(1)
#         u_h = w_solution.sub(2)

#         u_error = u_h - u_ex_func
#         p_error = p_h - p_ex_func
#         omega_error = omega_h - omega_ex_func

#         # Pre-compile the forms ONCE
#         form_u_L2 = fem.form(ufl.inner(u_error, u_error) * dx)
#         form_u_H1_semi = fem.form(ufl.inner(ufl.grad(u_error), ufl.grad(u_error)) * dx)
#         form_p_L2 = fem.form(p_error**2 * dx)
#         form_p_grad_L2 = fem.form(ufl.inner(ufl.grad(p_error), ufl.grad(p_error)) * dx)
#         form_omega_L2 = fem.form(omega_error**2 * dx)
#         form_p_mean = fem.form(p_error * dx)
        
#         domain_area_local = fem.assemble_scalar(fem.form(1.0 * dx))
#         domain_area = comm.allreduce(domain_area_local, op=MPI.SUM)

#     with dolfinx.io.XDMFFile(domain.comm, str(xdmf_filename), "w") as xdmf:
#         xdmf.write_mesh(domain)

#         # Declare variables outside the loop so they persist across steps
#         omega_ex_func = None
#         p_ex_func = None
#         u_ex_func = None
#         form_u_L2 = None
#         form_u_H1_semi = None
#         form_p_L2 = None
#         form_p_grad_L2 = None
#         form_omega_L2 = None
#         form_p_mean = None
#         domain_area = None
#         x_coord = None

#         for step in range(1, num_steps + 1):
#             t = step * dt
#             print(f"N={N}, step {step}/{num_steps}, t={t:.6f}")

#             w_solution, W = setup_and_solve_stokes(
#                 problem=case,
#                 W=W,
#                 N=N,
#                 degree_omega=DEGREE_OMEGA,
#                 degree_p=DEGREE_P,
#                 degree_u=DEGREE_U,
#                 dt=dt,
#                 u_prev=u_prev,
#                 t=t,
#             )

#             u_sol = w_solution.sub(2)
#             u_vis.interpolate(u_sol)
#             u_vis.x.scatter_forward()
#             xdmf.write_function(u_vis, t)
#             time_history.append(t)

#             # MMS-only analysis: exact-solution errors at the current time.
#             if settings["compute_errors"]:
#                 x = ufl.SpatialCoordinate(domain)
#                 dx = ufl.dx(domain=domain)

#                 # Numerical solutions from the mixed solution
#                 omega_h = w_solution.sub(0)
#                 p_h = w_solution.sub(1)
#                 u_h = w_solution.sub(2)

#                 # Exact manufactured solutions
#                 x = ufl.SpatialCoordinate(domain)
#                 u_ex = Stokes_Problem.u_ex(x, t)
#                 p_ex = Stokes_Problem.p_ex(x, t)
#                 omega_ex = ufl.curl(u_ex)

#                 # Differences
#                 u_error = u_h - u_ex
#                 p_error = p_h - p_ex
#                 omega_error = omega_h - omega_ex

#                 dx = ufl.dx(domain=domain)
#                 comm = domain.comm

#                 # Velocity L2 error
#                 u_L2_local = fem.assemble_scalar(
#                     fem.form(ufl.inner(u_error, u_error) * dx)
#                 )
#                 u_L2_squared = comm.allreduce(u_L2_local, op=MPI.SUM)
#                 u_L2 = np.sqrt(u_L2_squared)

#                 # Velocity H1 seminorm error
#                 u_H1_semi_local = fem.assemble_scalar(
#                     fem.form(ufl.inner(ufl.grad(u_error), ufl.grad(u_error)) * dx)
#                 )
#                 u_H1_semi_squared = comm.allreduce(u_H1_semi_local, op=MPI.SUM)
#                 u_H1_semi = np.sqrt(u_H1_semi_squared)

#                 # Velocity H1 error
#                 u_H1 = np.sqrt(u_L2_squared + u_H1_semi_squared)

#                 # Pressure L2 error (before gauge correction)
#                 p_L2_local = fem.assemble_scalar(
#                     fem.form(p_error**2 * dx)
#                 )
#                 p_L2_squared = comm.allreduce(p_L2_local, op=MPI.SUM)
#                 p_L2 = np.sqrt(p_L2_squared)

#                 # Pressure gradient error
#                 p_grad_L2_local = fem.assemble_scalar(
#                     fem.form(ufl.inner(ufl.grad(p_error), ufl.grad(p_error)) * dx)
#                 )
#                 p_grad_L2_squared = comm.allreduce(p_grad_L2_local, op=MPI.SUM)
#                 p_grad_L2 = np.sqrt(p_grad_L2_squared)

#                 # Vorticity L2 error
#                 omega_L2_local = fem.assemble_scalar(
#                     fem.form(omega_error**2 * dx)
#                 )
#                 omega_L2_squared = comm.allreduce(omega_L2_local, op=MPI.SUM)
#                 omega_L2 = np.sqrt(omega_L2_squared)

#                 # Pressure mean discrepancy
#                 pressure_error_mean_local = fem.assemble_scalar(
#                     fem.form(p_error * dx)
#                 )
#                 pressure_error_mean_integral = comm.allreduce(
#                     pressure_error_mean_local, op=MPI.SUM
#                 )

#                 domain_area_local = fem.assemble_scalar(fem.form(1.0 * dx))
#                 domain_area = comm.allreduce(domain_area_local, op=MPI.SUM)

#                 pressure_error_mean = pressure_error_mean_integral / domain_area

#                 # Pressure L2 error after correcting for the mean discrepancy
#                 p_error_gauge = p_error - pressure_error_mean

#                 p_gauge_L2_local = fem.assemble_scalar(
#                     fem.form(p_error_gauge**2 * dx)
#                 )
#                 p_gauge_L2_squared = comm.allreduce(
#                     p_gauge_L2_local, op=MPI.SUM
#                 )
#                 p_gauge_L2 = np.sqrt(p_gauge_L2_squared)

#                 # Append all errors to their histories
#                 error_histories["u_L2_history"].append(u_L2)
#                 error_histories["u_H1_semi_history"].append(u_H1_semi)
#                 error_histories["u_H1_history"].append(u_H1)
#                 error_histories["p_L2_history"].append(p_L2)
#                 error_histories["p_grad_L2_history"].append(p_grad_L2)
#                 error_histories["omega_L2_history"].append(omega_L2)
#                 error_histories["pressure_error_mean_history"].append(pressure_error_mean)
#                 error_histories["p_gauge_L2_history"].append(p_gauge_L2)
                

#             # Energy analysis is independent of whether an exact solution exists.
#             if settings["compute_energy"]:
#                 E1, E2, kinetic_energy = compute_velocity_energy(u_vis)
#                 E1_history.append(E1)
#                 E2_history.append(E2)
#                 kinetic_energy_history.append(kinetic_energy)

#             # Save Gaussian forcing/velocity snapshots at a regular step interval.
#             if (settings["save_snapshots"]
#                     and step % SNAPSHOT_EVERY_N_STEPS == 0):
#                 if domain.comm.size == 1:
#                     save_gaussian_snapshot(snapshot_data, u_vis, t, T_switch)
#                 elif domain.comm.rank == 0:
#                     print(
#                         "Skipping NumPy snapshots for MPI size > 1: the current "
#                         "snapshot writer expects a serial, globally available mesh."
#                     )

#             # Optional per-step velocity-magnitude frames.
#             if settings["save_velocity_frames"] and domain.comm.rank == 0:
#                 if domain.comm.size == 1:
#                     save_velocity_frame(u_vis, case, t, frame_dir, step)

#             # The computed velocity at this step becomes the previous-time value.
#             u_prev = u_sol.collapse()
#             u_prev.x.scatter_forward()

#     # Save/plot after the time loop. Only rank zero writes shared files.
#     if domain.comm.rank == 0:
#         if settings["compute_errors"]:
#             save_error_history(case, N, error_histories, time_history)

#         if settings["compute_energy"]:
#             save_energy_history(
#                 case, N, time_history, E1_history, E2_history,
#                 kinetic_energy_history, T_switch, dt,
#             )
#             plot_energy_history(
#                 case, N, time_history, E1_history, E2_history,
#                 kinetic_energy_history, T_final, T_switch, dt,
#             )

#         if settings["save_snapshots"]:
#             save_snapshot_history(case, N, snapshot_data, T_switch)

#     # Return final-time errors for the mesh-refinement summary.
#     final_errors = None
#     if settings["compute_errors"]:
#         final_errors = {
#             name: values[-1] for name, values in error_histories.items()
#         }
#         print(
#             f"Final MMS errors for N={N} at t={time_history[-1]:.6f}: "
#             f"L2(u)={final_errors['u_L2_history']:.6e}, "
#             f"H1(u)={final_errors['u_H1_history']:.6e}, "
#             f"L2(p)={final_errors['p_L2_history']:.6e}, "
#             f"L2(omega)={final_errors['omega_L2_history']:.6e}"
#         )

#     return final_errors

case_titles = {
    "mms_smooth": "Smooth Solution",
    "mms_localized": "Localized Solution",
    "alternating_gaussian": "Alternating Gaussian Forcing",
    "constant_gaussian": "Constant Gaussian Forcing",
    "zero_forcing": "Zero Forcing",}

def plot_mesh_refinement(case, h_values, final_error_data):
    
    
    """Generate and save mesh-refinement plots for final-time errors."""

    output_dir = OUTPUT_ROOT / case / "errors"
    output_dir.mkdir(parents=True, exist_ok=True)

    error_metrics = {
        "u_L2_history": {
            "ylabel": r"$\|u-u_h\|_{L^2(\Omega)}$",
            "title": rf"Final-Time Velocity $L^2$ error",
        },
        "u_H1_semi_history": {
            "ylabel": r"$|u-u_h|_{H^1(\Omega)}$",
            "title": rf"Final-Time Velocity $H^1$ seminorm error",
        },
        "u_H1_history": {
            "ylabel": r"$\|u-u_h\|_{H^1(\Omega)}$",
            "title": rf"Final-Time Velocity $H^1$ error",
        },
        "p_L2_history": {
            "ylabel": r"$\|p-p_h\|_{L^2(\Omega)}$",
            "title": rf"Final-Time Pressure $L^2$ error",
        },
        "p_grad_L2_history": {
            "ylabel": r"$\|\nabla(p-p_h)\|_{L^2(\Omega)}$",
            "title": rf"Final-Time Pressure Gradient $L^2$ error",
        },
        "omega_L2_history": {
            "ylabel": r"$\|\omega-\omega_h\|_{L^2(\Omega)}$",
            "title": rf"Final-Time Vorticity $L^2$ error",
        },
    }

    h_values = np.asarray(h_values)

    for name, settings in error_metrics.items():

        errors = np.asarray(final_error_data[name])

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.loglog(
            h_values,
            errors,
            "o-",
            linewidth=2,
            markersize=7,
        )

        ax.set_xlabel(r"Mesh size $h$")
        ax.set_ylabel(settings["ylabel"])
        ax.set_title(f"{case_titles[case]}: {settings['title']}")
        ax.grid(True, which="both", linestyle="--", alpha=0.5)

        # Estimate convergence order from the error data.
        if len(h_values) > 1 and np.all(errors > 0):
            slope = np.polyfit(
                np.log(h_values),
                np.log(errors),
                1,
            )[0]

            # ax.text(
            #     0.05,
            #     0.95,
            #     f"Convergence order: {slope:.3f}",
            #     transform=ax.transAxes,
            #     verticalalignment="top",
            # )

        fig.tight_layout()

        output_file = output_dir / f"{case}_{name}_mesh_refinement.png"

        fig.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"Saved mesh-refinement plot: {output_file.resolve()}")

def run_one_mesh(case, N, settings, mu):
    stokes_problem = LSFEMStokesVorticityPressureClass(
    mu=mu,
    weighted=weighted,
    problem=case,
    T_switch=T_switch,
    gaussian_center=GAUSSIAN_CENTER,
    gaussian_sigma=GAUSSIAN_SIGMA,
    gaussian_amplitude=GAUSSIAN_AMPLITUDE,)

    problem_dir = OUTPUT_ROOT / case
    problem_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n===== {case}: N={N} =====")

    # Initialize error tracking only for MMS experiments
    if settings["compute_errors"]:

        h_values = []
        final_u_L2 = []
        final_u_H1_semi = []
        final_u_H1 = []

        error_dir = OUTPUT_ROOT / case / "errors"
        error_dir.mkdir(parents=True, exist_ok=True)

        error_file = error_dir / f"{case}_error_history_N{N}.npz"

        error_metrics = {
            "u_L2": {
                "history": "u_L2_history",
                "ylabel": r"$\|u-u_h\|_{L^2(\Omega)}$",
                "title": "Velocity L2 error over time",
            },
            "u_H1_semi": {
                "history": "u_H1_semi_history",
                "ylabel": r"$|u-u_h|_{H^1(\Omega)}$",
                "title": "Velocity H1 seminorm error over time",
            },
            "u_H1": {
                "history": "u_H1_history",
                "ylabel": r"$\|u-u_h\|_{H^1(\Omega)}$",
                "title": "Velocity H1 error over time",
            },
            "p_L2": {
                "history": "p_L2_history",
                "ylabel": r"$\|p-p_h\|_{L^2(\Omega)}$",
                "title": "Pressure L2 error over time",
            },
            "p_grad_L2": {
                "history": "p_grad_L2_history",
                "ylabel": r"$\|\nabla(p-p_h)\|_{L^2(\Omega)}$",
                "title": "Pressure gradient error over time",
            },
            "omega_L2": {
                "history": "omega_L2_history",
                "ylabel": r"$\|\omega-\omega_h\|_{L^2(\Omega)}$",
                "title": "Vorticity L2 error over time",
            },
        }

    domain = mesh.create_unit_square(
        MPI.COMM_WORLD,
        N,
        N,
        cell_type=mesh.CellType.triangle,
    )
    W = create_mixed_function_space(domain)

    

    u_prev = initialize_previous_velocity(W, domain, case)
    u_vis = create_velocity_visualization_function(domain)

    E1_history = []
    E2_history = []
    kinetic_energy_history = []

    # Record initial energy at t = 0
    u_vis.interpolate(u_prev)
    u_vis.x.scatter_forward()
    E1, E2, kinetic_energy = compute_velocity_energy(u_prev)

    E1_history.append(E1)
    E2_history.append(E2)
    kinetic_energy_history.append(kinetic_energy)

    # Histories are initialized once per mesh, not once per time step.
    time_history = []

    if settings["compute_errors"]:
        error_histories = {
            "u_L2_history": [],
            "u_H1_semi_history": [],
            "u_H1_history": [],
            "p_L2_history": [],
            "p_grad_L2_history": [],
            "omega_L2_history": [],
            "pressure_error_mean_history": [],
            "p_gauge_L2_history": [],
        }
    
    snapshot_data = {}

    frame_dir = OUTPUT_ROOT / "frames" / f"{case}_N{N}"
    if settings["save_velocity_frames"] and domain.comm.rank == 0:
        frame_dir.mkdir(parents=True, exist_ok=True)

    xdmf_dir = OUTPUT_ROOT / "xdmf"
    if domain.comm.rank == 0:
        xdmf_dir.mkdir(parents=True, exist_ok=True)
    domain.comm.barrier()
    xdmf_filename = xdmf_dir / f"{case}_N{N}{experiment_suffix(case)}.xdmf"

    num_steps_float = T_final / dt
    num_steps = int(round(num_steps_float))
    if not np.isclose(num_steps_float, num_steps):
        raise ValueError("T_final must be an integer multiple of dt.")

    with dolfinx.io.XDMFFile(domain.comm, str(xdmf_filename), "w") as xdmf:
        xdmf.write_mesh(domain)

        # Declare error and coordinate tracking variables outside the loop so they persist across steps
        x_coord = None
        omega_ex_func = None
        p_ex_func = None
        u_ex_func = None
        form_u_L2 = None
        form_u_H1_semi = None
        form_p_L2 = None
        form_p_grad_L2 = None
        form_omega_L2 = None
        form_p_mean = None
        domain_area = None

        w_solution = fem.Function(W)
        time_history.append(0.0)  # Record initial time
        for step in range(1, num_steps + 1):
            t = step * dt
            print(f"N={N}, step {step}/{num_steps}, t={t:.6f}")

            w_solution, W = setup_and_solve_stokes(
                problem=stokes_problem,
                W=W,
                N=N,
                degree_omega=DEGREE_OMEGA,
                degree_p=DEGREE_P,
                degree_u=DEGREE_U,
                dt=dt,
                u_prev=u_prev,
                t=t,
                mu=mu,
                solution_function=w_solution,
                f_multiplier=FORCING_MULTIPLIER
            )

            u_sol = w_solution.sub(2)
            u_vis.interpolate(u_sol)
            u_vis.x.scatter_forward()
            xdmf.write_function(u_vis, t)
            time_history.append(t)

            # MMS-only analysis: exact-solution errors at the current time.
            if settings["compute_errors"]:
                comm = domain.comm
                dx = ufl.dx(domain=domain)

                # ----------------------------------------------------
                # INITIALIZE & PRE-COMPILE FORMS ONCE (Step 1)
                # ----------------------------------------------------
                if step == 1:
                    x_coord = ufl.SpatialCoordinate(domain)
                    
                    # Extract collapsed function spaces directly from the mixed space W
                    V_omega, _ = W.sub(0).collapse()
                    V_p, _ = W.sub(1).collapse()
                    V_u, _ = W.sub(2).collapse()

                    omega_ex_func = fem.Function(V_omega)
                    p_ex_func = fem.Function(V_p)
                    u_ex_func = fem.Function(V_u)

                    omega_h = w_solution.sub(0)
                    p_h = w_solution.sub(1)
                    u_h = w_solution.sub(2)

                    u_error = u_h - u_ex_func
                    p_error = p_h - p_ex_func
                    omega_error = omega_h - omega_ex_func

                    # Pre-compile all static forms ONCE
                    form_u_L2 = fem.form(ufl.inner(u_error, u_error) * dx)
                    form_u_H1_semi = fem.form(ufl.inner(ufl.grad(u_error), ufl.grad(u_error)) * dx)
                    form_p_L2 = fem.form(p_error**2 * dx)
                    form_p_grad_L2 = fem.form(ufl.inner(ufl.grad(p_error), ufl.grad(p_error)) * dx)
                    form_omega_L2 = fem.form(omega_error**2 * dx)
                    form_p_mean = fem.form(p_error * dx)
                    
                    domain_area_local = fem.assemble_scalar(fem.form(1.0 * dx))
                    domain_area = comm.allreduce(domain_area_local, op=MPI.SUM)
                # ----------------------------------------------------
                # EVERY STEP: Update exact solution values via interpolation
                # ----------------------------------------------------
                u_expr = fem.Expression(Stokes_Problem.u_ex(x_coord, t), u_ex_func.function_space.element.interpolation_points)
                u_ex_func.interpolate(u_expr)

                p_expr = fem.Expression(Stokes_Problem.p_ex(x_coord, t), p_ex_func.function_space.element.interpolation_points)
                p_ex_func.interpolate(p_expr)

                omega_expr = fem.Expression(ufl.curl(Stokes_Problem.u_ex(x_coord, t)), omega_ex_func.function_space.element.interpolation_points)
                omega_ex_func.interpolate(omega_expr)

                # Assemble pre-compiled forms (NO fem.form() called inside the loop!)
                u_L2_local = fem.assemble_scalar(form_u_L2)
                u_L2_squared = comm.allreduce(u_L2_local, op=MPI.SUM)
                u_L2 = np.sqrt(u_L2_squared)

                u_H1_semi_local = fem.assemble_scalar(form_u_H1_semi)
                u_H1_semi_squared = comm.allreduce(u_H1_semi_local, op=MPI.SUM)
                u_H1_semi = np.sqrt(u_H1_semi_squared)

                u_H1 = np.sqrt(u_L2_squared + u_H1_semi_squared)

                p_L2_local = fem.assemble_scalar(form_p_L2)
                p_L2_squared = comm.allreduce(p_L2_local, op=MPI.SUM)
                p_L2 = np.sqrt(p_L2_squared)

                p_grad_L2_local = fem.assemble_scalar(form_p_grad_L2)
                p_grad_L2_squared = comm.allreduce(p_grad_L2_local, op=MPI.SUM)
                p_grad_L2 = np.sqrt(p_grad_L2_squared)

                omega_L2_local = fem.assemble_scalar(form_omega_L2)
                omega_L2_squared = comm.allreduce(omega_L2_local, op=MPI.SUM)
                omega_L2 = np.sqrt(omega_L2_squared)

                pressure_error_mean_local = fem.assemble_scalar(form_p_mean)
                pressure_error_mean_integral = comm.allreduce(
                    pressure_error_mean_local, op=MPI.SUM
                )
                pressure_error_mean = pressure_error_mean_integral / domain_area

                # Pressure L2 error after correcting for the mean discrepancy
                p_error_gauge = p_error - pressure_error_mean

                p_gauge_L2_local = fem.assemble_scalar(
                    fem.form(p_error_gauge**2 * dx)
                )
                p_gauge_L2_squared = comm.allreduce(
                    p_gauge_L2_local, op=MPI.SUM
                )
                p_gauge_L2 = np.sqrt(p_gauge_L2_squared)

                # Append all errors to their histories
                error_histories["u_L2_history"].append(u_L2)
                error_histories["u_H1_semi_history"].append(u_H1_semi)
                error_histories["u_H1_history"].append(u_H1)
                error_histories["p_L2_history"].append(p_L2)
                error_histories["p_grad_L2_history"].append(p_grad_L2)
                error_histories["omega_L2_history"].append(omega_L2)
                error_histories["pressure_error_mean_history"].append(pressure_error_mean)
                error_histories["p_gauge_L2_history"].append(p_gauge_L2)

            # Energy analysis is independent of whether an exact solution exists.
            if settings["compute_energy"]:
                E1, E2, kinetic_energy = compute_velocity_energy(u_sol)
                E1_history.append(E1)
                E2_history.append(E2)
                kinetic_energy_history.append(kinetic_energy)

            # Save Gaussian forcing/velocity snapshots at a regular step interval.
            if (settings["save_snapshots"]
                    and step % SNAPSHOT_EVERY_N_STEPS == 0):
                if domain.comm.size == 1:
                    save_gaussian_snapshot(snapshot_data, u_vis, t, T_switch)
                elif domain.comm.rank == 0:
                    print(
                        "Skipping NumPy snapshots for MPI size > 1: the current "
                        "snapshot writer expects a serial, globally available mesh."
                    )

            # Optional per-step velocity-magnitude frames.
            if settings["save_velocity_frames"] and domain.comm.rank == 0:
                if domain.comm.size == 1:
                    save_velocity_frame(u_vis, case, t, frame_dir, step)

            # The computed velocity at this step becomes the previous-time value.
            # u_prev = u_sol.collapse()
            # u_prev.x.scatter_forward()
            u_prev.x.array[:] = u_sol.collapse().x.array
            u_prev.x.scatter_forward()

    
    if settings["compute_energy"] and domain.comm.rank == 0:

        print("\nTRANSIENT KINETIC ENERGY")
        print("=" * 40)
        print(f"{'Time':<12}{'Kinetic Energy':<20}")
        print("-" * 40)

        print("\nFINAL KINETIC ENERGY")
        print("=" * 45)
        print(f"Gaussian center: {GAUSSIAN_CENTER}")
        print(f"Forcing multiplier: {FORCING_MULTIPLIER}")
        print(f"N: {N}")
        print(f"dt: {dt}")
        print(f"mu: {mu}")
        print(f"Final time: {time_history[-1]}")
        print(f"E(T): {kinetic_energy_history[-1]:.12e}")

        if case == "constant_gaussian":

            E_final = kinetic_energy_history[-1]

            E_steady = (
                STEADY_REFERENCE_ENERGIES[GAUSSIAN_CENTER]
                * FORCING_MULTIPLIER**2
            )

            relative_discrepancy = (
                abs(E_final - E_steady) / E_steady
            )

            print("\nSTEADY VS UNSTEADY COMPARISON")
            print(f"Final energy:         {E_final:.12e}")
            print(f"Steady energy:        {E_steady:.12e}")
            print(f"Relative discrepancy: {relative_discrepancy:.12e}")

        target_indices = np.unique(
            np.concatenate([
            np.where(np.array(time_history) <= 0.10 + 1e-12)[0],
            np.linspace(0, len(time_history) - 1, num=10, dtype=int)]))

        for idx in target_indices:
            t = time_history[idx]
            E = kinetic_energy_history[idx]

            print(
                f"{t:<12.3f}"
                f"{E:<20.8e}"
            )

    # Save/plot after the time loop. Only rank zero writes shared files.
    if domain.comm.rank == 0:
        if settings["compute_errors"]:
            save_error_history(case, N, error_histories, time_history)

        if settings["compute_energy"]:
            save_energy_history(
                case, N, time_history, E1_history, E2_history,
                kinetic_energy_history, T_switch, dt,
            )
            print("First recorded time:", time_history[0])
            print("Last recorded time:", time_history[-1])
            print("Number of energy values:", len(E1_history))
            plot_energy_history(
                case, N, time_history, E1_history, E2_history,
                kinetic_energy_history, T_final, T_switch, dt,
            )

        if settings["save_snapshots"]:
            save_snapshot_history(case, N, snapshot_data, T_switch)

        # Extract final-time errors for the mesh-refinement summary.
    final_errors = None

    if settings["compute_errors"]:
        final_errors = {
            name.replace("_history", ""): values[-1]
            for name, values in error_histories.items()
        }

        print(
            f"Final MMS errors for N={N} at t={time_history[-1]:.6f}: "
            f"L2(u)={final_errors['u_L2']:.6e}, "
            f"H1(u)={final_errors['u_H1']:.6e}, "
            f"L2(p)={final_errors['p_L2']:.6e}, "
            f"L2(omega)={final_errors['omega_L2']:.6e}"
        )

    # Return kinetic energy results for the Gaussian experiment.
    if case == "constant_gaussian" and settings["compute_energy"]:

        E_final = kinetic_energy_history[-1]

        E_steady = (
            STEADY_REFERENCE_ENERGIES[GAUSSIAN_CENTER]
            * FORCING_MULTIPLIER**2
        )

        return {
            "center": GAUSSIAN_CENTER,
            "c": FORCING_MULTIPLIER,
            "N": N,
            "E_final": E_final,
            "E_steady": E_steady,
            "relative_discrepancy": (
                abs(E_final - E_steady) / E_steady
            ),
        }

    return final_errors


def plot_error_vs_time(case, N_values):
    """
    Plot the time evolution of each error quantity.
    Each plot contains one curve for each mesh resolution.
    """
    error_dir = OUTPUT_ROOT / case / "errors"
    plot_dir = error_dir / "error_vs_time"
    plot_dir.mkdir(parents=True, exist_ok=True)

    error_metrics = {
        "u_L2_history": (
            r"Velocity $L^2$ Error vs. Time",
            r"$\|u_h(t)-u(t)\|_{L^2(\Omega)}$",
            "velocity_L2_error_vs_time.png",
        ),
        "u_H1_semi_history": (
            r"Velocity $H^1$ Seminorm Error vs. Time",
            r"$|u_h(t)-u(t)|_{H^1(\Omega)}$",
            "velocity_H1_seminorm_error_vs_time.png",
        ),
        "u_H1_history": (
            r"Velocity $H^1$ Error vs. Time",
            r"$\|u_h(t)-u(t)\|_{H^1(\Omega)}$",
            "velocity_H1_error_vs_time.png",
        ),
        "p_L2_history": (
            r"Pressure $L^2$ Error vs. Time",
            r"$\|p_h(t)-p(t)\|_{L^2(\Omega)}$",
            "pressure_L2_error_vs_time.png",
        ),
        "p_grad_L2_history": (
            r"Pressure Gradient $L^2$ Error vs. Time",
            r"$\|\nabla p_h(t)-\nabla p(t)\|_{L^2(\Omega)}$",
            "pressure_gradient_error_vs_time.png",
        ),
        "omega_L2_history": (
            r"Vorticity $L^2$ Error vs. Time",
            r"$\|\omega_h(t)-\omega(t)\|_{L^2(\Omega)}$",
            "vorticity_L2_error_vs_time.png",
        ),
    }

    

    for history_key, (title, ylabel, filename) in error_metrics.items():

        plt.figure(figsize=(8, 5))

        for N in N_values:
            error_file = error_dir / f"{case}_error_history_N{N}.npz"

            if not error_file.exists():
                print(f"Warning: Missing error file {error_file}")
                continue

            data = np.load(error_file)

            time = data["time_history"]
            errors = data[history_key]

            plt.plot(
                time,
                errors,
                label=fr"$N={N}$",
                linewidth=1.8,
            )

        plt.xlabel(r"Time $t$")
        plt.ylabel(ylabel)
        print("case_title[case]", case_titles[case])
        plt.title(f"{case_titles[case]}: {title}")
        plt.yscale("log")
        plt.grid(True, which="both", linestyle="--", alpha=0.5)
        
        plt.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5))
        
        plt.tight_layout()

        save_path = plot_dir / filename
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"Saved: {save_path}")


# -----------------------------------------------------------------------------
# 4. Main experiment driver
# -----------------------------------------------------------------------------

def latex_scientific(value, precision=8):

    if value == 0:
        return "$0$"

    mantissa, exponent = (
        f"{value:.{precision}e}".split("e")
    )

    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"

def save_gaussian_latex_table(results, N):

    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \caption{Comparison of final kinetic energies",
        r"    from the time-dependent LSFEM solver with",
        r"    steady LSFEM reference energies for three",
        r"    Gaussian centers and two forcing magnitudes.",
        rf"    $N={N}$, $\Delta t={dt}$, $T={T_final:g}$,",
        rf"    $\mu={mu:g}$, and $\sigma={GAUSSIAN_SIGMA}$.}}",
        r"    \label{tab:lsfem_steady_unsteady_energy_comparison}",
        r"    \renewcommand{\arraystretch}{1.3}",
        r"    \begin{tabular}{ccccc}",
        r"        \toprule",
        r"        Gaussian & Forcing & Final Kinetic & Steady Kinetic & Relative \\",
        r"        Center & $c$ & Energy $E_c(T)$ & Energy $E_c^{\mathrm{steady}}$ & Discrepancy \\",
        r"        \midrule",
    ]

    for i, center in enumerate(GAUSSIAN_CENTERS):

        center_results = [
            result for result in results
            if result["center"] == center
        ]

        for j, result in enumerate(center_results):

            if j == 0:
                center_text = f"$({center[0]},{center[1]})$"
            else:
                center_text = ""

            c = result["c"]

            E_final = latex_scientific(
                result["E_final"]
            )

            E_steady = latex_scientific(
                result["E_steady"]
            )

            discrepancy = latex_scientific(
                result["relative_discrepancy"],
                precision=4
            )

            lines.append(
                f"        {center_text}"
                f" & ${c:g}$"
                f" & {E_final}"
                f" & {E_steady}"
                f" & {discrepancy}"
                + r" \\"
            )

        if i < len(GAUSSIAN_CENTERS) - 1:
            lines.append(r"        \midrule")

    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ])

    latex_code = "\n".join(lines)

    output_dir = OUTPUT_ROOT / "constant_gaussian" / "energy"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / (
        f"lsfem_gaussian_energy_table_N{N}.tex"
    )

    output_file.write_text(latex_code, encoding="utf-8")

    print("\nCOMPLETED LATEX TABLE")
    print("=" * 60)
    print(latex_code)

    print(f"\nSaved LaTeX table: {output_file.resolve()}")

    # Verify quadratic energy scaling
    print("\nQUADRATIC ENERGY SCALING")
    print("=" * 60)

    for center in GAUSSIAN_CENTERS:

        energies = {
            result["c"]: result["E_final"]
            for result in results
            if result["center"] == center
        }

        ratio = energies[100.0] / energies[1.0]
        scaling_error = abs(ratio / 1e4 - 1.0)

        print(f"\nCenter: {center}")
        print(f"Energy ratio:  {ratio:.12e}")
        print(f"Scaling error: {scaling_error:.12e}")

def main():
    global GAUSSIAN_CENTER, FORCING_MULTIPLIER

    for case in RUN_EXPERIMENTS:
        print("Case:" , case)
        if case not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment '{case}'.")

        # problem_settings.py uses this class-level problem selection.
        Stokes_Problem.problem = case
        settings = EXPERIMENTS[case]

                # Parameter sweep for constant Gaussian forcing
        if case == "constant_gaussian":

            for N in settings["N_values"]:

                gaussian_results = []

                for center in GAUSSIAN_CENTERS:

                    for c in FORCING_MULTIPLIERS:

                        GAUSSIAN_CENTER = center
                        FORCING_MULTIPLIER = c

                        if MPI.COMM_WORLD.rank == 0:
                            print("\n" + "=" * 60)
                            print("CONSTANT GAUSSIAN EXPERIMENT")
                            print(f"Center: {center}")
                            print(f"Forcing multiplier: {c}")
                            print(f"N: {N}")
                            print("=" * 60)

                        result = run_one_mesh(
                            case, N, settings, mu
                        )

                        gaussian_results.append(result)

                if MPI.COMM_WORLD.rank == 0:
                    save_gaussian_latex_table(
                        gaussian_results, N
                    )

            # Restore default parameters
            GAUSSIAN_CENTER = GAUSSIAN_CENTERS[0]
            FORCING_MULTIPLIER = FORCING_MULTIPLIERS[0]

            continue
        
        print(f"\nRunning experiment: {case}")
        mesh_sizes = []
        final_error_data = {name: [] for name in (
            "u_L2_history",
            "u_H1_semi_history",
            "u_H1_history",
            "p_L2_history",
            "p_grad_L2_history",
            "omega_L2_history",
        )}

        for N in settings["N_values"]:
            final_errors = run_one_mesh(case, N, settings, mu)
            if final_errors is not None:
                mesh_sizes.append(1.0 / N) #h value of mesh
                for name in final_error_data:
                    # print("final_error_data keys:", final_error_data.keys())
                    # print("final_errors keys:", final_errors.keys())
                    error_name = name.replace("_history", "")
                    final_error_data[name].append(final_errors[error_name])

        # One compact file containing final-time errors across mesh resolutions.
        if settings["compute_errors"] and MPI.COMM_WORLD.rank == 0:
            output_dir = OUTPUT_ROOT / case / "errors"
            output_dir.mkdir(parents=True, exist_ok=True)
            summary_file = output_dir / f"{case}_mesh_convergence.npz"
            np.savez(
                summary_file,
                h_values=np.asarray(mesh_sizes),
                **{name: np.asarray(values)
                   for name, values in final_error_data.items()},
            )
            print(f"Saved mesh-refinement summary: {summary_file.resolve()}")

            plot_mesh_refinement(
                case,
                mesh_sizes,
                final_error_data,
            )
            # breakpoint()
            plot_error_vs_time(case, settings["N_values"])


if __name__ == "__main__":
    main()
