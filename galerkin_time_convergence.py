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

"""
Unsteady incompressible Stokes solver using Galerkin FEM.

Mathematical problem
--------------------
    du/dt - mu * Laplacian(u) + grad(p) = f
    div(u) = 0

Numerical methods
-----------------
- Taylor-Hood P2-P1 finite elements.
- Backward Euler time discretization.
- Zero-mean pressure constraint.

Supported experiments
---------------------
- Manufactured solution temporal convergence.
- Unforced kinetic energy decay.
- Constant Gaussian forcing.
- Alternating Gaussian forcing.

Outputs
-------
- Velocity snapshots.
- Kinetic energy histories.
- Temporal convergence data.
- Flow visualizations.
"""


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
FORCING_MULTIPLIER = 1.0

FORCING_MODES = [
    "G_0",
    "0_G",
    "G1_G2",
    "alt_G1_G2" 
]

ALTERNATE_PERIOD = 0.25

if EXPERIMENT == "temporal_convergence":
    DT_VALUES = [0.1, 0.05, 0.025, 0.0125, 0.00625]
    OUTPUT_DIR = Path(f"results/galerkin_time_convergence/N_{N}")

elif EXPERIMENT == "zero_forcing":
    DT_VALUES = [0.005]
    OUTPUT_DIR = Path(f"results/galerkin_zero_forcing/N_{N}")

elif EXPERIMENT == "constant_gaussian":
    DT_VALUES = [0.005]
    OUTPUT_DIR = Path(f"results/galerkin_constant_gaussian/N_{N}")
    
    GAUSSIAN_CENTER = (0.25, 0.25)
    GAUSSIAN_SIGMA = 0.08
    GAUSSIAN_AMPLITUDE = 1.0

else:
    raise ValueError(f"Unknown experiment: {EXPERIMENT}")


def solve_for_dt(msh, V, Q, bcs, dt, experiment, forcing_mode=None):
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
        xc, yc = GAUSSIAN_CENTER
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
            forcing = FORCING_MULTIPLIER * 100.0 * ufl.as_vector(
                (w1 * G1, w2 * G1)
            )
        else:
            forcing = FORCING_MULTIPLIER * 100.0 * ufl.as_vector(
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
            N=N,
            dt=dt,
            T_final=T_FINAL,
            mu=MU,
        )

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

def save_constant_gaussian(results, V, mode):

    mode_dir = OUTPUT_DIR / mode
    mode_dir.mkdir(parents=True, exist_ok=True)

    for r in results:
        dt = r["dt"]

        stem = (
            f"constant_gaussian_N_{N}_dt_{dt:g}"
            f"_xc_{GAUSSIAN_CENTER[0]:g}"
            f"_yc_{GAUSSIAN_CENTER[1]:g}"
        )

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
            center=np.asarray(GAUSSIAN_CENTER),
            sigma=GAUSSIAN_SIGMA,
            amplitude=GAUSSIAN_AMPLITUDE,
            forcing_multiplier=FORCING_MULTIPLIER,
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
            results = []
            for dt in DT_VALUES:
                if comm.rank == 0:
                    print(f"Running {EXPERIMENT} [{mode}]: N={N}, dt={dt}")

                results.append(
                    solve_for_dt(msh, V, Q, [bc], dt, EXPERIMENT, forcing_mode=mode)
                )

            if comm.rank == 0:
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                save_constant_gaussian(results, V, mode)
                T_ANIMATION = T_FINAL if mode == "alt_G1_G2" else 0.2
                for r in results:
                    mask = r["times"] <= T_ANIMATION + 1e-12
                    animate_velocity_snapshots(
                        r["velocity_snapshots"][mask],
                        r["times"][mask],
                        V,
                        r["dt"],
                        OUTPUT_DIR,
                        mode,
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
            elif EXPERIMENT == "zero_forcing":
                save_zero_forcing(results)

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
