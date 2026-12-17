import numpy as np
import ufl

from mpi4py import MPI
from petsc4py import PETSc
from basix.ufl import element

from dolfinx import fem, default_real_type
from dolfinx.mesh import (
    CellType,
    create_rectangle,
)
from dolfinx.fem.petsc import LinearProblem

import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

N = 64
DT = 0.005
T_FINAL = 1.0

# The document's initial scalar condition.
# Use T_FINAL=12 and the document's viscosity/forcing settings
# when moving on to the full coupled benchmark.

def advection_solver(N, DT, T_FINAL):

    # ------------------------------------------------------------
    # Mesh and finite-element spaces
    # ------------------------------------------------------------

    comm = MPI.COMM_WORLD

    mesh = create_rectangle(
        comm,
        [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
        [N, N],
        cell_type=CellType.triangle,
    )

    gdim = mesh.geometry.dim

    # Scalar: continuous P1
    P1 = element(
        "Lagrange",
        mesh.basix_cell(),
        degree=1,
        dtype=default_real_type,
    )
    Vtheta = fem.functionspace(mesh, P1)

    # Velocity: continuous vector P2, matching the
    # velocity space in the existing Taylor-Hood solver.
    P2v = element(
        "Lagrange",
        mesh.basix_cell(),
        degree=2,
        shape=(gdim,),
        dtype=default_real_type,
    )
    Vvel = fem.functionspace(mesh, P2v)


    # ------------------------------------------------------------
    # Scalar initial condition
    # ------------------------------------------------------------

    x = ufl.SpatialCoordinate(mesh)

    theta0_expr = (
        ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1]) - 4.0 / ufl.pi**2)

    theta = fem.Function(Vtheta)
    theta.name = "theta"

    theta.interpolate(
        fem.Expression(
            theta0_expr,
            Vtheta.element.interpolation_points,
        )
    )
    theta.x.scatter_forward()

    theta_prev = fem.Function(Vtheta)
    theta_prev.x.array[:] = theta.x.array
    theta_prev.x.scatter_forward()


    # ------------------------------------------------------------
    # Velocity field
    # ------------------------------------------------------------

    def update_velocity(t, velocity):
        """
        Fill velocity with a prescribed divergence-free,
        boundary-tangent velocity field.

        This is a test field, not yet the Stokes solution.

        v = ( sin(pi*x)*cos(pi*y),
            -cos(pi*x)*sin(pi*y) )

        It satisfies div(v)=0 and v.n=0 on the square boundary.
        """
        x = ufl.SpatialCoordinate(mesh)

        u_expr = ufl.as_vector((
        ufl.sin(2 * ufl.pi * x[0]) * ufl.cos(ufl.pi * x[1]),
        -2 * ufl.cos(2 * ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1]),
        ))

        velocity.interpolate(
            fem.Expression(
                u_expr,
                Vvel.element.interpolation_points,
            )
        )
        velocity.x.scatter_forward()


    velocity = fem.Function(Vvel)
    velocity.name = "velocity"
    update_velocity(0.0, velocity)


    # ------------------------------------------------------------
    # SUPG backward-Euler formulation
    # ------------------------------------------------------------

    dt = fem.Constant(mesh, PETSc.ScalarType(DT))

    theta_trial = ufl.TrialFunction(Vtheta)
    z = ufl.TestFunction(Vtheta)

    h = ufl.CellDiameter(mesh)
    speed = ufl.sqrt(ufl.inner(velocity, velocity) + 1.0e-14)

    # Transient-aware SUPG parameter.
    tau = 1.0 / ufl.sqrt(
        (2.0 / dt)**2 + (2.0 * speed / h)**2
    )

    # Strong residual of the backward-Euler transport equation:
    #
    # R = (theta^{n+1} - theta^n)/dt
    #       + velocity . grad(theta^{n+1})

    residual_trial = (
        theta_trial / dt
        + ufl.dot(velocity, ufl.grad(theta_trial))
    )

    streamline_test = ufl.dot(
        velocity,
        ufl.grad(z),
    )

    a = (
        theta_trial * z / dt
        + ufl.dot(velocity, ufl.grad(theta_trial)) * z
        + tau * residual_trial * streamline_test
    ) * ufl.dx

    L = (
        theta_prev * z / dt
        + tau * (theta_prev / dt) * streamline_test
    ) * ufl.dx

    a_form = fem.form(a)
    L_form = fem.form(L)

    A = fem.petsc.create_matrix(a_form)
    b = fem.petsc.create_vector(Vtheta)
    theta_new = fem.Function(Vtheta)
    theta_new.name = "theta_new"

    ksp = PETSc.KSP().create(comm)
    ksp.setOperators(A)
    ksp.setType("gmres")
    ksp.setTolerances(rtol=1.0e-10, atol=1.0e-12)
    ksp.getPC().setType("jacobi")


    def assemble_and_solve_transport():
        A.zeroEntries()
        fem.petsc.assemble_matrix(A, a_form, bcs=[])
        A.assemble()

        with b.localForm() as b_loc:
            b_loc.set(0.0)
        fem.petsc.assemble_vector(b, L_form)
        b.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES,
            mode=PETSc.ScatterMode.REVERSE,
        )

        ksp.solve(b, theta_new.x.petsc_vec)
        theta_new.x.scatter_forward()


    # ------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------

    dx = ufl.dx(domain=mesh)

    mass_form = fem.form(theta * dx)
    l2_form = fem.form(theta**2 * dx)

    eta = fem.Function(Vtheta)
    eta.name = "eta"
    eta_trial = ufl.TrialFunction(Vtheta)
    zeta = ufl.TestFunction(Vtheta)

    a_eta = (
        ufl.inner(ufl.grad(eta_trial), ufl.grad(zeta))
        + eta_trial * zeta
    ) * dx
    L_eta = theta * zeta * dx

    eta_problem = LinearProblem(
        a_eta,
        L_eta,
        bcs=[],
        u=eta,
        petsc_options_prefix="mix_norm_",
        petsc_options={
            "ksp_type": "cg",
            "ksp_rtol": 1.0e-10,
            "ksp_atol": 1.0e-12,
            "pc_type": "jacobi",
        },
    )

    mix_form = fem.form(theta * eta * dx)


    def global_integral(form):
        local = fem.assemble_scalar(form)
        return mesh.comm.allreduce(local, op=MPI.SUM)


    def scalar_mass():
        return global_integral(mass_form)


    def scalar_l2_squared():
        return global_integral(l2_form)


    def mix_norm():
        """
        Compute ||theta||_(H^1)' using

            (grad(eta), grad(zeta)) + (eta, zeta) = (theta, zeta)

        with natural homogeneous Neumann boundary conditions.

        The squared norm is (theta, eta).
        """
        eta_problem.solve()
        eta.x.scatter_forward()

        norm_squared = global_integral(mix_form)
        return float(np.sqrt(max(norm_squared, 0.0)))


    # ------------------------------------------------------------
    # Time integration
    # ------------------------------------------------------------

    nsteps = int(round(T_FINAL / DT))

    if not np.isclose(nsteps * DT, T_FINAL):
        raise ValueError("T_FINAL must be an integer multiple of DT")

    times = [0.0]
    masses = [scalar_mass()]
    l2_values = [scalar_l2_squared()]
    mix_values = [mix_norm()]

    for n in range(nsteps):
        t_new = (n + 1) * DT

        # Update the velocity at the new time level.
        update_velocity(t_new, velocity)

        # Reassemble for updated velocity/theta_prev and solve one step.
        assemble_and_solve_transport()

        # Advance the scalar.
        theta.x.array[:] = theta_new.x.array
        theta.x.scatter_forward()

        theta_prev.x.array[:] = theta.x.array
        theta_prev.x.scatter_forward()

        times.append(t_new)
        masses.append(scalar_mass())
        l2_values.append(scalar_l2_squared())
        mix_values.append(mix_norm())

        if (n + 1) % 20 == 0:
            if comm.rank == 0:
                print(
                    f"t={t_new:.4f}, "
                    f"mass={masses[-1]:.8e}, "
                    f"L2^2={l2_values[-1]:.8e}, "
                    f"mix={mix_values[-1]:.8e}"
                )


    # ------------------------------------------------------------
    # Save diagnostics
    # ------------------------------------------------------------
    out_name = f"scalar_transport_diagnostics_N{N}_dt{DT}.csv"
    if comm.rank == 0:
        np.savetxt(
            out_name,
            np.column_stack((
                times,
                masses,
                l2_values,
                mix_values,
            )),
            delimiter=",",
            header="time,mass,L2_squared,mix_norm",
            comments="",
        )

        print("Initial mass:", masses[0])
        print("Final mass:", masses[-1])
        print("Initial L2 squared:", l2_values[0])
        print("Final L2 squared:", l2_values[-1])
        print("Initial mix norm:", mix_values[0])
        print("Final mix norm:", mix_values[-1])

    #return masses, scalar L2 norm, mix norm
    return times, masses, l2_values, mix_values


if __name__ == "__main__":
    
    N_VALS = [16,32,64,128]
    DT_VALS = [0.04, 0.02, 0.01, 0.005]
    
    # Spatial refinement at a small fixed DT so spatial/SUPG behavior isn't masked by large time steps
    spatial_results = {}
    for N in N_VALS:
        print(f"N={N}","from", N_VALS)
        times, masses, l2_values, mix_values = advection_solver(N=N, DT=0.0025, T_FINAL=1.0)
        spatial_results[N] = (times, masses, l2_values, mix_values)

    # Temporal refinement at a finer fixed N to isolate dt convergence
    temporal_results = {}
    for dt in DT_VALS:
        print("dt=", dt, "from", DT_VALS)
        times, masses, l2_values, mix_values = advection_solver(N=128, DT=dt, T_FINAL=1.0)
        temporal_results[dt] = (times, masses, l2_values, mix_values)

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        print("\n=== Spatial Refinement (DT = 0.0025, T_FINAL = 1.0) ===")
        print(f"{'N':>5} | {'L2^2(T)':>14} | {'mix_norm(T)':>14} | {'|dMass|':>12}")
        print("-" * 55)
        for N in N_VALS:
            _, m, l2, mix = spatial_results[N]
            print(f"{N:5d} | {l2[-1]:14.8e} | {mix[-1]:14.8e} | {abs(m[-1] - m[0]):12.3e}")

        print("\n=== Temporal Refinement (N = 128, T_FINAL = 1.0) ===")
        print(f"{'dt':>8} | {'L2^2(T)':>14} | {'mix_norm(T)':>14} | {'|dMass|':>12}")
        print("-" * 58)
        for dt in DT_VALS:
            _, m, l2, mix = temporal_results[dt]
            print(f"{dt:8.4f} | {l2[-1]:14.8e} | {mix[-1]:14.8e} | {abs(m[-1] - m[0]):12.3e}")

        # Spatial plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        for N in N_VALS:
            t, _, l2, mix = spatial_results[N]
            ax1.plot(t, l2, label=f"N={N}")
            ax2.plot(t, mix, label=f"N={N}")
        ax1.set_title(
            r"Spatial Refinement: $\|\theta(t)\|_{L^2(\Omega)}^2$"
            r" ($\Delta t=0.0025$)"
        )
        ax1.set_ylabel(r"$\|\theta(t)\|_{L^2(\Omega)}^2$")
        ax1.set_xlabel("t")
        ax1.legend()
        ax2.set_title(
            r"Spatial Refinement: $\|\theta(t)\|_{(H^1(\Omega))'}$"
            r" ($\Delta t=0.0025$)"
        )
        ax2.set_ylabel(r"$\|\theta(t)\|_{(H^1(\Omega))'}$")
        ax2.set_xlabel("t")
        ax2.legend()
        fig.tight_layout()
        fig.savefig("spatial_refinement_diagnostics.png", dpi=200)
        plt.close(fig)

        # Temporal plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        for dt in DT_VALS:
            t, _, l2, mix = temporal_results[dt]
            ax1.plot(t, l2, label=f"dt={dt}")
            ax2.plot(t, mix, label=f"dt={dt}")
        ax1.set_title(
            r"Temporal Refinement: $\|\theta(t)\|_{L^2(\Omega)}^2$"
            r" ($N=128$)")
        ax1.set_xlabel(r"$t$")
        ax1.set_ylabel(r"$\|\theta(t)\|_{L^2(\Omega)}^2$")
        ax1.legend()

        ax2.set_title(
            r"Temporal Refinement: $\|\theta(t)\|_{(H^1(\Omega))'}$"
            r" ($N=128$)")
        ax2.set_xlabel("t")
        ax2.set_ylabel(r"$\|\theta(t)\|_{(H^1(\Omega))'}$")
        ax2.legend()
        fig.tight_layout()
        fig.savefig("temporal_refinement_diagnostics.png", dpi=200)
        plt.close(fig)