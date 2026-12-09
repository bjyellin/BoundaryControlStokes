"""Steady Stokes, Galerkin Taylor-Hood (P2-P1), unit square.
   -mu*Lap(u) + grad(p) = f,  div(u) = 0,  u = 0 on boundary,  mean(p) = 0
   f = [G, 0],  G = exp(-((x-.5)^2 + (y-.5)^2) / (2 sigma^2))
"""

"""
Steady incompressible Stokes solver using Galerkin FEM.

Mathematical problem
--------------------
    -mu * Laplacian(u) + grad(p) = f
    div(u) = 0
    u = 0 on the boundary

Numerical methods
-----------------
- Taylor-Hood P2-P1 finite elements.
- Mixed velocity-pressure variational formulation.
- Zero-mean pressure constraint.

Supported experiments
---------------------
- Steady Stokes flow under Gaussian forcing.
- Variation of Gaussian forcing location and amplitude.
- Verification of quadratic kinetic energy scaling.

Validation objectives
---------------------
- Compute reference solutions for the steady Stokes problem.
- Provide reference kinetic energies for verification of the
  time-dependent Galerkin Stokes solver.
- Compare steady and unsteady solutions on the same spatial mesh.

Outputs
-------
- Steady velocity and pressure solutions.
- Steady-state kinetic energies.
"""


import numpy as np
import ufl
import basix.ufl
from mpi4py import MPI
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem

mu = 1.0
sigma = 0.08
N_values = [16,32,64,128]
comm = MPI.COMM_WORLD

GAUSSIAN_CENTER = np.array([0.5, 0.5])


def solve(N):
    domain = mesh.create_unit_square(comm, N, N, mesh.CellType.triangle)
    cell = domain.basix_cell()

    # Taylor-Hood: P2 velocity (vector), P1 pressure
    el_u = basix.ufl.element("Lagrange", cell, 2, shape=(2,))
    el_p = basix.ufl.element("Lagrange", cell, 1)
    W = fem.functionspace(domain, basix.ufl.mixed_element([el_u, el_p]))
    V, _ = W.sub(0).collapse()
    Q, _ = W.sub(1).collapse()

    (u, p) = ufl.TrialFunctions(W)
    (v, q) = ufl.TestFunctions(W)

    x = ufl.SpatialCoordinate(domain)
    G = ufl.exp(-((x[0] - GAUSSIAN_CENTER[0]) ** 2 + (x[1] - GAUSSIAN_CENTER[1]) ** 2) / (2 * sigma**2))
    f = ufl.as_vector((G, 0.0))

    dx = ufl.dx(domain=domain, metadata={"quadrature_degree": 8})

    a = (mu * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx
         - p * ufl.div(v) * dx
         + ufl.div(u) * q * dx)
    L = ufl.inner(f, v) * dx

    # u = 0 on the whole boundary
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facets = mesh.exterior_facet_indices(domain.topology)
    u_zero = fem.Function(V)
    dofs_u = fem.locate_dofs_topological((W.sub(0), V), fdim, facets)
    bc_u = fem.dirichletbc(u_zero, dofs_u, W.sub(0))

    # Pin one pressure dof to remove the constant null space;
    # the mean is subtracted afterwards (does not affect u).
    p_zero = fem.Function(Q)
    dofs_p = fem.locate_dofs_geometrical(
        (W.sub(1), Q),
        lambda X: np.isclose(X[0], 0.0) & np.isclose(X[1], 0.0),
    )
    bc_p = fem.dirichletbc(p_zero, dofs_p, W.sub(1))

    # NOTE: on dolfinx >= 0.10, add petsc_options_prefix="stokes_" below.
    problem = LinearProblem(
    a, L, bcs=[bc_u, bc_p],
    petsc_options_prefix="stokes_",
    petsc_options={
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    },
)
    wh = problem.solve()

    uh = wh.sub(0).collapse()
    ph = wh.sub(1).collapse()

    # Zero-mean pressure
    area = comm.allreduce(fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain=domain))), op=MPI.SUM)
    p_mean = comm.allreduce(fem.assemble_scalar(fem.form(ph * ufl.dx(domain=domain))), op=MPI.SUM) / area
    ph.x.array[:] -= p_mean

    def integral(expr):
        return comm.allreduce(fem.assemble_scalar(fem.form(expr * dx)), op=MPI.SUM)

    E1 = integral(uh[0] ** 2)
    E2 = integral(uh[1] ** 2)
    KE = 0.5 * (E1 + E2)
    power_in = integral(ufl.inner(f, uh))
    dissipation = mu * integral(ufl.inner(ufl.grad(uh), ufl.grad(uh)))
    max_u = comm.allreduce(np.max(np.linalg.norm(uh.x.array.reshape(-1, 2), axis=1)), op=MPI.MAX)
    div_u = np.sqrt(integral(ufl.div(uh) ** 2))

    # return dict(N=N, E1=E1, E2=E2, KE=KE, power_in=power_in,
    #             dissipation=dissipation, max_u=max_u, div_u=div_u)
    return dict(
        N=N,
        E1=E1,
        E2=E2,
        KE=KE,
        power_in=power_in,
        dissipation=dissipation,
        max_u=max_u,
        div_u=div_u,
        uh=uh,
        ph=ph,
        domain=domain,
        V=V,
        Q=Q)


if comm.rank == 0:
    print(f"{'N':>5} {'E1':>11} {'E2':>11} {'KE':>11} {'(f,u)':>11} "
          f"{'mu|grad u|^2':>13} {'max|u|':>10} {'||div u||':>10}")
for N in N_values:
    r = solve(N)
    # if comm.rank == 0:
    #     print(f"{r['N']:>5} {r['E1']:11.4e} {r['E2']:11.4e} {r['KE']:11.4e} "
    #           f"{r['power_in']:11.4e} {r['dissipation']:13.4e} "
    #           f"{r['max_u']:10.3e} {r['div_u']:10.2e}")
    energy_results = []

if comm.rank == 0:
    print(f"{'N':>5} {'E1':>11} {'E2':>11} {'KE':>11} {'(f,u)':>11} "
          f"{'mu|grad u|^2':>13} {'max|u|':>10} {'||div u||':>10}")

for N in N_values:
    r = solve(N)

    if comm.rank == 0:
        energy_results.append((N, r["KE"]))

        print(f"{r['N']:>5} {r['E1']:11.4e} {r['E2']:11.4e} {r['KE']:11.4e} "
              f"{r['power_in']:11.4e} {r['dissipation']:13.4e} "
              f"{r['max_u']:10.3e} {r['div_u']:10.2e}")


# Convert a number to LaTeX scientific notation
def latex_scientific(value, precision=12):
    mantissa, exponent = f"{value:.{precision}e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


# Generate LaTeX table
if comm.rank == 0:
    print("\nLaTeX table:\n")

    print(r"\begin{table}[ht]")
    print(r"    \centering")
    print(
        r"    \caption{$P2-P1$ Finite Element solution of "
        r"\eqref{problem:stokes_gaussian_forcing} and kinetic "
        r"energy under mesh refinement. Gaussian forcing given by "
        r"$[\exp(-((x - 0.5)^2 + (y - 0.5)^2) / "
        r"(2 \cdot 0.08^2)),0]^T$, zero Dirichlet boundary "
        r"conditions.}"
    )
    print(
        r"    \label{tab:galerkin_validation_vs_mesh_size_vs_energy_steady_problem}"
    )
    print(r"    \begin{tabular}{cc}")
    print(r"        \hline")
    print(r"        $N$ & Kinetic Energy \\")
    print(r"        \hline")

    for N, KE in energy_results:
        energy_latex = latex_scientific(KE)

        if N == max(N_values):
            print(
                rf"        \textbf{{{N}}} & "
                rf"$\mathbf{{{energy_latex}}}$ \\"
            )
        else:
            print(rf"        {N} & ${energy_latex}$ \\")

    print(r"        \hline")
    print(r"    \end{tabular}")
    print(r"\end{table}")