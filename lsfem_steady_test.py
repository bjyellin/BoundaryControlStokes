"""
Steady Stokes Solver: LSFEM Numerical Verification

Purpose:
    Solve the steady incompressible Stokes equations on the
    unit square using the velocity-vorticity-pressure
    least-squares finite element method (LSFEM).

Numerical method:
    - Continuous piecewise quadratic (P2) elements for velocity.
    - Continuous piecewise linear (P1) elements for vorticity
      and pressure.
    - Homogeneous Dirichlet velocity boundary conditions.
    - Zero-mean pressure constraint enforced through an
      augmented linear system.
    - Direct solution using PETSc LU factorization with MUMPS.

Available experiments:
    mesh_refinement:
        Compute interpolation errors and LSFEM solution errors
        in the L2 norm and H1 seminorm for velocity, vorticity,
        and pressure. Calculate observed convergence rates and
        compare against reference convergence orders.
        Requires a problem with a known exact solution.

    energy_response:
        Investigate the quadratic scaling of steady kinetic
        energy with forcing magnitude for single and double
        Gaussian forcing configurations.

        For constant_gaussian, automatically loop over the
        three prescribed Gaussian centers.

        For two_constant_gaussians, use the two forcing
        locations defined in the problem class.

        Compute total kinetic energy and the individual
        squared velocity component integrals for forcing
        multipliers c = 1, 10, and 100.

    ls_functional_convergence:
        Evaluate the least-squares functional and kinetic
        energy over a sequence of refined meshes.

    check_maximum_velocity:
        Investigate the convergence of the maximum velocity
        magnitude under mesh refinement. Compute forcing
        normalization factors that produce a unit maximum
        velocity magnitude at the velocity degrees of freedom.

        Compute normalized steady kinetic energies for the
        three prescribed Gaussian centers.

Configuration:
    Select the experiment using the 'test' variable.
    Select the mathematical problem using 'problem_type'.

    Available problem types include:
        - constant_gaussian
        - two_constant_gaussians
        - zero_forcing
        - stream_function

    Set mu to specify the viscosity.
    Set N or N_values within the selected experiment to
    specify the mesh resolution.

    Configure GAUSSIAN_CENTERS, GAUSSIAN_SIGMA, and
    GAUSSIAN_AMPLITUDE for the Gaussian forcing experiments.

    Set f_multiplier_values to specify the forcing magnitudes
    used in the energy response experiment.

Outputs:
    - Interpolation and solution error convergence plots.
    - Least-squares functional convergence plots.
    - LaTeX tables of errors and observed convergence rates.
    - LaTeX tables of steady kinetic energies and squared
      velocity component integrals.
    - Maximum velocity and forcing normalization tables.
    - Numerical diagnostics printed to the terminal.

Local dependencies:
    weak_form.py
    create_velocity_bcs.py
    LSFEMStokesVorticityPressure.py

External dependencies:
    DOLFINx, Basix, UFL, PETSc with MUMPS, mpi4py,
    NumPy, and Matplotlib.

Usage:
    python lsfem_steady_test.py

    The augmented pressure-constraint implementation requires
    a serial run (one MPI process).

    Figures and LaTeX tables are saved in the current
    working directory.
"""

import basix
from weak_form import create_bilinear_form_steady, create_linear_form_steady, evaluate_steady_residuals, evaluate_steady_least_squares_functional
from create_velocity_bcs import create_velocity_bc, create_velocity_bc2
from LSFEMStokesVorticityPressure import LSFEMStokesVorticityPressureClass
import dolfinx.fem.petsc
import matplotlib.pyplot as plt


def plot_ls_functional_convergence(N_values, ls_values):
    """
    Plots the least-squares functional against mesh size.
    """

    h_values = 1.0 / np.array(N_values, dtype=float)
    ls_values = np.array(ls_values, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    ax.loglog(
        h_values,
        ls_values,
        'o-',
        color='tab:blue',
        lw=2,
        label='Least-squares functional'
    )

    ax.set_xlabel(r'Mesh size $h=1/N$', fontsize=12)
    ax.set_ylabel(r'Least-squares functional', fontsize=12)
    ax.set_title('Least-Squares Functional vs. Mesh Size', fontsize=13)

    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.set_xticks(h_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())

    ax.legend()
    plt.tight_layout()

    plt.savefig('least_squares_functional_vs_mesh_size.png', dpi=300)
    plt.show()

def plot_interpolation_convergence(
    N_values,
    u_L2_interp,
    u_H1_interp,
    omega_L2_interp,
    omega_H1_interp,
    p_L2_interp,
    p_H1_interp
):
    """
    Generates a log-log convergence plot comparing interpolation errors
    against theoretical reference slopes for the P2-P1-P1 spaces.
    """

    h_values = 1.0 / np.array(N_values, dtype=float)

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)

    # Observed interpolation errors
    ax.loglog(h_values, u_L2_interp, 'o-', color='tab:blue',
              lw=2, label=r'Velocity $L^2$ ($P_2$)')

    ax.loglog(h_values, u_H1_interp, 's-', color='tab:orange',
              lw=2, label=r'Velocity $H^1$ ($P_2$)')

    ax.loglog(h_values, omega_L2_interp, 'd-', color='tab:green',
              lw=2, label=r'Vorticity $L^2$ ($P_1$)')

    ax.loglog(h_values, omega_H1_interp, 'v-', color='tab:purple',
              lw=2, label=r'Vorticity $H^1$ ($P_1$)')

    ax.loglog(h_values, p_L2_interp, '^-', color='tab:red',
              lw=2, label=r'Pressure $L^2$ ($P_1$)')

    ax.loglog(h_values, p_H1_interp, 'x-', color='tab:brown',
              lw=2, label=r'Pressure $H^1$ ($P_1$)')

    # Reference O(h^3): P2 velocity L2 interpolation
    C_h3 = u_L2_interp[0] / h_values[0]**3
    ax.loglog(h_values, C_h3 * h_values**3, 'k--',
              alpha=0.6, label=r'Ref $O(h^3)$')

    # Reference O(h^2): P2 velocity H1 and P1 scalar L2 interpolation
    C_h2 = u_H1_interp[0] / h_values[0]**2
    ax.loglog(h_values, C_h2 * h_values**2, 'k:',
              alpha=0.7, label=r'Ref $O(h^2)$')

    # Reference O(h): P1 scalar H1 interpolation
    C_h1 = omega_H1_interp[0] / h_values[0]
    ax.loglog(h_values, C_h1 * h_values, 'k-.',
              alpha=0.6, label=r'Ref $O(h)$')

    # Formatting
    ax.set_xlabel(r'Mesh Parameter $h \propto 1/N$', fontsize=12)
    ax.set_ylabel('Interpolation Error', fontsize=12)

    ax.set_title(
        'Interpolation Error Convergence Study ($P_2-P_1-P_1$ Spaces)',
        fontsize=13,
        pad=10
    )

    ax.grid(True, which="both", ls="--", alpha=0.4)

    ax.set_xticks(h_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())

    ax.legend(loc='best', frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig('interpolation_convergence.png', dpi=300)
    plt.show()

def plot_method_convergence(
    N_values,
    u_L2, u_H1,
    omega_L2, omega_H1,
    p_L2, p_H1
):
    """
    Plots actual LSFEM solution errors versus mesh size.
    Includes theoretical reference slopes.
    """

    h_values = 1.0 / np.array(N_values, dtype=float)

    # Reference convergence orders to investigate.
    # These are hypotheses to compare against your
    # theoretical error estimates.
    l2_orders = {
        "Velocity": 2,
        "Vorticity": 2,
        "Pressure": 2
    }

    h1_orders = {
        "Velocity": 2,
        "Vorticity": 1,
        "Pressure": 1
    }

    # ---------------------------------------
    # Helper for plotting reference slopes
    # ---------------------------------------
    def add_reference_line(ax, h, errors, order, label):
        reference = errors[0] * (h / h[0])**order

        ax.loglog(
            h,
            reference,
            linestyle=":",
            color="gray",
            alpha=0.8,
            label=label
        )

    # ---------------------------------------
    # Plot 1: L2 convergence
    # ---------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    l2_data = [
        ("Velocity", u_L2, 'o-'),
        ("Vorticity", omega_L2, 's-'),
        ("Pressure", p_L2, 'd-')
    ]

    for name, errors, style in l2_data:
        ax.loglog(
            h_values,
            errors,
            style,
            lw=2,
            label=rf'{name} $L^2$'
        )

        add_reference_line(
            ax,
            h_values,
            errors,
            l2_orders[name],
            rf'{name} reference $O(h^{{{l2_orders[name]}}})$'
        )

    ax.set_xlabel(r'Mesh size $h$')
    ax.set_ylabel(r'$L^2$ Error')
    ax.set_title(r'LSFEM $L^2$ Error Convergence')
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig('lsfem_L2_convergence.png', dpi=300)
    plt.show()

    # ---------------------------------------
    # Plot 2: H1 seminorm convergence
    # ---------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    h1_data = [
        ("Velocity", u_H1, 'o-'),
        ("Vorticity", omega_H1, 's-'),
        ("Pressure", p_H1, 'd-')
    ]

    for name, errors, style in h1_data:
        ax.loglog(
            h_values,
            errors,
            style,
            lw=2,
            label=rf'{name} $H^1$ seminorm'
        )

        add_reference_line(
            ax,
            h_values,
            errors,
            h1_orders[name],
            rf'{name} reference $O(h^{{{h1_orders[name]}}})$'
        )

    ax.set_xlabel(r'Mesh size $h$')
    ax.set_ylabel(r'$H^1$ Seminorm Error')
    ax.set_title(r'LSFEM $H^1$ Seminorm Error Convergence')
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig('lsfem_H1_convergence.png', dpi=300)
    plt.show()

def compute_velocity_interpolation_errors(u_exact, W):
    import ufl
    from dolfinx import fem
    from mpi4py import MPI
    from petsc4py import PETSc
    import numpy as np

    domain = W.mesh
    comm = domain.comm

    # Extract the quadratic velocity space
    V, dof_map = W.sub(2).collapse()

    # Interpolate exact velocity into P2 space
    u_interp = fem.Function(V)

    interpolation_points = V.element.interpolation_points

    # Handle DOLFINx versions where this is a method
    if callable(interpolation_points):
        interpolation_points = interpolation_points()

    expr = fem.Expression(
        u_exact,
        interpolation_points
    )

    u_interp.interpolate(expr)
    u_interp.x.scatter_forward()

    # Compute interpolation errors
    dx = ufl.Measure("dx", domain=domain)

    error = u_exact - u_interp

    error_L2_local = fem.assemble_scalar(
        fem.form(
            ufl.inner(error, error) * dx
        )
    )

    error_H1_local = fem.assemble_scalar(
        fem.form(
            ufl.inner(ufl.grad(error), ufl.grad(error)) * dx
        )
    )

    error_L2 = np.sqrt(
        comm.allreduce(error_L2_local, op=MPI.SUM)
    )

    error_H1 = np.sqrt(
        comm.allreduce(error_H1_local, op=MPI.SUM)
    )

    return error_L2, error_H1

import dolfinx
import ufl
from mpi4py import MPI
import numpy as np

def compute_scalar_interpolation_errors(scalar_expr, V_scalar):
    """
    Computes the L2 interpolation error and H1 seminorm
    interpolation error for a scalar field.
    """

    mesh = V_scalar.mesh

    # 1. Interpolate the exact solution
    scalar_interp = dolfinx.fem.Function(V_scalar)

    points = V_scalar.element.interpolation_points
    if callable(points):
        points = points()

    expr = dolfinx.fem.Expression(scalar_expr, points)
    scalar_interp.interpolate(expr)
    scalar_interp.x.scatter_forward()

    # 2. Compute the L2 error
    error = scalar_interp - scalar_expr

    l2_form = dolfinx.fem.form(error**2 * ufl.dx)

    local_l2 = dolfinx.fem.assemble_scalar(l2_form)
    global_l2 = mesh.comm.allreduce(local_l2, op=MPI.SUM)

    l2_error = np.sqrt(global_l2)

    # 3. Compute the H1 seminorm error
    h1_form = dolfinx.fem.form(
        ufl.inner(ufl.grad(error), ufl.grad(error)) * ufl.dx
    )

    local_h1 = dolfinx.fem.assemble_scalar(h1_form)
    global_h1 = mesh.comm.allreduce(local_h1, op=MPI.SUM)

    h1_semi_error = np.sqrt(global_h1)

    return l2_error, h1_semi_error


def setup_and_solve_stokes_steady(
    problem, N,
    mu, 
    degree_omega=1,
    degree_p=1,
    degree_u=2,
    solution_function=None,
    f_multiplier=1.0
):
    import numpy as np
    import dolfinx
    import ufl
    from dolfinx import fem, mesh
    from mpi4py import MPI
    from petsc4py import PETSc

    # ------------------------------------------------------------
    # Mesh and mixed finite-element space
    # ------------------------------------------------------------
    domain = mesh.create_unit_square(MPI.COMM_WORLD, N, N)
    print("N", domain.topology.index_map(domain.topology.dim).size_local, flush=True)

    cell = domain.basix_cell()

    element_omega = basix.ufl.element(
        "Lagrange", cell, degree_omega
    )
    element_p = basix.ufl.element(
        "Lagrange", cell, degree_p
    )
    element_u = basix.ufl.element(
        "Lagrange", cell, degree_u, shape=(2,)
    )

    mixed_element = basix.ufl.mixed_element(
        [element_omega, element_p, element_u]
    )
    W = fem.functionspace(domain, mixed_element)

    # ------------------------------------------------------------
    # Forms and boundary conditions
    # Keep the same form definitions as in your existing code.
    # ------------------------------------------------------------
    a_form = create_bilinear_form_steady(problem, mu, W)
    L_form = create_linear_form_steady(problem, mu, W, f_multiplier)
    print("f_multiplier:", f_multiplier, flush=True)

    # This version is for the non-cavity / else case:
    # impose velocity BCs, but do not pin the pressure.
    bcs = create_velocity_bc(W.sub(2))

    # ------------------------------------------------------------
    # Assemble the original sparse system
    # ------------------------------------------------------------
    A = fem.petsc.assemble_matrix(
        fem.form(a_form),
        bcs=bcs,
    )
    A.assemble()

    b = fem.petsc.assemble_vector(fem.form(L_form))

    fem.petsc.apply_lifting(
        b,
        [fem.form(a_form)],
        bcs=[bcs],
    )
    b.ghostUpdate(
        addv=PETSc.InsertMode.ADD,
        mode=PETSc.ScatterMode.REVERSE,
    )
    fem.petsc.set_bc(b, bcs)

    # ------------------------------------------------------------
    # Assemble the pressure-mean constraint vector c:
    #     c_i = integral of the i-th pressure basis function.
    # ------------------------------------------------------------
    dx = ufl.Measure("dx", domain=domain)
    _, q, _ = ufl.TestFunctions(W)

    c_form = fem.form(q * dx)
    c = fem.petsc.assemble_vector(c_form)
    c.ghostUpdate(
        addv=PETSc.InsertMode.ADD,
        mode=PETSc.ScatterMode.REVERSE,
    )

    # ------------------------------------------------------------
    # Sparse augmented system:
    #
    #       [ A   c ] [ x      ]   [ b ]
    #       [ c^T 0 ] [ lambda ] = [ 0 ]
    #
    # This implementation assumes a serial run.
    # ------------------------------------------------------------
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError(
            "This augmented-system implementation is serial-only."
        )

    n = A.getSize()[0]

    c_array = c.getArray(readonly=True).copy()
    b_array = b.getArray(readonly=True).copy()

    A_aug = PETSc.Mat().createAIJ(
        size=(n + 1, n + 1),
        nnz=100,
        comm=PETSc.COMM_SELF,
    )
    A_aug.setUp()

    A_aug.setOption(
    PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR,
    False,)

    # Copy A into the upper-left block.
    # for i in range(n):
    #     cols, vals = A.getRow(i)
    #     try:
    #         A_aug.setValues(i, cols, vals)
    #     finally:
    #         A.restoreRow(i, cols, vals)
    # Copy A into the upper-left block of the augmented matrix.
    
    for i in range(n):
        cols, vals = A.getRow(i)
        A_aug.setValues(i, cols, vals)

    # Add the constraint column and row.
    # The constraint vector is zero on non-pressure DOFs.
    for i, ci in enumerate(c_array):
        if ci != 0.0:
            A_aug.setValue(i, n, ci)
            A_aug.setValue(n, i, ci)

    A_aug.assemble()

    # Augmented right-hand side.
    b_aug = PETSc.Vec().createSeq(n + 1, comm=PETSc.COMM_SELF)
    b_aug.setValues(np.arange(n, dtype=PETSc.IntType), b_array)
    b_aug.setValue(n, 0.0)
    b_aug.assemble()

    # ------------------------------------------------------------
    # Solve the sparse augmented system with PETSc
    # ------------------------------------------------------------
    solution_vec = b_aug.duplicate()

    ksp = PETSc.KSP().create(PETSc.COMM_SELF)
    ksp.setOperators(A_aug)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")

    # Request MUMPS, as in your existing solver, if available.
    ksp.getPC().setFactorSolverType("mumps")

    ksp.solve(b_aug, solution_vec)

    reason = ksp.getConvergedReason()
    print(f"PETSc converged reason: {reason}", flush=True)

    if reason < 0:
        raise RuntimeError("PETSc failed to solve the augmented system.")

    # ------------------------------------------------------------
    # Transfer the finite-element portion of the solution
    # ------------------------------------------------------------
    solution = solution_vec.getArray(readonly=True).copy()

    # w = fem.Function(W)
    # w.x.array[:] = solution[:n]
    # w.x.scatter_forward()
    
    # Reuse the supplied solution function when available.
    # Otherwise, create a new one.
    if solution_function is None:
        w = fem.Function(W)
    else:
        w = solution_function

    w.x.array[:] = solution[:n]
    w.x.scatter_forward()


    # Evaluate least squares functional
    # Evaluate scalar least-squares functional
    ls_local = evaluate_steady_least_squares_functional(
        problem, mu, W, w
    )

    ls_value = MPI.COMM_WORLD.allreduce(
        ls_local,
        op=MPI.SUM
    )

    print(f"Least-squares functional: {ls_value:.8e}")

    # ------------------------------------------------------------
    # Verify the zero-mean pressure constraint
    # ------------------------------------------------------------
    pressure_integral_local = fem.assemble_scalar(
        fem.form(w.sub(1) * dx)
    )
    pressure_integral = MPI.COMM_WORLD.allreduce(
        pressure_integral_local,
        op=MPI.SUM,
    )

    # print(
    #     "Pressure integral (should be zero):",
    #     pressure_integral,
    #     flush=True,
    # )

    # ------------------------------------------------------------
    # Clean up PETSc objects
    # ------------------------------------------------------------
    ksp.destroy()
    solution_vec.destroy()
    b_aug.destroy()
    A_aug.destroy()
    A.destroy()
    b.destroy()
    c.destroy()

    print("Solve complete!", flush=True)

    return w, W, ls_value

def compute_energy_response(w, W):
    import ufl
    from dolfinx import fem
    from mpi4py import MPI

    dx = ufl.Measure("dx", domain=W.mesh)

    u = w.sub(2)

    energy_local = fem.assemble_scalar(
        fem.form(0.5 * ufl.inner(u, u) * dx)
    )

    energy = MPI.COMM_WORLD.allreduce(
        energy_local,
        op=MPI.SUM
    )

    return energy

def compute_component_energies(w, W):
    import ufl
    from dolfinx import fem
    from mpi4py import MPI

    dx = ufl.Measure("dx", domain=W.mesh)
    u = w.sub(2)

    I1_local = fem.assemble_scalar(fem.form(u[0]**2 * dx))
    I2_local = fem.assemble_scalar(fem.form(u[1]**2 * dx))

    I1 = MPI.COMM_WORLD.allreduce(I1_local, op=MPI.SUM)
    I2 = MPI.COMM_WORLD.allreduce(I2_local, op=MPI.SUM)
    return I1, I2


# test = "energy_response" # "energy_response" or "mesh_refinement" or "check_maximum_velocity"

# problem_type = "constant_gaussian" #constant_gaussian, two_constant_gaussians, zero_forcing, stream_function

# mu = 1.0

# # Select the experiment based on the problem
# problem = LSFEMStokesVorticityPressureClass(
#     mu=mu,
#     weighted=1,
#     problem=problem_type
# )

test = "energy_response" #test options: check_maximum_velocity, mesh_refinement, energy_response, ls_functional_convergence

problem_type = "two_constant_gaussians" #options: constant_gaussian, two_constant_gaussians, zero_forcing, stream_function

mu = 1.0

GAUSSIAN_CENTERS = [
    (0.5, 0.5),
    (0.25, 0.25),
    (0.75, 0.75)
]
GAUSSIAN_SIGMA = 0.08
GAUSSIAN_AMPLITUDE = 1.0

problem = LSFEMStokesVorticityPressureClass(
    mu=mu,
    weighted=1,
    problem=problem_type,
    gaussian_center=(0.5, 0.5),
    gaussian_sigma=GAUSSIAN_SIGMA,
    gaussian_amplitude=GAUSSIAN_AMPLITUDE
)





def convergence_rates(N_values, errors):
    """Observed order between successive refinements (first entry is NaN)."""
    N = np.asarray(N_values, dtype=float)
    e = np.asarray(errors, dtype=float)
    rates = np.full(len(e), np.nan)
    rates[1:] = np.log(e[:-1] / e[1:]) / np.log(N[1:] / N[:-1])
    return rates


def sci(x):
    """3-significant-digit LaTeX scientific notation."""
    mantissa, exponent = f"{x:.2e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def latex_convergence_table(N_values, columns, caption, label, filename=None):
    """
    columns: list of (latex_header, error_list) pairs.
    Returns a booktabs table string with an error and a rate column per entry.
    """
    rates = [convergence_rates(N_values, errs) for _, errs in columns]
    ncols = 1 + 2 * len(columns)

    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        rf"    \caption{{{caption}}}",
        rf"    \label{{{label}}}",
        r"    \small",
        r"    \begin{tabular}{" + "c" * ncols + "}",
        r"        \toprule",
        "        $N$ & "
        + " & ".join(f"{h} & Rate" for h, _ in columns)
        + r" \\",
        r"        \midrule",
    ]

    for i, N in enumerate(N_values):
        cells = [str(N)]
        for (_, errs), r in zip(columns, rates):
            cells.append(sci(errs[i]))
            cells.append("--" if i == 0 else f"{r[i]:.2f}")
        lines.append("        " + " & ".join(cells) + r" \\")

    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ]
    table = "\n".join(lines)

    if filename is not None:
        with open(filename, "w") as f:
            f.write(table + "\n")
    return table

if __name__ == "__main__":

    import numpy as np
    import ufl
    from mpi4py import MPI
    from dolfinx import fem

    degree_omega = 1
    degree_p = 1
    degree_u = 2

    # ------------------------------------------------------------
    # Define the Stokes problem
    # ------------------------------------------------------------
    
    #The two problems I test here are "constant_gaussian" and "two_constant_gaussians"
    #These are both steady tests
    #constant_gaussian is a single Gaussian forcing term at the center of the domain
    #For this, I want to see how the kinetic energy scales as f_multiplier is increased, and compare to the finite difference reference values

    #two_constant_gaussians is a steady test with two Gaussian forcing terms, one at (0.25, 0.25) and one at (0.75, 0.75)
    #For this, I want to see how the kinetic energy scales as f_multiplier is increased, and compare to the finite difference reference values
    
    def compute_solution_errors(problem, w, W):
        import ufl
        from dolfinx import fem
        from mpi4py import MPI
        import numpy as np

        mesh = W.mesh
        dx = ufl.Measure("dx", domain=mesh)

        # Numerical solution
        omega_h, p_h, u_h = ufl.split(w)

        # Exact solution
        x = ufl.SpatialCoordinate(mesh)

        u_exact = problem.u_ex(x, 0)
        omega_exact = problem.omega_ex(x, 0)
        p_exact = problem.p_ex(x, 0)

        if u_exact is None: 
            return None, None, None, None, None, None

        # Error expressions
        if u_exact is not None:
            u_error = u_h - u_exact
            omega_error = omega_h - omega_exact
            p_error = p_h - p_exact

            # L2 errors
            u_L2_local = fem.assemble_scalar(
                fem.form(ufl.inner(u_error, u_error) * dx)
            )

            omega_L2_local = fem.assemble_scalar(
                fem.form(omega_error**2 * dx)
            )

            p_L2_local = fem.assemble_scalar(
                fem.form(p_error**2 * dx)
            )

            # H1 seminorm error for velocity
            u_H1_local = fem.assemble_scalar(
                fem.form(ufl.inner(ufl.grad(u_error),
                                ufl.grad(u_error)) * dx)
            )

            # H1 seminorm errors for vorticity and pressure
            omega_H1_local = fem.assemble_scalar(
                fem.form(
                    ufl.inner(ufl.grad(omega_error),
                            ufl.grad(omega_error)) * dx
                )
            )

            p_H1_local = fem.assemble_scalar(
                fem.form(
                    ufl.inner(ufl.grad(p_error),
                            ufl.grad(p_error)) * dx
                )
            )

            # MPI reductions
            comm = MPI.COMM_WORLD

            u_L2 = np.sqrt(comm.allreduce(u_L2_local, op=MPI.SUM))
            omega_L2 = np.sqrt(comm.allreduce(omega_L2_local, op=MPI.SUM))
            p_L2 = np.sqrt(comm.allreduce(p_L2_local, op=MPI.SUM))
            u_H1 = np.sqrt(comm.allreduce(u_H1_local, op=MPI.SUM))
            omega_H1 = np.sqrt(
                comm.allreduce(omega_H1_local, op=MPI.SUM)
            )

            p_H1 = np.sqrt(
                comm.allreduce(p_H1_local, op=MPI.SUM)
            )

        return u_L2, u_H1, omega_L2, p_L2, omega_H1, p_H1

    # ------------------------------------------------------------
    # Store refinement results
    # ------------------------------------------------------------
    ls_values = []
    energy_values = []


    if test == "mesh_refinement":

        #Error storage 
        u_L2_values = []
        u_H1_values = []
        omega_L2_values = []
        omega_H1_values = []
        p_H1_values = []
        p_L2_values = []
        u_L2_interp_values = []
        u_H1_interp_values = []
        p_L2_interp_values = []
        p_H1_interp_values = []
        omega_L2_interp_values = []
        omega_H1_interp_values = []

        max_velocities_at_each_N = []

        # ------------------------------------------------------------
        # Mesh refinement study
        # ------------------------------------------------------------
        # ------------------------------------------------------------
        # Problem parameters
        # ------------------------------------------------------------
        N_values = [16, 32, 64, 128]
        
        for N in N_values:

            print(f"\n{'='*50}")
            print(f"Solving steady Stokes problem with N={N}")
            print(f"{'='*50}", flush=True)


            
            w, W, ls_functional = setup_and_solve_stokes_steady(
                problem=problem,
                N=N,
                mu=mu,
                degree_omega=degree_omega,
                degree_p=degree_p,
                degree_u=degree_u
            )

            # Extract velocity field
            u_h = w.sub(2).collapse()

            # Compute maximum velocity magnitude at velocity DOFs
            u_values = u_h.x.array.reshape((-1, 2))
            u_magnitudes = np.linalg.norm(u_values, axis=1)

            u_max_local = np.max(u_magnitudes)
            u_max = MPI.COMM_WORLD.allreduce(u_max_local, op=MPI.MAX)

            max_velocities_at_each_N.append(u_max)

            print(f"Maximum velocity magnitude: {u_max:.8e}")

            #Compute the solution errors
            u_L2, u_H1, omega_L2, p_L2, omega_H1, p_H1 = compute_solution_errors(
                problem, w, W
            )

            # 3. Compute interpolation errors 
            # --------------------------------------------------------
            domain = W.mesh
            x = ufl.SpatialCoordinate(domain)

            #Define exact solution to compute interpolation errors
            u_exact = problem.u_ex(x, 0.0)
            p_exact = problem.p_ex(x, 0.0) if hasattr(problem, 'p_ex') else None

            #Compute interpolation errors for velocity field
            if u_exact is not None: 
                u_L2_interp, u_H1_interp = (
                    compute_velocity_interpolation_errors(u_exact, W)
                )
            else:
                u_L2_interp = None
                u_H1_interp = None

            # Compute interpolation errors for vorticity and pressure
            V_omega, _ = W.sub(0).collapse()
            V_p, _ = W.sub(1).collapse()

            x = ufl.SpatialCoordinate(W.mesh)

            omega_exact = problem.omega_ex(x, 0.0)

            omega_L2_interp, omega_H1_interp = (
                compute_scalar_interpolation_errors(
                    omega_exact, V_omega
                )
            )

            if p_exact is not None:
                p_L2_interp, p_H1_interp = (
                    compute_scalar_interpolation_errors(
                        p_exact, V_p
                    )
                )
            else:
                p_L2_interp = None
                p_H1_interp = None

            print(f"Interpolation L2 error: {u_L2_interp:.8e}")
            print(f"Interpolation H1 error: {u_H1_interp:.8e}")

            #Store errors
            u_L2_values.append(u_L2)
            u_H1_values.append(u_H1)
            omega_L2_values.append(omega_L2)
            omega_H1_values.append(omega_H1)
            p_L2_values.append(p_L2)
            p_H1_values.append(p_H1)

            #Store interpolation errors
            # Store interpolation errors
            u_L2_interp_values.append(u_L2_interp)
            u_H1_interp_values.append(u_H1_interp)

            omega_L2_interp_values.append(omega_L2_interp)
            omega_H1_interp_values.append(omega_H1_interp)

            p_L2_interp_values.append(p_L2_interp)
            p_H1_interp_values.append(p_H1_interp)
            


            print("len u_L2_interp_values" , len(u_L2_interp_values))
            print("len u_H1_interp_values" , len(u_H1_interp_values))
            print("len omega_L2_interp_values" , len(omega_L2_interp_values))
            print("len p_L2_interp_values" , len(p_L2_interp_values))

            #Calculate kinetic energy
            energy = compute_energy_response(w, W)

            # --------------------------------------------------------
            # Store results
            # --------------------------------------------------------
            ls_values.append(ls_functional)
            energy_values.append(energy)

        print("Maximum_velocities at each N: ", max_velocities_at_each_N)


        print("Energy values at each N: ", energy_values)


        if MPI.COMM_WORLD.rank == 0:

            # ==========================================
            # VELOCITY INTERPOLATION TABLE
            # ==========================================

            print("\nINTERPOLATION ERROR STUDY")
            print("=" * 100)

            header = (
                f"{'N':<10}"
                f"{'L2 Error':<20}"
                f"{'L2 Rate':<15}"
                f"{'H1 Seminorm Error':<25}"
                f"{'H1 Rate':<15}"
            )

            print(header)
            print("-" * 100)

            for i, N in enumerate(N_values):

                if i == 0:
                    interp_L2_rate = "-"
                    interp_H1_rate = "-"
                else:
                    interp_L2_rate = f"{np.log(u_L2_interp_values[i-1] / u_L2_interp_values[i]) / np.log(2):.4f}"
                    interp_H1_rate = f"{np.log(u_H1_interp_values[i-1] / u_H1_interp_values[i]) / np.log(2):.4f}"

                print(
                    f"{N:<10}"
                    f"{u_L2_interp_values[i]:<20.8e}"
                    f"{interp_L2_rate:<15}"
                    f"{u_H1_interp_values[i]:<25.8e}"
                    f"{interp_H1_rate:<15}"
                )

            print("=" * 100)
            print("\nExpected rates: L2 = 3, H1 seminorm = 2")

            # ==========================================
            # VORTICITY AND PRESSURE INTERPOLATION TABLE
            # ==========================================

            print("\nVORTICITY AND PRESSURE INTERPOLATION CONVERGENCE")
            print("=" * 150)

            print(
                f"{'N':<8}"
                f"{'Omega L2':<18}"
                f"{'L2 Rate':<12}"
                f"{'Omega H1':<18}"
                f"{'H1 Rate':<12}"
                f"{'Pressure L2':<18}"
                f"{'L2 Rate':<12}"
                f"{'Pressure H1':<18}"
                f"{'H1 Rate':<12}"
            )

            print("-" * 150)

            for i, N in enumerate(N_values):

                if i == 0:
                    omega_L2_rate = "-"
                    omega_H1_rate = "-"
                    p_L2_rate = "-"
                    p_H1_rate = "-"

                else:
                    omega_L2_rate = np.log(omega_L2_interp_values[i-1] / omega_L2_interp_values[i]) / np.log(2)

                    omega_H1_rate = np.log(
                        omega_H1_interp_values[i-1] / omega_H1_interp_values[i]
                    ) / np.log(2)

                    p_L2_rate = np.log(
                        p_L2_interp_values[i-1] / p_L2_interp_values[i]
                    ) / np.log(2)

                    p_H1_rate = np.log(
                        p_H1_interp_values[i-1] / p_H1_interp_values[i]
                    ) / np.log(2)

                    # Format the rates
                    omega_L2_rate = f"{omega_L2_rate:.4f}"
                    omega_H1_rate = f"{omega_H1_rate:.4f}"
                    p_L2_rate = f"{p_L2_rate:.4f}"
                    p_H1_rate = f"{p_H1_rate:.4f}"

                print(
                    f"{N:<8}"
                    f"{omega_L2_interp_values[i]:<18.8e}"
                    f"{omega_L2_rate:<12}"
                    f"{omega_H1_interp_values[i]:<18.8e}"
                    f"{omega_H1_rate:<12}"
                    f"{p_L2_interp_values[i]:<18.8e}"
                    f"{p_L2_rate:<12}"
                    f"{p_H1_interp_values[i]:<18.8e}"
                    f"{p_H1_rate:<12}"
                )

            print("=" * 150)
            print("Expected rates: P1 L2 = 2, P1 H1 seminorm = 1")
    
            
            plot_method_convergence(
                N_values,
                u_L2_values,
                u_H1_values,
                omega_L2_values,
                omega_H1_values,
                p_L2_values,
                p_H1_values
            )

            plot_interpolation_convergence(
                N_values,
                u_L2_interp_values,
                u_H1_interp_values,
                omega_L2_interp_values,
                omega_H1_interp_values,
                p_L2_interp_values,
                p_H1_interp_values
            )

            #FIGURE OUT IF THIS IS WHERE I'M SUPPOSED TO PUT the call to plot_interpolation_convergence

        #Compute convergence rates
        for i, N in enumerate(N_values):

            if i == 0:
                print(f"{N:<10} {u_L2_interp_values[i]:<20.8e} {'-':<12}")
            else:
                rate = np.log(
                    u_L2_interp_values[i-1] /
                    u_L2_interp_values[i]
                ) / np.log(2)

                print(
                    f"{N:<10} "
                    f"{u_L2_interp_values[i]:<20.8e} "
                    f"{rate:.6f}"
                )

        if MPI.COMM_WORLD.rank == 0:

            l2_table = latex_convergence_table(
                N_values,
                [
                    (r"$\|u\|_{L^2}$",      u_L2_values),
                    (r"$\|\omega\|_{L^2}$", omega_L2_values),
                    (r"$\|p\|_{L^2}$",      p_L2_values),
                ],
                caption=r"LSFEM $L^2$ errors and observed rates for the steady Stokes problem.",
                label="tab:lsfem_L2",
                filename="lsfem_L2_table.tex",
            )

            h1_table = latex_convergence_table(
                N_values,
                [
                    (r"$|u|_{H^1}$",      u_H1_values),
                    (r"$|\omega|_{H^1}$", omega_H1_values),
                    (r"$|p|_{H^1}$",      p_H1_values),
                ],
                caption=r"LSFEM $H^1$-seminorm errors and observed rates for the steady Stokes problem.",
                label="tab:lsfem_H1",
                filename="lsfem_H1_table.tex",
            )

            print(l2_table)
            print()
            print(h1_table)

        # u_L2_rates = convergence_rates(u_L2_values)
        # u_H1_rates = convergence_rates(u_H1_values)
        # omega_rates = convergence_rates(omega_L2_values)
        # p_rates = convergence_rates(p_L2_values)

        # # ------------------------------------------------------------
        # # Print refinement table
        # # ------------------------------------------------------------
        # if MPI.COMM_WORLD.rank == 0:

        #     print("\nREFINEMENT STUDY RESULTS")
        #     print("-" * 230)

        #     header = (
        #         f"{'N':<8}"
        #         f"{'LS Functional':<16}"
        #         f"{'Kinetic Energy':<16}"
        #         f"{'u L2 Error':<16}"
        #         f"{'u L2 Rate':<12}"
        #         f"{'u H1 Error':<16}"
        #         f"{'u H1 Rate':<12}"
        #         f"{'omega L2':<16}"
        #         f"{'omega Rate':<12}"
        #         f"{'p L2':<16}"
        #         f"{'p Rate':<12}"
        #     )

        #     print(header)
        #     print("-" * 170)

        #     for i, N in enumerate(N_values):

        #         if i == 0:
        #             interp_L2_rate = "-"
        #             interp_H1_rate = "-"
        #         else:
        #             interp_L2_rate = (
        #                 np.log(u_L2_interp_values[i-1] / u_L2_interp_values[i])
        #                 / np.log(2)
        #             )

        #             interp_H1_rate = (
        #                 np.log(u_H1_interp_values[i-1] / u_H1_interp_values[i])
        #                 / np.log(2)
        #             )

        #             interp_p_rate = (
        #                 np.log(p_L2_values[i-1] / p_L2_values[i])
        #                 / np.log(2)
        #             )

        #             interp_L2_rate = f"{interp_L2_rate:.4f}"
        #             interp_H1_rate = f"{interp_H1_rate:.4f}"
        #             interp_p_rate = f"{interp_p_rate:.4f}"

        #         print(
        #             f"{N:<8}"
        #             f"{ls_values[i]:<16.6e}"
        #             f"{energy_values[i]:<16.6e}"
        #             f"{u_L2_values[i]:<16.6e}"
        #             f"{u_L2_rates[i] if u_L2_rates[i] is not None else '-':<12}"
        #             f"{u_H1_values[i]:<16.6e}"
        #             f"{u_H1_rates[i] if u_H1_rates[i] is not None else '-':<12}"
        #             f"{omega_L2_values[i]:<16.6e}"
        #             f"{omega_rates[i] if omega_rates[i] is not None else '-':<12}"
        #             f"{p_L2_values[i]:<16.6e}"
        #             f"{p_rates[i] if p_rates[i] is not None else '-':<12}"
        #             f"{u_L2_interp_values[i]:<16.8e}"
        #             f"{interp_L2_rate:<16}"
        #             f"{u_H1_interp_values[i]:<16.8e}"
        #             f"{interp_H1_rate:<16}"
        #         )

        #     print("-" * 170)


        #Plot the least squares functional as a function of mesh size
        plot_ls_functional_convergence(N_values, ls_values)



    # f_multiplier_values = [1,10, 100.0]
    # N=128
    # if test == "energy_response": 

    #     for GAUSSIAN_CENTER in GAUSSIAN_CENTERS:
    #         problem = LSFEMStokesVorticityPressureClass(
    #             mu=mu,
    #             weighted=1,
    #             problem=problem_type,
    #             gaussian_center=GAUSSIAN_CENTER,
    #             gaussian_sigma=GAUSSIAN_SIGMA,
    #             gaussian_amplitude=GAUSSIAN_AMPLITUDE
    #         )


    #     kinetic_energy_values = []
    #     u1_sq_values = []
    #     u2_sq_values = []
    #     for f_multiplier in f_multiplier_values:
    #         print(f"\n{'='*50}")
    #         print(f"Solving steady Stokes problem with f_multiplier={f_multiplier}")
    #         print(f"{'='*50}", flush=True)

    #         w, W, ls_functional = setup_and_solve_stokes_steady(
    #             problem=problem,
    #             N=N,
    #             mu=mu,
    #             degree_omega=degree_omega,
    #             degree_p=degree_p,
    #             degree_u=degree_u,
    #             f_multiplier=f_multiplier
    #         )

    #         #Compute the individual components of the kinetic energy and save their values
    #         I1, I2 = compute_component_energies(w, W)
    #         u1_sq_values.append(I1)
    #         u2_sq_values.append(I2)

    #         #Calculate kinetic energy
    #         energy = compute_energy_response(w, W)

    #         #Store kinetic energy response
    #         kinetic_energy_values.append(energy)

    #         #Store each component of the energy

    f_multiplier_values = [1.0, 10.0, 100.0]
N = 128

if test == "energy_response":

    all_results = {}

    if problem_type == "constant_gaussian":
        centers_to_test = GAUSSIAN_CENTERS

    elif problem_type == "two_constant_gaussians":
        centers_to_test = [None]

    else:
        raise ValueError(
            f"Energy response not configured for {problem_type}"
        )

    for GAUSSIAN_CENTER in centers_to_test:

            problem = LSFEMStokesVorticityPressureClass(
            mu=mu,
            weighted=1,
            problem=problem_type,
            gaussian_center=(
                GAUSSIAN_CENTER
                if GAUSSIAN_CENTER is not None
                else (0.5, 0.5)
            ),
            gaussian_sigma=GAUSSIAN_SIGMA,
            gaussian_amplitude=GAUSSIAN_AMPLITUDE
        )

            kinetic_energy_values = []
            u1_sq_values = []
            u2_sq_values = []

            for f_multiplier in f_multiplier_values:

                print(f"\n{'='*50}")
                print(f"Gaussian center: {GAUSSIAN_CENTER}")
                print(f"Forcing multiplier: {f_multiplier}")
                print(f"{'='*50}", flush=True)

                w, W, ls_functional = setup_and_solve_stokes_steady(
                    problem=problem,
                    N=N,
                    mu=mu,
                    degree_omega=degree_omega,
                    degree_p=degree_p,
                    degree_u=degree_u,
                    f_multiplier=f_multiplier
                )

                I1, I2 = compute_component_energies(w, W)
                energy = compute_energy_response(w, W)

                u1_sq_values.append(I1)
                u2_sq_values.append(I2)
                kinetic_energy_values.append(energy)

            all_results[GAUSSIAN_CENTER] = {
                "multipliers": f_multiplier_values.copy(),
                "u1_sq": u1_sq_values.copy(),
                "u2_sq": u2_sq_values.copy(),
                "kinetic_energy": kinetic_energy_values.copy()
            }


        # # Print summary table
        # if MPI.COMM_WORLD.rank == 0:
        #     print("\n" + "="*55)
        #     print("FREQUENCY RESPONSE SUMMARY")
        #     print("="*55)
        #     print(f"{'f_multiplier':<20}{'Kinetic Energy':<25}")
        #     print("-"*45)

        #     for f_multiplier, energy in zip(f_multiplier_values, kinetic_energy_values):
        #         print(f"{f_multiplier:<20.1f}{energy:<25.12e}")

        #     print("="*55)

            
# if test == "energy_response" and MPI.COMM_WORLD.rank == 0:

#     # Only show FD references for the appropriate problem
#     show_reference = False

#     print("\n" + "=" * 100)
#     print("FREQUENCY RESPONSE SUMMARY")
#     print("=" * 100)

#     header = (
#         f"{'f_multiplier':<15}"
#         f"{'Kinetic Energy':<20}"
#         f"{'int u1^2':<14}"
#         f"{'int u2^2':<14}"
#     )

#     if show_reference:
#         ref1, ref2 = 5.73e-7, 1.62e-7

#         header += (
#             f"{'ref u1^2':<14}"
#             f"{'ref u2^2':<14}"
#             f"{'rel err u1':<12}"
#             f"{'rel err u2':<12}"
#         )

#     print(header)
#     print("-" * 100)

#     for fm, energy, I1, I2 in zip(
#         f_multiplier_values,
#         kinetic_energy_values,
#         u1_sq_values,
#         u2_sq_values
#     ):

#         row = (
#             f"{fm:<15.1f}"
#             f"{energy:<24.12e}"
#             f"{I1:<14.4e}"
#             f"{I2:<14.4e}"
#         )

#         if show_reference:
#             r1, r2 = ref1 * fm**2, ref2 * fm**2

#             row += (
#                 f"{r1:<14.4e}"
#                 f"{r2:<14.4e}"
#                 f"{abs(I1 - r1) / r1:<12.2e}"
#                 f"{abs(I2 - r2) / r2:<12.2e}"
#             )

#         print(row)

#     print("=" * 100)

if test == "energy_response" and MPI.COMM_WORLD.rank == 0:

    # Only show FD references for the appropriate problem
    show_reference = False

    print("\n" + "=" * 100)
    print("FREQUENCY RESPONSE SUMMARY")

    #Write a test for the steady energy response with two forcing locations, 
    # one at (0.25, 0.25) and one at (0.75, 0.75)
    if test == "energy_response_two_forcing_locations":

        assert problem.problem == "two_constant_gaussians", "Problem must be 'two_constant_gaussians' for this test."

        kinetic_energy_values = []
        u1_sq_values = []
        u2_sq_values = []
        for f_multiplier in f_multiplier_values:
            print(f"\n{'='*50}")
            print(f"Solving steady Stokes problem with f_multiplier={f_multiplier}")
            print(f"{'='*50}", flush=True)

            w, W, ls_functional = setup_and_solve_stokes_steady(
                problem=problem,
                N=N,
                mu=mu,
                degree_omega=degree_omega,
                degree_p=degree_p,
                degree_u=degree_u,
                f_multiplier=f_multiplier
            )

            #Compute the individual components of the kinetic energy and save their values
            I1, I2 = compute_component_energies(w, W)
            u1_sq_values.append(I1)
            u2_sq_values.append(I2)

            #Calculate kinetic energy
            energy = compute_energy_response(w, W)

            #Store kinetic energy response
            kinetic_energy_values.append(energy)

        #Create a table that saves the kinetic energy and the individual components of the kinetic energy for each f_multiplier
        if MPI.COMM_WORLD.rank == 0:
            print("\n" + "="*100)
            print("FREQUENCY RESPONSE SUMMARY")
            print("="*100)
            print(f"{'f_multiplier':<15}{'Kinetic Energy':<20}{'int u1^2':<14}{'int u2^2':<14}")
            print("-" * 100)

            for fm, energy, I1, I2 in zip(
                f_multiplier_values, kinetic_energy_values, u1_sq_values, u2_sq_values
            ):
                print(f"{fm:<15.1f}{energy:<20.6e}{I1:<14.4e}{I2:<14.4e}")

            print("=" * 100)


if test == "check_maximum_velocity":

    GAUSSIAN_CENTER = (0.5, 0.5)

    problem = LSFEMStokesVorticityPressureClass(
        mu=mu,
        weighted=1,
        problem=problem_type,
        gaussian_center=GAUSSIAN_CENTER,
        gaussian_sigma=GAUSSIAN_SIGMA,
        gaussian_amplitude=GAUSSIAN_AMPLITUDE
    )

    N_values = [16, 32, 64, 128]
    u_max_values = []

    for N in N_values: 
            
        print(f"\n{'='*50}")
        print(f"Solving steady Stokes problem with N={N}")
        print(f"{'='*50}", flush=True)

        w, W, ls_functional = setup_and_solve_stokes_steady(
            problem=problem,
            N=N,
            mu=mu,
            degree_omega=degree_omega,
            degree_p=degree_p,
            degree_u=degree_u
        )

        # Extract velocity field
        u_h = w.sub(2).collapse()

        # Compute maximum velocity magnitude at velocity DOFs
        u_values = u_h.x.array.reshape((-1, 2))
        u_magnitudes = np.linalg.norm(u_values, axis=1)

        u_max_local = np.max(u_magnitudes)
        u_max = MPI.COMM_WORLD.allreduce(u_max_local, op=MPI.MAX)

        u_max_values.append(u_max)
        print(f"N = {N}, Maximum velocity = {u_max:.8e}", flush=True)

        # Print maximum velocity convergence
        print("\nMaximum velocity convergence:")
        print("-" * 45)

        for N, u_max in zip(N_values, u_max_values):
            print(f"N = {N:<5} u_max = {u_max:.8e}")

        # Use the finest mesh as the reference
        u_max_reference = u_max_values[-1]

        # Compute the forcing normalization factor
        A = 1.0 / u_max_reference

        print("\nNormalization results:")
        print(f"Reference maximum velocity = {u_max_reference:.8e}")
        print(f"Required forcing multiplier = {A:.8e}")
        

    



    
#     def interpolate_residual(expr, mesh, shape=()):
#         from dolfinx import fem

#         V = fem.functionspace(mesh, ("DG", 0, shape))

#         # Compatibility with DOLFINx versions that expose
#         # interpolation_points as either a property or method.
#         points = V.element.interpolation_points
#         if callable(points):
#             points = points()

#         expr_compiled = fem.Expression(
#             expr,
#             points,
#             jit_options={"timeout": 300}
#         )

#         residual = fem.Function(V)
#         residual.interpolate(expr_compiled)

#         return residual
    
#     residual_exprs = evaluate_steady_residuals(
#         problem, mu, W, w
#     )

#     mesh = W.mesh

#     residual_fields = {}

#     for name, expr in residual_exprs.items():
#         shape = (2,) if name == "R_mom" else ()

#         residual_fields[name] = interpolate_residual(
#             expr, mesh, shape
#         )

# import numpy as np
# import matplotlib.pyplot as plt
# import ufl
# from dolfinx import fem



# def plot_steady_residuals(problem, mu, W, w):
#     omega, p, u = ufl.split(w)

#     mesh = W.mesh
#     x = ufl.SpatialCoordinate(mesh)

#     R_mom = (
#         mu * ufl.as_vector((omega.dx(1), -omega.dx(0)))
#         + ufl.grad(p)
#         - problem.source_f1(x, 0)
#     )

#     R_div = ufl.div(u)
#     R_curl = ufl.curl(u) - omega

#     residuals = {
#         "Momentum residual": ufl.sqrt(ufl.inner(R_mom, R_mom)),
#         "Momentum x": R_mom[0],
#         "Momentum y": R_mom[1],
#         "Divergence residual": R_div,
#         "Curl residual": R_curl,
#     }

#     V = fem.functionspace(mesh, ("DG", 0))

#     points = V.element.interpolation_points
#     if callable(points):
#         points = points()

#     # Evaluate each residual at DG0 interpolation points
#     fields = {}

#     for name, expr in residuals.items():
#         expression = fem.Expression(expr, points)
#         field = fem.Function(V)
#         field.interpolate(expression)
#         fields[name] = field.x.array.copy()

#     # Get cell centroids for plotting
#     tdim = mesh.topology.dim
#     mesh.topology.create_connectivity(tdim, 0)

#     cell_centers = mesh.geometry.x[
#         mesh.geometry.dofmap
#     ].mean(axis=1)

#     # Plot
#     fig, axes = plt.subplots(2, 3, figsize=(15, 9))
#     axes = axes.flatten()

#     for ax, (name, values) in zip(axes, fields.items()):
#         plot = ax.tripcolor(
#             cell_centers[:, 0],
#             cell_centers[:, 1],
#             values,
#             shading="gouraud",
#             cmap="viridis"
#         )

#         ax.set_title(name)
#         ax.set_aspect("equal")
#         fig.colorbar(plot, ax=ax)

#     axes[-1].axis("off")

#     plt.tight_layout()
#     plt.savefig("steady_residuals.png")
    

#     return fields

# ============================================================
# GENERATE LATEX TABLES FOR STEADY ENERGY RESPONSE
# ============================================================

if (
    __name__ == "__main__"
    and test == "energy_response"
    and MPI.COMM_WORLD.rank == 0
):

        for center, results in all_results.items():

            if problem_type == "constant_gaussian":

                xc, yc = center

                center_label = f"{xc:g}_{yc:g}".replace(".", "p")

                forcing_description = (
                    rf"with forcing term "
                    rf"$\mathbf{{f}}=c[G(x,y,{xc:g},{yc:g}),0]^T$."
                )

                show_reference = center == (0.5, 0.5)

            elif problem_type == "two_constant_gaussians":

                center_label = "two_constant_gaussians"

                forcing_description = (
                    r"with two constant Gaussian forcing terms "
                    r"centered at $(0.25,0.25)$ and $(0.75,0.75)$, "
                    r"scaled by a factor of $c$."
                )

                show_reference = False

            ref1 = 5.73e-7
            ref2 = 1.62e-7

            lines = [
                r"\begin{table}[ht]",
                r"    \centering",
                r"    \caption{Kinetic energy response of the steady Stokes equations",
                "    " + forcing_description,
                r"    Velocity-vorticity-pressure formulation of LSFEM",
                rf"    on a ${N}\times{N}$ mesh.",
                rf"    $\mu={mu:g}$ and $\sigma={GAUSSIAN_SIGMA:g}$.}}",
                rf"    \label{{tab:energy_response_to_scaling_f_steady_{center_label}}}",
            ]

        if show_reference:
            lines.extend([
                r"    \begin{tabular}{cccccc}",
                r"        \hline",
                r"        $c$ &",
                r"        $\int_\Omega u_1^2\,dx$ &",
                r"        $\int_\Omega u_2^2\,dx$ &",
                r"        Kinetic Energy &",
                r"        $\int_\Omega u_1^2\,dx$ (FD Reference) &",
                r"        $\int_\Omega u_2^2\,dx$ (FD Reference) \\",
                r"        \hline",
            ])
        else:
            lines.extend([
                r"    \begin{tabular}{cccc}",
                r"        \hline",
                r"        $c$ &",
                r"        $\int_\Omega u_1^2\,dx$ &",
                r"        $\int_\Omega u_2^2\,dx$ &",
                r"        Kinetic Energy \\",
                r"        \hline",
            ])

        for c, I1, I2, E in zip(
            results["multipliers"],
            results["u1_sq"],
            results["u2_sq"],
            results["kinetic_energy"]
        ):

            row = (
                f"        {c:g} & "
                f"{I1:.10e} & "
                f"{I2:.10e} & "
                f"{E:.10e}"
            )

            if show_reference:
                row += (
                    f" & {ref1 * c**2:.4e}"
                    f" & {ref2 * c**2:.4e}"
                )

            lines.append(row + r" \\")

        lines.extend([
            r"        \hline",
            r"    \end{tabular}",
            r"\end{table}",
        ])

        latex_table = "\n".join(lines)

        # Print complete LaTeX table
        print(f"\nLATEX TABLE FOR {center_label}\n")
        print(latex_table)

        # Save LaTeX table
        filename = f"lsfem_steady_energy_response_{center_label}.tex"

        with open(filename, "w") as file:
            file.write(latex_table + "\n")

        print(f"\nTable saved to {filename}")

# ============================================================
# GENERATE MAXIMUM VELOCITY LATEX TABLE
# ============================================================

if (
    __name__ == "__main__"
    and test == "check_maximum_velocity"
    and MPI.COMM_WORLD.rank == 0
):

    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \caption{Maximum velocity magnitude for the steady Stokes LSFEM solution",
        r"    with a Gaussian forcing term centered at $(\frac{1}{2},\frac{1}{2})$",
        rf"    with $\mu={mu:g}$ and $\sigma={GAUSSIAN_SIGMA:g}$ under",
        r"    successive mesh refinements.}",
        r"    \label{tab:stokes_gaussian_forcing_max_u}",
        r"    \begin{tabular}{cc}",
        r"        \toprule",
        r"        $N$ & $\max |\mathbf{u}_h|$ \\",
        r"        \midrule",
    ]

    for N, u_max in zip(N_values, u_max_values):

        mantissa, exponent = f"{u_max:.8e}".split("e")

        lines.append(
            rf"        {N} & ${mantissa} \times 10^{{{int(exponent)}}}$"
            + r" \\"
        )

    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ])

    latex_table = "\n".join(lines)

    print("\nMAXIMUM VELOCITY LATEX TABLE:\n")
    print(latex_table)

    filename = "lsfem_gaussian_max_velocity.tex"

    with open(filename, "w") as file:
        file.write(latex_table + "\n")

    print(f"\nTable saved to {filename}")

# fields = plot_steady_residuals(problem, mu, W, w)
# print("Done")


    # import numpy as np
    # from mpi4py import MPI
    # from dolfinx import mesh, fem
    # import basix

    # #Define a list that stores the least squares functional values so I can plot them against the mesh size
    # #I want to see if refining the mesh gives lower errors to try to understand why the energy is so low for the steady case


    # # ------------------------------------------------------------
    # # Problem parameters
    # # ------------------------------------------------------------
    # N_values = [8, 16, 32, 64, 128]
    # mu = 1.0

    # degree_omega = 1
    # degree_p = 1
    # degree_u = 2

    # problem = LSFEMStokesVorticityPressureClass(
    # mu=mu,
    # weighted=0,
    # problem="constant_gaussian")

    # # ------------------------------------------------------------
    # # Create mesh
    # # ------------------------------------------------------------
    # for N in N_values:

    #     # ------------------------------------------------------------
    #     # Construct mixed finite-element space
    #     # ------------------------------------------------------------
    #     cell = domain.basix_cell()

    #     element_omega = basix.ufl.element(
    #         "Lagrange", cell, degree_omega
    #     )

    #     element_p = basix.ufl.element(
    #         "Lagrange", cell, degree_p
    #     )

    #     element_u = basix.ufl.element(
    #         "Lagrange", cell, degree_u, shape=(2,)
    #     )

    #     mixed_element = basix.ufl.mixed_element(
    #         [element_omega, element_p, element_u]
    #     )

    #     W = fem.functionspace(domain, mixed_element)

    #     # ------------------------------------------------------------
    #     # Solve steady Stokes problem
    #     # ------------------------------------------------------------
    #     print(problem)
    #     print(f"Problem type: {type(problem).__name__}")
    #     print(f"Problem: {problem.problem}")
    #     print(f"Weighted: {problem.weighted}")

    #     w, W, ls_functional = setup_and_solve_stokes_steady(
    #         problem=problem,
    #         W=W,
    #         N=N,
    #         mu=mu
    #     )

    #     # ------------------------------------------------------------
    #     # Calculate kinetic energy
    #     # ------------------------------------------------------------
    #     import ufl

    #     dx = ufl.Measure("dx", domain=domain)

    #     u = w.sub(2)

    #     energy_local = fem.assemble_scalar(
    #         fem.form(0.5 * ufl.inner(u, u) * dx)
    #     )

    #     energy = MPI.COMM_WORLD.allreduce(
    #         energy_local,
    #         op=MPI.SUM
    #     )

    #     if MPI.COMM_WORLD.rank == 0:
    #         print(f"Steady-state kinetic energy: {energy:.12e}")
    #         print("ls_functional:", ls_functional)


# Compute normalization factor using the finest mesh
if test == "check_maximum_velocity":

    # Compute normalization factor using the finest mesh
    A = float(1.0 / u_max_values[-1])

    # Independently solve the normalized problem on each mesh
    normalized_u_max_values = []


    for N in N_values:

        print(f"\n{'='*50}")
        print(f"Solving normalized Stokes problem with N={N}")
        print(f"Forcing multiplier A={A:.12e}")
        print(f"{'='*50}", flush=True)

        w, W, ls_functional = setup_and_solve_stokes_steady(
            problem=problem,
            N=N,
            mu=mu,
            degree_omega=degree_omega,
            degree_p=degree_p,
            degree_u=degree_u,
            f_multiplier=A
        )

        # Extract the newly computed velocity field
        u_h = w.sub(2).collapse()

        # Compute maximum velocity magnitude at velocity nodes
        u_values = u_h.x.array.reshape((-1, 2))
        u_magnitudes = np.linalg.norm(u_values, axis=1)

        u_max_local = np.max(u_magnitudes)

        u_max = MPI.COMM_WORLD.allreduce(
            u_max_local,
            op=MPI.MAX
        )

        normalized_u_max_values.append(u_max)

        print(
            f"N = {N}, Normalized maximum velocity = {u_max:.12e}",
            flush=True
        )

# ============================================================
# GENERATE RESCALED MAXIMUM VELOCITY LATEX TABLE
# ============================================================

if test == "check_maximum_velocity" and MPI.COMM_WORLD.rank == 0:

    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \caption{Maximum velocity magnitude of the steady LSFEM",
        r"    solution under successive mesh refinement with normalized",
        r"    Gaussian forcing centered at $(0.5,0.5)$.",
        r"    The forcing is scaled by a fixed normalization factor",
        rf"    $A\approx{A:.4f}$, computed on the $N={N_values[-1]}$ mesh.",
        rf"    $\mu={mu:g}$ and $\sigma={GAUSSIAN_SIGMA:g}$.}}",
        r"    \label{tab:rescaled_max_velocities_gaussian_forcing}",
        r"    \begin{tabular}{cc}",
        r"        \toprule",
        r"        $N$ & $\max |\mathbf{u}_h|$ \\",
        r"        \midrule",
    ]

    for N, u_max in zip(N_values, normalized_u_max_values):

        if N == N_values[-1]:
            value_latex = f"${u_max:.8f}$"
        else:
            mantissa, exponent = f"{u_max:.8e}".split("e")

            value_latex = (
                rf"${mantissa}\times10^{{{int(exponent)}}}$"
            )

        lines.append(
            f"        {N} & {value_latex}" + r" \\"
        )

    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ])

    latex_table = "\n".join(lines)

    print("\nRESCALED MAXIMUM VELOCITY LATEX TABLE:\n")
    print(latex_table, flush=True)

    filename = "lsfem_gaussian_normalized_max_velocity.tex"

    with open(filename, "w") as file:
        file.write(latex_table + "\n")

    print(f"\nTable saved to {filename}", flush=True)

# ============================================================
# NORMALIZED GAUSSIAN STEADY KINETIC ENERGY TABLE
# ============================================================

if __name__ == "__main__" and test == "ls_functional_convergence":

    N_values = [8, 16, 32, 64, 128]
    ls_values = []
    energy_values = []

    for N in N_values:

        print(f"\nSolving steady Stokes problem with N={N}")

        w, W, ls_functional = setup_and_solve_stokes_steady(
            problem=problem,
            N=N,
            mu=mu,
            degree_omega=degree_omega,
            degree_p=degree_p,
            degree_u=degree_u
        )

        # Compute kinetic energy
        energy = compute_energy_response(w, W)

        # Store results
        ls_values.append(ls_functional)
        energy_values.append(energy)

    if MPI.COMM_WORLD.rank == 0:

        print("\nLeast-squares functional convergence:")
        print(f"{'N':>8} {'LS Functional':>20} {'Kinetic Energy':>20}")
        print("-" * 50)

        for N, ls, energy in zip(N_values, ls_values, energy_values):
            print(f"{N:>8} {ls:>20.12e} {energy:>20.12e}")

        plot_ls_functional_convergence(N_values, ls_values)

if __name__ == "__main__" and test == "check_maximum_velocity":

    N = 128

    centers = [
        (0.5, 0.5),
        (0.25, 0.25),
        (0.75, 0.75)
    ]

    normalized_energy_results = []

    for center in centers:

        print(f"\n{'='*60}")
        print(f"Normalized Gaussian energy test: {center}")
        print(f"{'='*60}", flush=True)

        problem = LSFEMStokesVorticityPressureClass(
            mu=mu,
            weighted=1,
            problem=problem_type,
            gaussian_center=center,
            gaussian_sigma=GAUSSIAN_SIGMA,
            gaussian_amplitude=GAUSSIAN_AMPLITUDE
        )

        # ----------------------------------------------------
        # Step 1: Solve with unit forcing
        # ----------------------------------------------------

        w, W, ls_functional = setup_and_solve_stokes_steady(
            problem=problem,
            N=N,
            mu=mu,
            degree_omega=degree_omega,
            degree_p=degree_p,
            degree_u=degree_u,
            f_multiplier=1.0
        )

        u_h = w.sub(2).collapse()

        u_values = u_h.x.array.reshape((-1, 2))
        u_magnitudes = np.linalg.norm(u_values, axis=1)

        u_max_local = np.max(u_magnitudes)

        u_max = MPI.COMM_WORLD.allreduce(
            u_max_local,
            op=MPI.MAX
        )

        # Compute normalization factor
        A_center = float(1.0 / u_max)

        print(f"Original maximum velocity: {u_max:.12e}")
        print(f"Normalization factor: {A_center:.12e}")

        # ----------------------------------------------------
        # Step 2: Independently solve with normalized forcing
        # ----------------------------------------------------

        w_normalized, W_normalized, ls_functional = (
            setup_and_solve_stokes_steady(
                problem=problem,
                N=N,
                mu=mu,
                degree_omega=degree_omega,
                degree_p=degree_p,
                degree_u=degree_u,
                f_multiplier=A_center
            )
        )

        # ----------------------------------------------------
        # Step 3: Compute kinetic energy and component integrals
        # ----------------------------------------------------

        E_s = compute_energy_response(
            w_normalized, W_normalized
        )

        I1, I2 = compute_component_energies(
            w_normalized, W_normalized
        )

        normalized_energy_results.append(
            (center, A_center, E_s, I1, I2)
        )

        print(f"Gaussian center: {center}")
        print(f"A = {A_center:.12e}")
        print(f"Kinetic energy = {E_s:.12e}")
        print(f"Integral of u1^2 = {I1:.12e}")
        print(f"Integral of u2^2 = {I2:.12e}")

    # ========================================================
    # Step 4: Generate LaTeX table
    # ========================================================

    if MPI.COMM_WORLD.rank == 0:

        def latex_scientific(value, decimals=8):

            mantissa, exponent = (
                f"{value:.{decimals}e}".split("e")
            )

            return (
                rf"${mantissa}\times10^{{{int(exponent)}}}$"
            )

        lines = [
            r"\begin{table}[htbp]",
            r"    \centering",
            r"    \caption{Steady kinetic energy and velocity component integrals",
            r"    for the normalized Gaussian forcing for the LSFEM solution",
            rf"    with $N={N}$. $\mu={mu:g},\sigma={GAUSSIAN_SIGMA:g}$.}}",
            r"    \label{tab:normalized_steady_kinetic_energies_N_128_gaussian}",
            r"    \begin{tabular}{ccccc}",
            r"        \toprule",
            r"        Gaussian center",
            r"        & $A$",
            r"        & $E_s$",
            r"        & $\int_\Omega u_1^2\,dx$",
            r"        & $\int_\Omega u_2^2\,dx$ \\",
            r"        \midrule",
        ]

        for center, A_center, E_s, I1, I2 in normalized_energy_results:

            xc, yc = center

            lines.append(
                f"        $({xc:g},{yc:g})$"
                f" & ${A_center:.4f}$"
                f" & {latex_scientific(E_s)}"
                f" & {latex_scientific(I1)}"
                f" & {latex_scientific(I2)}"
                + r" \\"
            )

        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"\end{table}",
        ])

        latex_table = "\n".join(lines)

        print("\nNORMALIZED STEADY KINETIC ENERGY TABLE:\n")
        print(latex_table, flush=True)

        filename = "lsfem_normalized_steady_kinetic_energies.tex"

        with open(filename, "w") as file:
            file.write(latex_table + "\n")

        print(f"\nTable saved to {filename}", flush=True)

print("ALL COMPUTATIONS DONE", flush=True)