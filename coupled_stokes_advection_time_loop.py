"""
Forward solver for the coupled Stokes-advection problem.

The time-dependent Stokes problem is solved using a modal
expansion of the streamfunction in a Fourier sine basis.
The velocity field is reconstructed from the derivatives
of the streamfunction and interpolated into a vector-valued
P2 finite element space.

The passive scalar advection equation is discretized using
P1 finite elements, backward Euler time stepping, and
streamline upwind Petrov-Galerkin (SUPG) stabilization.

The forcing can be applied at a fixed center or along a
time-dependent square trajectory. The forcing can also
be switched off at a prescribed time.

The following quantities are monitored throughout the simulation:

    1. Euclidean norm of the streamfunction coefficients.
    2. Magnitude of the (2,1) streamfunction mode.
    3. Total scalar mass.
    4. Squared L2 norm of the scalar.
    5. Mix norm computed through an elliptic Riesz problem.

These diagnostics are used to assess the behavior of the
forward solver and the effectiveness of the induced mixing.
"""
    
import numpy as np
from dolfinx import fem, mesh, geometry

from galerkin_advection_solver import advection_solver
from modal_stokes import eigenvalues, project_all_modes, step_modal
import basix
from mpi4py import MPI
import ufl
import dolfinx.fem.petsc
from petsc4py import PETSc
import matplotlib.pyplot as plt

# Select refinement experiment:
# "modal", "mesh", "temporal", or "all"
EXPERIMENT = "all"

# Default spatial discretization parameters
N_MESH = 64
M_MODES = 16
N_MODES = 16

# Default temporal discretization parameters
T_INIT = 0.0
T_FINAL = 12.0
T_ON = 6.0
DT = 0.1

# Refinement parameters
MODE_RESOLUTIONS = [4, 8, 16, 32]
MESH_RESOLUTIONS = [16, 32, 64, 128]
TIME_STEPS = [0.1, 0.05, 0.025, 0.0125]


# Physical and forcing parameters
mu = 0.02  # Kinematic viscosity
length = 0.12  # Spatial size parameter of the actuator
nq = 80  # Quadrature resolution for modal forcing projection

# Select between stationary and moving actuator configurations
# True: actuator remains centered at (0.5, 0.5)
# False: actuator follows the prescribed square trajectory
centered_forcing = False

# Identifier used when saving diagnostic plots
centered_forcing_flag = "centered" if centered_forcing else "square"

# # Compute the number of time steps and verify that the
# # simulation interval is an integer multiple of DT.
# nsteps = int(round((T_FINAL - T_INIT) / DT))
# if not np.isclose(nsteps * DT, T_FINAL - T_INIT):
#     raise ValueError("(T_FINAL - T_INIT) must be an integer multiple of DT")

# #Construct a uniform triangular mesh of the unit square
# domain = mesh.create_unit_square(MPI.COMM_WORLD, N_MESH, N_MESH, mesh.CellType.triangle)

# #Using continuous P1 elements for scalar and continuous vector valued P2 for the velocity
# scalar_elem = basix.ufl.element("Lagrange", domain.basix_cell(), 1)
# vec_elem = basix.ufl.element("Lagrange", domain.basix_cell(), 2, shape=(domain.geometry.dim,))

# Vtheta = fem.functionspace(domain, scalar_elem)
# Vvel = fem.functionspace(domain, vec_elem)


# #Extract components of the velocity space
# #Their degree of freedom coordinates are used to evaluate the modal streamfunction derivatives
# V1, _ = Vvel.sub(0).collapse()
# V2, _ = Vvel.sub(1).collapse()
# coords1 = V1.tabulate_dof_coordinates()
# coords2 = V2.tabulate_dof_coordinates()

def create_supg_step(domain, Vtheta, velocity, theta_prev, dt):
    """
    Construct a backward Euler time step for the passive
    scalar advection equation using SUPG stabilization.

    The returned function advances the scalar by one time
    step using the current velocity field and the scalar
    solution from the previous time step.

    The variational forms and PETSc objects are constructed
    once and reused throughout the time-stepping loop.
    """
    
    """Build one Backward-Euler SUPG scalar step bound to `velocity` and `theta_prev`."""
    u_trial = ufl.TrialFunction(Vtheta)
    v_test = ufl.TestFunction(Vtheta)

    #Define the element diameter and local velocity magnitude
    #The small regualarization term 1e-16 is added to avoid division by zero in regions of zero velocity
    h = ufl.CellDiameter(domain)
    v_norm = ufl.sqrt(ufl.dot(velocity, velocity) + 1e-16)
    
    #Define the SUPG stabilization parameter tau
    tau = 1.0 / ufl.sqrt(
    (2.0 / dt)**2 + (2.0 * v_norm / h)**2
)

    #Adding SUPG stabilization in the streamline direction to stabilize
    w_test = v_test + tau * ufl.dot(velocity, ufl.grad(v_test))

    #Bilinear and linear forms for the backward Euler SUPG discretization
    a_form = fem.form(
        (u_trial / dt + ufl.dot(velocity, ufl.grad(u_trial))) * w_test * ufl.dx
    )
    L_form = fem.form((theta_prev / dt) * w_test * ufl.dx)

    #Define the stiffness matrix and load vector for the linear system
    A = fem.petsc.create_matrix(a_form)
    b = fem.petsc.create_vector(Vtheta)

    #Set up a direct solver for the linear system
    solver = PETSc.KSP().create(domain.comm)
    solver.setOperators(A)
    solver.setType(PETSc.KSP.Type.PREONLY)
    solver.getPC().setType(PETSc.PC.Type.LU)

    def step_once(theta_out):
        theta_prev.x.scatter_forward()

        A.zeroEntries()
        fem.petsc.assemble_matrix(A, a_form, bcs=[])
        A.assemble()

        with b.localForm() as b_loc:
            b_loc.set(0.0)
        fem.petsc.assemble_vector(b, L_form)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        
        solver.solve(b, theta_out.x.petsc_vec)
        theta_out.x.scatter_forward()

    return step_once

def sync_velocity_from_psi_hat(psi_hat, velocity, V1, V2, coords1, coords2):
    m_idx = np.arange(1, psi_hat.shape[0] + 1, dtype=float)[:, None, None]  # (M, 1, 1)
    n_idx = np.arange(1, psi_hat.shape[1] + 1, dtype=float)[None, :, None]  # (1, N, 1)
    coeff = 2.0 * psi_hat[:, :, None]                                              # (M, N, 1)

    x1_a = coords1[:, 0][None, None, :]
    x2_a = coords1[:, 1][None, None, :]
    v1_vals = -np.sum(
        coeff * (n_idx * np.pi) * np.sin(m_idx * np.pi * x1_a) * np.cos(n_idx * np.pi * x2_a),
        axis=(0, 1),
    )

    x1_b = coords2[:, 0][None, None, :]
    x2_b = coords2[:, 1][None, None, :]
    v2_vals = np.sum(
        coeff * (m_idx * np.pi) * np.cos(m_idx * np.pi * x1_b) * np.sin(n_idx * np.pi * x2_b),
        axis=(0, 1),
    )

    # Assign into sub-functions and copy back into parent vector P2 function
    u1_tmp = fem.Function(V1)
    u2_tmp = fem.Function(V2)
    u1_tmp.x.array[:len(v1_vals)] = v1_vals
    u2_tmp.x.array[:len(v2_vals)] = v2_vals
    u1_tmp.x.scatter_forward()
    u2_tmp.x.scatter_forward()

    velocity.x.array[:] = 0.0
    
    # Construct velocity in Vvel from psi_hat using derivatives of the streamfunction sine basis
    velocity.sub(0).interpolate(u1_tmp)
    velocity.sub(1).interpolate(u2_tmp)
    velocity.x.scatter_forward()


# psi_hat = np.zeros((M_MODES, N_MODES), dtype=float)
# eigvals = eigenvalues(M_MODES, N_MODES)

def run_simulation(M_MODES, N_MODES, N_MESH, DT):

    """
    Run the coupled Stokes-advection simulation with 
    specified modal and mesh resolutions, and time step size.
    """

    #Compute number of time steps
    nsteps = int(round((T_FINAL - T_INIT) / DT))

    if not np.isclose(nsteps * DT, T_FINAL - T_INIT):
        raise ValueError("(T_FINAL - T_INIT) must be an integer multiple of DT")
    
    #Ensure forcing removal occurs at a time-grid point
    if T_ON is not None:
        switch_step = (T_ON - T_INIT) / DT

        if not np.isclose(switch_step, round(switch_step)):
            raise ValueError(
                "T_ON must coincide with a time-grid point"
            )
    
    #Construct triangular mesh
    domain = mesh.create_unit_square(MPI.COMM_WORLD, N_MESH, N_MESH, mesh.CellType.triangle)

    #Define scalar P1 and vector P2 finite element spaces
    scalar_elem = basix.ufl.element("Lagrange", domain.basix_cell(), 1)
    vec_elem = basix.ufl.element("Lagrange", domain.basix_cell(), 2, shape=(domain.geometry.dim,))  

    Vtheta = fem.functionspace(domain, scalar_elem)
    Vvel = fem.functionspace(domain, vec_elem)

    #Extract velocity component spaces and coordinates
    V1, _ = Vvel.sub(0).collapse()
    V2, _ = Vvel.sub(1).collapse()

    coords1 = V1.tabulate_dof_coordinates()
    coords2 = V2.tabulate_dof_coordinates()

    #Initialize modal Stokes solver
    psi_hat = np.zeros((M_MODES, N_MODES), dtype=float)
    eigvals = eigenvalues(M_MODES, N_MODES)

    # Optional: precompute once if forcing at a fixed center like (0.5, 0.5)
    chi_centered = project_all_modes(0.0, M_MODES, N_MODES, length=length, nq=nq, pt=(0.5, 0.5))



    velocity = fem.Function(Vvel, name="velocity")
    velocity.x.array[:] = 0.0
    velocity.x.scatter_forward()


    #Define theta_0
    theta = fem.Function(Vtheta, name="theta")
    theta.interpolate(
        lambda x: np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]) - 4.0 / (np.pi**2)
    )
    theta.x.scatter_forward()

    theta_prev = fem.Function(Vtheta, name="theta_prev")
    theta_prev.x.array[:] = theta.x.array
    theta_prev.x.scatter_forward()

    step_supg = create_supg_step(domain, Vtheta, velocity, theta_prev, DT)


    # Scalar diagnostics forms
    mass_form = fem.form(theta * ufl.dx)
    l2_sq_form = fem.form(theta**2 * ufl.dx)

    #Compute scalar mass at t=0
    initial_mass = domain.comm.allreduce(
        fem.assemble_scalar(mass_form), 
        op=MPI.SUM
    )

    # Mix-norm Riesz solver: (I - Delta) eta = theta in Omega, dn(eta) = 0 on dOmega
    eta_trial = ufl.TrialFunction(Vtheta)
    eta_test = ufl.TestFunction(Vtheta)

    a_riesz = fem.form(
        (ufl.dot(ufl.grad(eta_trial), ufl.grad(eta_test)) + eta_trial * eta_test) * ufl.dx
    )
    L_riesz_form = fem.form(theta * eta_test * ufl.dx)

    A_riesz = fem.petsc.create_matrix(a_riesz)
    fem.petsc.assemble_matrix(A_riesz, a_riesz, bcs=[])
    A_riesz.assemble()

    b_riesz = fem.petsc.create_vector(Vtheta)

    riesz_ksp = PETSc.KSP().create(domain.comm)
    riesz_ksp.setOperators(A_riesz)
    riesz_ksp.setType(PETSc.KSP.Type.CG)
    riesz_ksp.getPC().setType(PETSc.PC.Type.LU)

    eta_riesz = fem.Function(Vtheta, name="eta_riesz")
    mix_norm_sq_form = fem.form(
        (ufl.dot(ufl.grad(eta_riesz), ufl.grad(eta_riesz)) + eta_riesz**2) * ufl.dx
    )


    times = []
    masses = []
    l2_sqs = []
    mix_norms = []
    psi_norms = []
    mode_21_vals = []

    for n in range(nsteps):
        t_next = T_INIT + (n + 1) * DT

        # 1. Scalar forcing amplitude u_next (0.0 after switch-off T_on)
        if T_ON is not None and t_next > T_ON:
            u_next = 0.0
        else:
            u_next = 1.0  # or e.g. np.sin(2.0 * np.pi * t_next)

        # 2. Advance modal streamfunction
        psi_hat = step_modal(
            psi_hat,
            dt=DT,
            t_next=t_next,
            eigvals=eigvals,
            u_next=u_next,
            mu=mu,
            length=length,
            nq=nq,
            chi_hat=chi_centered if centered_forcing else None,
        )

        sync_velocity_from_psi_hat(psi_hat, velocity, V1, V2, coords1, coords2)

        # Advance scalar theta by one DT step using current velocity
        theta_prev.x.array[:] = theta.x.array
        theta_prev.x.scatter_forward()
        step_supg(theta)

        mass = domain.comm.allreduce(fem.assemble_scalar(mass_form), op=MPI.SUM)
        l2_sq = domain.comm.allreduce(fem.assemble_scalar(l2_sq_form), op=MPI.SUM)

        theta.x.scatter_forward()
        with b_riesz.localForm() as b_loc:
            b_loc.set(0.0)
        fem.petsc.assemble_vector(b_riesz, L_riesz_form)
        b_riesz.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)

        riesz_ksp.solve(b_riesz, eta_riesz.x.petsc_vec)
        eta_riesz.x.scatter_forward()

        mix_norm_sq = domain.comm.allreduce(fem.assemble_scalar(mix_norm_sq_form), op=MPI.SUM)
        mix_norm = np.sqrt(max(mix_norm_sq, 0.0))
        
        mode_21 = abs(psi_hat[1, 0]) if (M_MODES >= 2 and N_MODES >= 1) else 0.0

        times.append(t_next)
        masses.append(mass)
        l2_sqs.append(l2_sq)
        mix_norms.append(mix_norm)
        psi_norms.append(np.linalg.norm(psi_hat))
        mode_21_vals.append(mode_21)
    
        if (n + 1) % max(1, nsteps // 10) == 0 or n == 0:
            print(
                f"step={n+1:4d} t={t_next:6.3f} u_next={u_next:6.3f} "
                f"||psi_hat||_2={np.linalg.norm(psi_hat):.6e} |psi_21|={mode_21:.3e}"
            )
    return {
        "times": np.asarray(times),
        "masses": np.asarray(masses),
        "initial_mass": initial_mass,
        "l2_sqs": np.asarray(l2_sqs),
        "mix_norms": np.asarray(mix_norms),
        "psi_norms": np.asarray(psi_norms),
        "mode_21_vals": np.asarray(mode_21_vals),
    }

def plot_refinement_results(results, experiment_name, fixed_parameters):

    if MPI.COMM_WORLD.rank != 0:
        return 
    
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 8), sharex=True
    )

    for label, data in results.items():

        times = data["times"]

        axes[0, 0].plot(
            times, data["psi_norms"], label=label
        )

        axes[0, 1].plot(
            times,
            data["masses"] - data["initial_mass"],
            label=label
        )

        axes[1, 0].plot(
            times, data["l2_sqs"], label=label
        )

        axes[1, 1].plot(
            times, data["mix_norms"], label=label
        )

    axes[0, 0].set_title("Streamfunction Coefficient Norm")
    axes[0, 0].set_ylabel(r"$\|\hat{\psi}\|_2$")

    axes[0, 1].set_title("Deviation from Initial Scalar Mass")
    axes[0, 1].set_ylabel(
        r"$\mathcal{M}(t)-\mathcal{M}(0)$"
    )

    axes[0, 1].ticklabel_format(
        axis="y", style="sci",
        scilimits=(-2, 2), useOffset=False
    )

    axes[1, 0].set_title(r"Squared Scalar $L^2$ Norm")
    axes[1, 0].set_ylabel(r"$\|\theta\|_{L^2(\Omega)}^2$")

    axes[1, 1].set_title("Scalar Mix Norm")
    axes[1, 1].set_ylabel(r"$\|\theta\|_X$")

    for ax in axes.flat:
        ax.legend()
        ax.grid(True, alpha=0.3)

        if T_ON is not None:
            ax.axvline(
                T_ON, color="k",
                linestyle="--", linewidth=1.0
            )

    axes[1, 0].set_xlabel("Time $t$")
    axes[1, 1].set_xlabel("Time $t$")

    fig.suptitle(
    f"{experiment_name.capitalize()} Refinement "
    "of Coupled Stokes--Advection Solver\n"
    f"{fixed_parameters}, mu={mu}, "
    f"T_ON={T_ON}, T={T_FINAL}, nq={nq}, "
    f"forcing={centered_forcing_flag}")

    fig.tight_layout(rect=[0, 0, 1, 0.93])

    fig.savefig(
    f"coupled_{experiment_name}_refinement_"
    f"{centered_forcing_flag}.png",
    dpi=200)

    plt.close(fig)

def run_modal_refinement():
    results = {}
    for M in MODE_RESOLUTIONS:
        label = f"M=N={M}"
        print(f"Running modal refinement: {label}")
        data = run_simulation(M, M, N_MESH, DT)
        results[label] = data
    plot_refinement_results(
        results, "modal",
        f"N_MESH={N_MESH}, DT={DT}"
    )

def run_mesh_refinement():
    results = {}
    for N in MESH_RESOLUTIONS:
        label = f"N_MESH={N}"
        print(f"Running mesh refinement: {label}")
        data = run_simulation(M_MODES, N_MODES, N, DT)
        results[label] = data
    plot_refinement_results(
        results, "mesh",
        f"M_MODES={M_MODES}, N_MODES={N_MODES}, DT={DT}"
    )

def run_temporal_refinement():
    results = {}
    for dt in TIME_STEPS:
        label = f"DT={dt}"
        print(f"Running temporal refinement: {label}")
        data = run_simulation(M_MODES, N_MODES, N_MESH, dt)
        results[label] = data
    plot_refinement_results(
        results, "temporal",
        f"M_MODES={M_MODES}, N_MODES={N_MODES}, N_MESH={N_MESH}"
    )

if __name__ == "__main__":
    if EXPERIMENT == "modal":
        run_modal_refinement()
    elif EXPERIMENT == "mesh":
        run_mesh_refinement()
    elif EXPERIMENT == "temporal":
        run_temporal_refinement()
    elif EXPERIMENT == "all":
        run_modal_refinement()
        run_mesh_refinement()
        run_temporal_refinement()
    else:
        raise ValueError(f"Unknown experiment type: {EXPERIMENT}")

# if domain.comm.rank == 0:
#     fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)

#     # 1. Modal streamfunction norms
#     axes[0, 0].plot(times, psi_norms, label=r"$\|\hat{\psi}\|_2$")
#     axes[0, 0].plot(times, mode_21_vals, label=r"$|\hat{\psi}_{2,1}|$")
#     axes[0, 0].set_ylabel("Streamfunction Modal Amplitudes")
#     axes[0, 0].set_title("Streamfunction Modes")
#     axes[0, 0].legend()
#     axes[0, 0].grid(True, alpha=0.3)

#     # 2. Scalar mass (should stay near 0 for zero-mean IC + pure advection)
#     masses_arr = np.asarray(masses)
#     axes[0, 1].plot(times, masses_arr-masses[0], color="tab:green")
#     axes[0, 1].set_ylabel(r"$\int_\Omega \theta\,dx - M(t_1)$")
#     axes[0, 1].set_title("Deviation from Reference Scalar Mass")
#     axes[0, 1].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useOffset=False)
#     axes[0, 1].grid(True, alpha=0.3)

#     # 3. Squared L2 norm
#     axes[1, 0].plot(times, l2_sqs, color="tab:orange")
#     axes[1, 0].set_xlabel("Time $t$")
#     axes[1, 0].set_ylabel(r"$\|\theta\|_{L^2(\Omega)}^2$")
#     axes[1, 0].set_title("Squared Scalar $L^2$ Norm")
#     axes[1, 0].grid(True, alpha=0.3)

#     # 4. Mix norm via natural Neumann Riesz solve
#     axes[1, 1].plot(times, mix_norms, color="tab:purple")
#     axes[1, 1].set_xlabel("Time $t$")
#     axes[1, 1].set_ylabel(r"$\|\theta\|_{X}$")
#     axes[1, 1].set_title(r" Scalar Mix Norm")
#     axes[1, 1].grid(True, alpha=0.3)

#     if T_ON is not None:
#         for ax in axes.flat:
#             ax.axvline(T_ON, color="k", linestyle="--", linewidth=1.0, label=r"$T_{\mathrm{ON}}$")

#     forcing_mode = "centered (0.5, 0.5)" if centered_forcing else "square q(t)"
#     fig.suptitle(
#         f"N_MESH={N_MESH}, Modes=({M_MODES},{N_MODES}), DT={DT}, "
#         f"mu={mu}, T_ON={T_ON}, forcing={forcing_mode}",
#         fontsize=11,
#     )
#     fig.tight_layout(rect=[0, 0, 1, 0.96])

#     fig.savefig(f"coupled_diagnostics_{centered_forcing_flag}.png", dpi=200)