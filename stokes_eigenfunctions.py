"""
Incompressible Stokes Eigenvalue and Eigenfunction Computation

Mathematical problem:
    -Laplacian(u) + grad(p) = lambda * u
    div(u) = 0
    u = 0 on the boundary
    integral_Omega p dx = 0

    The computational domain is the unit square.

Numerical methods:
    - Taylor-Hood P2-P1 finite element discretization.
    - Homogeneous Dirichlet velocity boundary conditions.
    - Zero-mean pressure constraint enforced through an
      augmented symmetric Stokes matrix.
    - Symmetric inverse Stokes operator formulation.
    - Sparse LU factorization using SciPy.
    - Generalized eigenvalue computation using scipy.sparse.linalg.eigsh.
    - Mass normalization of the discrete velocity eigenfunctions.

Validation and numerical experiments:
    - Compute the smallest positive Stokes eigenvalues and
      corresponding velocity eigenfunctions.
    - Evaluate discrete divergence residuals, relative eigenvalue
      residuals, and mass orthogonality errors.
    - Investigate eigenvalue convergence under mesh refinement.
    - Estimate convergence orders using successive eigenvalue
      differences without requiring exact eigenvalues.
    - Compare observed convergence with the expected fourth-order
      eigenvalue convergence rate.
    - Compare the first four computed Stokes eigenvalues with
      published extrapolated eigenvalues for the clamped plate
      buckling problem reported by Mora and Rodriguez.

Spectral verification:
    The computed eigenpairs and velocity mass matrix provide
    the data required for the continuous-time and backward Euler
    spectral energy references in galerkin_time_convergence.py.

    The mesh construction, velocity finite element space, and
    degree-of-freedom ordering must match those of the
    time-dependent Galerkin solver.

Configuration:
    N_VALUES:
        Mesh resolutions used in the mesh refinement study.

    NUM_MODES:
        Number of smallest positive Stokes eigenvalues to compute.
        The default is four.

    BASE_OUTPUT_DIR:
        Directory for saved eigenpairs, matrices, and figures.

Outputs:
    For each mesh resolution N, save the following files in
    results/stokes_eigenfunctions/N_{N}/:

        stokes_eigenpairs.npz
        mass_matrix.npz
        stiffness_matrix.npz
        divergence_matrix.npz
        mode_XXX.png

    Additional mesh refinement outputs:
        eigenvalue_mesh_refinement.npz
        eigenvalue_mesh_refinement.png
        eigenvalue_convergence.png
        eigenvalue_convergence_orders.png

    LaTeX comparison table:
        stokes_buckling_comparison.tex

    Eigenvalues, residuals, and observed convergence rates
    are also printed to the terminal.

Dependencies:
    DOLFINx, Basix, UFL, PETSc, mpi4py, SciPy,
    NumPy, and Matplotlib.

Usage:
    python stokes_eigenfunctions.py

    This script requires a serial run (one MPI process).
    The convergence rate calculation assumes successive
    mesh refinement by a factor of two.
"""

from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu
from mpi4py import MPI
from dolfinx import default_real_type, fem
from dolfinx.fem.petsc import assemble_matrix, assemble_vector
from dolfinx.mesh import CellType, create_rectangle, locate_entities_boundary
from basix.ufl import element
import ufl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


N_VALUES = [8, 16, 32, 64, 128]
NUM_MODES = 4
BASE_OUTPUT_DIR = Path(f'results/stokes_eigenfunctions')


def assemble_csr(form):
    A = assemble_matrix(fem.form(form))
    A.assemble()
    indptr, indices, values = A.getValuesCSR()
    result = sparse.csr_matrix((values.copy(), indices.copy(), indptr.copy()),
                               shape=A.getSize())
    A.destroy()
    if np.iscomplexobj(result.data):
        if np.any(result.data.imag != 0):
            raise ValueError('Expected real finite element matrices.')
        result = result.real
    return result


def compute_stokes_eigenfunctions(N, NUM_MODES=4):

    OUTPUT_DIR = BASE_OUTPUT_DIR / f'N_{N}'

    print('\n' + '=' * 60)
    print(f'Computing Stokes eigenvalues for N = {N}')
    print('=' * 60)

    comm = MPI.COMM_WORLD
    if comm.size != 1:
        raise RuntimeError('Run this script in serial (one MPI rank).')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Match the time-stepping solver's mesh and spaces.
    msh = create_rectangle(comm, [np.array([0., 0.]), np.array([1., 1.])],
                           (N, N), CellType.triangle)
    V = fem.functionspace(msh, element('Lagrange', msh.basix_cell(), 2,
                          shape=(msh.geometry.dim,), dtype=default_real_type))
    Q = fem.functionspace(msh, element('Lagrange', msh.basix_cell(), 1,
                          dtype=default_real_type))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    q = ufl.TestFunction(Q)
    K_full = assemble_csr(ufl.inner(ufl.grad(u), ufl.grad(v))*ufl.dx)
    M_full = assemble_csr(ufl.inner(u, v)*ufl.dx)
    B_full = assemble_csr(ufl.inner(ufl.div(u), q)*ufl.dx)

    def boundary(x):
        return (np.isclose(x[0], 0.) | np.isclose(x[0], 1.) |
                np.isclose(x[1], 0.) | np.isclose(x[1], 1.))

    facets = locate_entities_boundary(msh, msh.topology.dim-1, boundary)
    blocks = fem.locate_dofs_topological(V, msh.topology.dim-1, facets)
    bs = V.dofmap.index_map_bs
    boundary_dofs = np.unique((bs*blocks[:, None] + np.arange(bs)).ravel())
    free = np.setdiff1d(np.arange(M_full.shape[0]), boundary_dofs)
    K = K_full[free][:, free].tocsc()
    M = M_full[free][:, free].tocsc()
    # Remove one pressure coefficient to fix the constant-pressure gauge.
    # The omitted divergence equation is redundant for no-slip velocities.
    
    # B_all = B_full[:, free].tocsr()
    # B = B_all[1:, :].tocsc()
    # nv, npres = len(free), B.shape[0]
    # if not 0 < NUM_MODES < nv - npres:
    #     raise ValueError('NUM_MODES must be smaller than the solenoidal dimension.')
    # S = sparse.bmat([[K, B.T], [B, None]], format='csc')

    # ============================================================
    # ZERO-MEAN PRESSURE NORMALIZATION
    # ============================================================

    # Retain all pressure degrees of freedom.
    B_all = B_full[:, free].tocsr()
    B = B_all.tocsc()

    nv, npres = len(free), B.shape[0]

    # Assemble pressure integration vector:
    # c_i = integral_Omega chi_i dx
    c_vec = assemble_vector(fem.form(q * ufl.dx))
    c = c_vec.getArray(readonly=True).copy()
    c_vec.destroy()

    c_col = sparse.csc_matrix(c.reshape(-1, 1))

    # The full divergence matrix has one redundant constraint.
    solenoidal_dim = nv - (npres - 1)

    if not 0 < NUM_MODES < solenoidal_dim:
        raise ValueError(
            'NUM_MODES must be smaller than the solenoidal dimension.'
        )

    # Augmented symmetric Stokes matrix.
    S = sparse.bmat(
        [
            [K,                     B.T,                   sparse.csc_matrix((nv, 1))],
            [B,                     None,                  c_col],
            [sparse.csc_matrix((1, nv)), c_col.T,          sparse.csc_matrix((1, 1))]
        ],
        format='csc'
    )
    
    
    print(f'Factoring Stokes matrix: {S.shape}, nnz={S.nnz}')
    lu = splu(S)
    m_lu = splu(M)

    def solve_stokes(rhs):
        return lu.solve(
            np.concatenate((rhs, np.zeros(npres + 1)))
        )

    # H = M T = M [S^{-1}]_uu M is Euclidean symmetric.
    # H x = theta M x is equivalent to T x = theta x.
    def h_matvec(x):
        return M @ solve_stokes(M @ x)[:nv]

    H = LinearOperator((nv, nv), matvec=h_matvec, dtype=M.dtype)
    Minv = LinearOperator((nv, nv), matvec=m_lu.solve, dtype=M.dtype)
    theta, X = eigsh(H, k=NUM_MODES, M=M, Minv=Minv, which='LA',
                     tol=1e-10, v0=np.random.default_rng(42).standard_normal(nv).astype(M.dtype))
    order = np.argsort(theta)[::-1]
    theta, X = theta[order], X[:, order]
    if np.any(theta <= 0):
        raise RuntimeError('Expected positive inverse Stokes eigenvalues.')
    eigenvalues = 1.0/theta
    eigenvectors = np.zeros((M_full.shape[0], NUM_MODES), dtype=X.dtype)
    divergence_residuals, eigen_residuals = [], []
    for j, lam in enumerate(eigenvalues):
        x = X[:, j]
        x /= np.sqrt(x @ (M @ x))
        # Fix arbitrary sign for reproducible plots (not a unique basis for repeated modes).
        if x[np.argmax(np.abs(x))] < 0:
            x *= -1
        eigenvectors[free, j] = x
        solution = lam * solve_stokes(M @ x)
        p = solution[nv:nv + npres]
        alpha = solution[-1]
        div = np.linalg.norm(B_all @ x)
        rhs = lam * (M @ x)
        res = np.linalg.norm(K @ x + B.T @ p - rhs)/np.linalg.norm(rhs)
        divergence_residuals.append(div)
        eigen_residuals.append(res)
        print(f'{j+1:3d}: lambda={lam:.10f}, ||BU||={div:.3e}, relative residual={res:.3e}')
    gram = eigenvectors.T @ (M_full @ eigenvectors)
    print('Mass orthogonality error:', np.linalg.norm(gram-np.eye(NUM_MODES)))
    xy = V.tabulate_dof_coordinates()[:, :2]
    np.savez_compressed(OUTPUT_DIR/'stokes_eigenpairs.npz',
                        eigenvalues=eigenvalues, eigenvectors=eigenvectors,
                        xy=xy, free_dofs=free, boundary_dofs=boundary_dofs,
                        N=N, divergence_residuals=divergence_residuals,
                        eigen_residuals=eigen_residuals, mass_gram=gram)
    sparse.save_npz(OUTPUT_DIR/'mass_matrix.npz', M_full)
    sparse.save_npz(OUTPUT_DIR/'stiffness_matrix.npz', K_full)
    sparse.save_npz(OUTPUT_DIR/'divergence_matrix.npz', B_full)
    # Plot velocity vectors at P2 nodes, using a subsample for readability.
    for j in range(min(NUM_MODES, 10)):
        vel = eigenvectors[:, j].reshape(-1, bs)
        stride = max(1, len(xy)//1200)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.quiver(xy[::stride, 0], xy[::stride, 1], vel[::stride, 0],
                  vel[::stride, 1], np.linalg.norm(vel[::stride], axis=1))
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect='equal', xlabel='x', ylabel='y',
               title=f'Stokes mode {j+1}: lambda = {eigenvalues[j]:.5f}')
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR/f'mode_{j+1:03d}.png', dpi=180)
        plt.close(fig)
    print(f'Saved eigenpairs and matrices to {OUTPUT_DIR}')

    return eigenvalues

def run_mesh_refinement_study(N_values, num_modes=4):

    eigenvalue_history = []

    for N in N_values:

        eigenvalues = compute_stokes_eigenfunctions(
            N=N,
            NUM_MODES=num_modes
        )

        eigenvalue_history.append(eigenvalues)

    eigenvalue_history = np.asarray(eigenvalue_history)
    N_values = np.asarray(N_values)
    h_values = 1.0 / N_values

    # Save mesh refinement data
    np.savez_compressed(
        BASE_OUTPUT_DIR / 'eigenvalue_mesh_refinement.npz',
        N_values=N_values,
        h_values=h_values,
        eigenvalues=eigenvalue_history
    )

    # Print convergence table
    print('\nStokes Eigenvalue Mesh Refinement Study')
    print('=' * 90)

    header = f'{"N":>6} {"h":>12}'

    for j in range(num_modes):
        header += f'{"lambda_" + str(j+1):>16}'

    print(header)
    print('-' * 90)

    for N, h, eigs in zip(
        N_values, h_values, eigenvalue_history
    ):
        row = f'{N:6d} {h:12.6f}'

        for lam in eigs:
            row += f'{lam:16.10f}'

        print(row)

    return N_values, h_values, eigenvalue_history

def plot_eigenvalue_vs_mesh_size(h_values, eigenvalues):

    num_modes = eigenvalues.shape[1]

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 8)
    )

    for j, ax in enumerate(axes.flat):

        if j >= num_modes:
            ax.set_visible(False)
            continue

        ax.plot(
            h_values,
            eigenvalues[:, j],
            'o-',
            linewidth=1.5
        )

        ax.set_xlabel(r'$h=1/N$')
        ax.set_ylabel(rf'$\lambda_{{{j+1},h}}$')
        ax.set_title(f'Stokes eigenvalue {j+1}')
        ax.invert_xaxis()
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        'Stokes Eigenvalues Under Mesh Refinement'
    )

    fig.tight_layout()

    fig.savefig(
        BASE_OUTPUT_DIR / 'eigenvalue_mesh_refinement.png',
        dpi=200,
        bbox_inches='tight'
    )

    plt.close(fig)

def plot_eigenvalue_convergence_rates(N_values, eigenvalues):
    """
    Analyze eigenvalue convergence without requiring
    the exact continuous Stokes eigenvalues.

    Generates:
        1. Successive eigenvalue differences.
        2. Observed eigenvalue convergence orders.

    Assumes uniform mesh refinement by a factor of 2.
    """

    N_values = np.asarray(N_values, dtype=float)
    eigenvalues = np.asarray(eigenvalues)

    h_values = 1.0 / N_values
    num_modes = eigenvalues.shape[1]

    # Successive eigenvalue differences
    differences = np.abs(np.diff(eigenvalues, axis=0))

    # Observed convergence orders
    orders = np.log2(
        differences[:-1] / differences[1:]
    )

    # ========================================================
    # PLOT 1: SUCCESSIVE EIGENVALUE DIFFERENCES
    # ========================================================

    fig, ax = plt.subplots(figsize=(8, 6))

    h_diff = h_values[:-1]

    for j in range(num_modes):
        ax.loglog(
            h_diff,
            differences[:, j],
            'o-',
            label=rf'$\lambda_{j+1}$'
        )

    # Fourth-order reference line
    reference = differences[0, 0] * (
        h_diff / h_diff[0]
    )**4

    ax.loglog(
        h_diff,
        reference,
        'k--',
        label=r'$\mathcal{O}(h^4)$'
    )

    ax.set_xlabel(r'$h=1/N$')
    ax.set_ylabel(
        r'$|\lambda_{j,h}-\lambda_{j,h/2}|$'
    )
    ax.set_title('Stokes Eigenvalue Convergence')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        BASE_OUTPUT_DIR / 'eigenvalue_convergence.png',
        dpi=200
    )
    plt.close(fig)

    # ========================================================
    # PLOT 2: OBSERVED CONVERGENCE ORDERS
    # ========================================================

    fig, ax = plt.subplots(figsize=(8, 6))

    for j in range(num_modes):
        ax.plot(
            N_values[2:],
            orders[:, j],
            'o-',
            label=rf'$\lambda_{j+1}$'
        )

    ax.axhline(
        4.0,
        color='black',
        linestyle='--',
        label='Fourth-order convergence'
    )

    ax.set_xlabel('Finest mesh resolution in triplet')
    ax.set_ylabel('Observed convergence order')
    ax.set_title('Observed Stokes Eigenvalue Convergence Rates')

    ax.set_xscale('log', base=2)
    ax.set_xticks(N_values[2:])
    ax.set_xticklabels(
        [str(int(N)) for N in N_values[2:]]
    )

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        BASE_OUTPUT_DIR / 'eigenvalue_convergence_orders.png',
        dpi=200
    )
    plt.close(fig)

    # Print observed convergence orders
    print('\nObserved eigenvalue convergence orders:')

    for i, row in enumerate(orders):
        print(
            f'N = {N_values[i:i+3].astype(int)}: '
            + ', '.join(f'{p:.6f}' for p in row)
        )

    return differences, orders

if __name__ == '__main__':

    N_values, h_values, eigenvalues = run_mesh_refinement_study(
        N_VALUES,
        num_modes=NUM_MODES
    )

    plot_eigenvalue_vs_mesh_size(
        h_values,
        eigenvalues
    )

    plot_eigenvalue_convergence_rates(N_values, eigenvalues)

# ============================================================
# COMPARISON WITH CLAMPED PLATE BUCKLING EIGENVALUES
# ============================================================

# Published extrapolated eigenvalues from Mora and Rodriguez
lambda_hat = np.array([
    5.3037,
    9.3343,
    9.3343,
    12.9908
])

# Convert published eigenvalues to Stokes eigenvalues
lambda_reference = np.pi**2 * lambda_hat

# Extract computed eigenvalues from the finest mesh
N_finest = N_values[-1]
lambda_h = np.asarray(eigenvalues[-1])[:4]

# Compute relative discrepancies
relative_discrepancies = (
    np.abs(lambda_h - lambda_reference)
    / lambda_reference
)

# Format relative discrepancies in LaTeX scientific notation
def latex_scientific(value):
    mantissa, exponent = f"{value:.3e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


# Generate LaTeX table
lines = [
    r"\begin{table}[htbp]",
    r"    \centering",
    r"    \caption{Comparison of the first four discrete",
    r"    incompressible Stokes eigenvalues with mean zero",
    r"    pressure constraint computed using Taylor--Hood",
    rf"    $P_2$--$P_1$ finite elements for $N={N_finest}$",
    r"    to the extrapolated eigenvalues for the clamped",
    r"    plate buckling problem reported in",
    r"    \cite{MoraRodriguez2009} in Table 1.}",
    r"    \label{tab:stokes_buckling_comparison}",
    r"    \begin{tabular}{|c|c|c|c|c|}",
    r"        \hline",
    r"        $i$",
    r"        & $\widehat{\lambda}_i$",
    r"        & $\pi^2\widehat{\lambda}_i$",
    r"        & $\lambda_{i,h}$",
    r"        & Relative discrepancy \\",
    r"        \hline",
]

for i in range(4):

    lines.append(
        f"        {i+1}"
        f" & {lambda_hat[i]:.4f}"
        f" & {lambda_reference[i]:.6f}"
        f" & {lambda_h[i]:.6f}"
        f" & {latex_scientific(relative_discrepancies[i])}"
        + r" \\"
    )

lines.extend([
    r"        \hline",
    r"    \end{tabular}",
    r"\end{table}",
])

latex_table = "\n".join(lines)

# Print LaTeX table
print("\nSTOKES BUCKLING COMPARISON TABLE:\n")
print(latex_table)

# Save LaTeX table
filename = "stokes_buckling_comparison.tex"

with open(filename, "w") as file:
    file.write(latex_table + "\n")

print(f"\nTable saved to {filename}")