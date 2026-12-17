import numpy as np

from actuator_settings import q_square, chi_q, beta

from galerkin_stokes_slip_bc import initial_velocity_expression

from dolfinx import fem, mesh, geometry

from mpi4py import MPI

import matplotlib.pyplot as plt

def eigenvalues(M, N):
    eigenvalues = np.array([np.pi**2 * (i**2 + j**2) for i in range(1,M+1) for j in range(1,N+1)]).reshape(M,N)
    return eigenvalues

def phi_mn(m, n, x1, x2):
    return 2.0 * np.sin(m * np.pi * x1) * np.sin(n * np.pi * x2)

def project_actuator(t, m, n, length, nq):
    pt = q_square(t)
    
    #Define the quadrature nodes and weights on [-1,1]
    x, w = np.polynomial.legendre.leggauss(nq)

    #Transform nodes and weights to [0,1]
    x = 0.5 * (x + 1)
    w = 0.5 * w

    #Define quadrature nodes in 2D
    x1_nodes, x2_nodes = np.meshgrid(x, x)

    #Define quadrature weights in 2D
    w1_nodes, w2_nodes = np.meshgrid(w, w)
    w_2d = w1_nodes * w2_nodes

    # Check that the quadrature is working
    chi_vals = chi_q((x1_nodes, x2_nodes), pt, length=length)
    phi_vals = phi_mn(m, n, x1_nodes, x2_nodes)
    integral = np.sum(w_2d * chi_vals * phi_vals)
    return integral

integral  = project_actuator(0.0, 1, 1, 0.12, 30)

print(integral)

def project_all_modes(t, M, N, length, nq, pt=None):
    if pt is None:
        pt = q_square(t)

    x, w = np.polynomial.legendre.leggauss(nq)
    x = 0.5 * (x + 1.0)
    w = 0.5 * w

    x1_nodes, x2_nodes = np.meshgrid(x, x)
    w_2d = np.outer(w, w)

    # Shape (nq, nq)
    chi_vals = chi_q((x1_nodes, x2_nodes), pt, length=length)
    weighted_chi = w_2d * chi_vals

    # Mode vectors: m -> (M, 1, 1, 1), n -> (1, N, 1, 1), grid -> (1, 1, nq, nq)
    m_vec = np.arange(1, M + 1, dtype=float)[:, None, None, None]
    n_vec = np.arange(1, N + 1, dtype=float)[None, :, None, None]
    x1 = x1_nodes[None, None, :, :]
    x2 = x2_nodes[None, None, :, :]

    # Shape (M, N, nq, nq) -> sum over quadrature axes (2, 3) -> shape (M, N)
    phi_grid = 2.0 * np.sin(m_vec * np.pi * x1) * np.sin(n_vec * np.pi * x2)
    return np.sum(weighted_chi[None, None, :, :] * phi_grid, axis=(2, 3))

def step_modal(psi_hat, dt, t_next, eigvals, u_next=1.0, mu=0.02, length=0.12, nq=30, chi_hat=None):
    if u_next != 0.0 and chi_hat is None:
        M, N = psi_hat.shape
        chi_hat = project_all_modes(t_next, M, N, length, nq)

    forcing = dt * u_next * chi_hat if u_next != 0.0 else 0.0
    return (psi_hat + forcing) / (1.0 + dt * mu * eigvals)

def verify_symmetry(M=4, N=4, length=0.12, nq=30, tol=1e-13):
    x, w = np.polynomial.legendre.leggauss(nq)
    x = 0.5 * (x + 1.0)
    w = 0.5 * w
    x1_nodes, x2_nodes = np.meshgrid(x, x)
    w_2d = np.outer(w, w)

    chi_vals = chi_q((x1_nodes, x2_nodes), (0.5, 0.5), length=length)
    weighted_chi = w_2d * chi_vals

    m_vec = np.arange(1, M + 1, dtype=float)[:, None, None, None]
    n_vec = np.arange(1, N + 1, dtype=float)[None, :, None, None]
    phi_grid = 2.0 * np.sin(m_vec * np.pi * x1_nodes[None, None, :, :]) * np.sin(
        n_vec * np.pi * x2_nodes[None, None, :, :]
    )
    chi_centered = np.sum(weighted_chi[None, None, :, :] * phi_grid, axis=(2, 3))

    val_21 = chi_centered[1, 0]
    passed = abs(val_21) < tol
    return passed, val_21

# def eval_ufl_on_grid(expr_ufl, msh, x1_1d, x2_1d):
#     X1, X2 = np.meshgrid(x1_1d, x2_1d, indexing="ij")
#     pts_2d = np.column_stack([X1.ravel(), X2.ravel()])
#     pts_3d = np.zeros((pts_2d.shape[0], 3), dtype=msh.geometry.x.dtype)
#     pts_3d[:, :2] = pts_2d

#     bb_tree = geometry.bb_tree(msh, msh.topology.dim)
#     cell_candidates = geometry.compute_collisions_points(bb_tree, pts_3d)
#     colliding_cells = geometry.compute_colliding_cells(msh, cell_candidates, pts_3d)

#     cells = []
#     valid_pts = []
#     for idx, pt in enumerate(pts_3d):
#         cands = colliding_cells.links(idx)
#         if len(cands) > 0:
#             cells.append(cands[0])
#             valid_pts.append(pt)

#     valid_pts_arr = np.array(valid_pts, dtype=msh.geometry.x.dtype)
#     cells_arr = np.array(cells, dtype=np.int32)

#     gdim = msh.geometry.dim
#     valid_pts_arr = np.array(valid_pts, dtype=msh.geometry.x.dtype)[:, :gdim]
#     cells_arr = np.array(cells, dtype=np.int32)
#     c_expr = fem.Expression(expr_ufl, valid_pts_arr)
#     vals = c_expr.eval(msh, cells_arr)  # shape (n_pts, 2)

#     c_expr = fem.Expression(expr_ufl, valid_pts_arr)
#     vals = c_expr.eval(msh, cells_arr)  # shape (n_pts, 2)

#     u1 = vals[:, 0].reshape(len(x1_1d), len(x2_1d))
#     u2 = vals[:, 1].reshape(len(x1_1d), len(x2_1d))
#     return u1, u2

def eval_ufl_on_grid(expr_ufl, msh, x1_1d, x2_1d):
    X1, X2 = np.meshgrid(x1_1d, x2_1d, indexing="ij")
    pts_2d = np.column_stack([X1.ravel(), X2.ravel()])
    pts_3d = np.zeros((pts_2d.shape[0], 3), dtype=msh.geometry.x.dtype)
    pts_3d[:, :2] = pts_2d

    bb_tree = geometry.bb_tree(msh, msh.topology.dim)
    cell_candidates = geometry.compute_collisions_points(bb_tree, pts_3d)
    colliding_cells = geometry.compute_colliding_cells(msh, cell_candidates, pts_3d)

    cells = []
    valid_pts = []
    for idx, pt in enumerate(pts_3d):
        cands = colliding_cells.links(idx)
        if len(cands) == 0:
            raise RuntimeError(f"Point {pt[:2]} did not collide with any mesh cell.")
        cells.append(cands[0])
        valid_pts.append(pt)

    gdim = msh.geometry.dim
    valid_pts_arr = np.array(valid_pts, dtype=msh.geometry.x.dtype)[:, :gdim]
    cells_arr = np.array(cells, dtype=np.int32)
    c_expr = fem.Expression(expr_ufl, valid_pts_arr)
    vals = c_expr.eval(msh, cells_arr)  # exact shape (25*25, 2) = (625, 2)
    vals_grid = vals.reshape(len(x1_1d), len(x2_1d), -1)  # shape (25, 25, 2)

    u1 = vals_grid[..., 0]
    u2 = vals_grid[..., 1]
    return u1, u2

def eval_velocity_grid(psi_hat, x1_1d, x2_1d):
    """Evaluate psi and (v1, v2) = (-d_x2 psi, d_x1 psi) on (x1_1d, x2_1d)."""
    # Define the retained modes
    M, N = psi_hat.shape
    m = np.arange(1, M + 1, dtype=float)
    n = np.arange(1, N + 1, dtype=float)

    #Evaluate the basis functions on the grid points
    sin_mx1 = np.sin(m[:, None] * np.pi * x1_1d[None, :])
    cos_mx1 = np.cos(m[:, None] * np.pi * x1_1d[None, :])
    sin_nx2 = np.sin(n[:, None] * np.pi * x2_1d[None, :])
    cos_nx2 = np.cos(n[:, None] * np.pi * x2_1d[None, :])

    #Evaluate the truncated expansion
    # Array shape (nx1, nx2) -> axis 0 is x1, axis 1 is x2
    psi = 2.0 * (sin_mx1.T @ psi_hat @ sin_nx2)
    dpsi_dx1 = 2.0 * np.pi * ((m[:, None] * cos_mx1).T @ psi_hat @ sin_nx2)
    dpsi_dx2 = 2.0 * np.pi * (sin_mx1.T @ psi_hat @ (n[:, None] * cos_nx2))

    v1 = -dpsi_dx2
    v2 = dpsi_dx1
    return psi, v1, v2


# def verify_velocity_and_bc(initial_velocity_expression, msh, M=4, N=4, n_grid=25, tol=1e-13):
#     x1_1d = np.linspace(0.0, 1.0, n_grid)
#     x2_1d = np.linspace(0.0, 1.0, n_grid)
    
#     psi_hat = np.zeros((M, N), dtype=float)
#     psi_hat[0, 0] = 1.0  # mode (1, 1); try adding e.g. psi_hat[1, 0] = 0.4 for multi-mode check

#     _, v1, v2 = eval_velocity_grid(psi_hat, x1_1d, x2_1d)
#     u1_init, u2_init = eval_ufl_on_grid(initial_velocity_expression(msh), msh, x1_1d, x2_1d)

#     # Interior sign check: (v1, v2) + (u1_init, u2_init) should vanish
#     sum_v1 = np.max(np.abs(v1[1:-1, 1:-1] + u1_init[1:-1, 1:-1]))
#     sum_v2 = np.max(np.abs(v2[1:-1, 1:-1] + u2_init[1:-1, 1:-1]))

#     # Normal velocity on the 4 walls of (0, 1)^2:
#     # Left/right walls (x1 = 0, 1): normal is x1 -> v2 must be 0
#     bc_left_right = max(np.max(np.abs(v2[0, :])), np.max(np.abs(v2[-1, :])))
#     # Bottom/top walls (x2 = 0, 1): normal is x2 -> v1 must be 0
#     bc_bottom_top = max(np.max(np.abs(v1[:, 0])), np.max(np.abs(v1[:, -1])))

#     passed = (
#         sum_v1 < tol
#         and sum_v2 < tol
#         and bc_left_right < tol
#         and bc_bottom_top < tol
#     )
#     return (passed, sum_v1, sum_v2, bc_left_right, bc_bottom_top)

def verify_velocity_and_bc(M=4, N=4, n_grid=25, tol=1e-13):
    x1_1d = np.linspace(0.0, 1.0, n_grid)
    x2_1d = np.linspace(0.0, 1.0, n_grid)
    X1, X2 = np.meshgrid(x1_1d, x2_1d, indexing="ij")

    psi_hat = np.zeros((M, N), dtype=float)
    psi_hat[0, 0] = 1.0
    if M >= 2:
        psi_hat[1, 0] = 0.4

    psi, v1, v2 = eval_velocity_grid(psi_hat, x1_1d, x2_1d)

    # Exact reference for psi_hat[0, 0] = 1.0 and psi_hat[1, 0] = 0.4:
    # psi = 2*sin(pi*x1)*sin(pi*x2) + 0.8*sin(2*pi*x1)*sin(pi*x2)
    # v1 = -d_x2 psi, v2 = +d_x1 psi
    v1_exact = -2.0 * np.pi * (np.sin(np.pi * X1) + 0.4 * np.sin(2.0 * np.pi * X1)) * np.cos(np.pi * X2)
    v2_exact = 2.0 * np.pi * (np.cos(np.pi * X1) + 0.8 * np.cos(2.0 * np.pi * X1)) * np.sin(np.pi * X2)

    err_v1 = np.max(np.abs(v1 - v1_exact))
    err_v2 = np.max(np.abs(v2 - v2_exact))

    # Normal velocity on all 4 walls of (0, 1)^2 must vanish:
    # x1 = 0, 1 -> normal is x1 -> v1 = 0
    bc_left_right = max(np.max(np.abs(v1[0, :])), np.max(np.abs(v1[-1, :])))
    # x2 = 0, 1 -> normal is x2 -> v2 = 0
    bc_bottom_top = max(np.max(np.abs(v2[:, 0])), np.max(np.abs(v2[:, -1])))

    passed = (
        err_v1 < tol
        and err_v2 < tol
        and bc_left_right < tol
        and bc_bottom_top < tol
    )
    return passed, err_v1, err_v2, bc_left_right, bc_bottom_top  

#Function that implements a force that's turned on and then turned off
#Use initial velocity v0=0
def verify_forced_then_off_decay(
    M=4, N=4, mu=0.02, dt=0.01, T_on=0.5, T_end=1.0, length=0.12, nq=30, tol=1e-14
):
    eigvals = eigenvalues(M, N)
    psi_hat = np.zeros((M, N), dtype=float)

    n_on = int(round(T_on / dt))
    n_off = int(round((T_end - T_on) / dt))
    t = 0.0

    # Phase 1: forced evolution on (0, T_on]
    for _ in range(n_on):
        t += dt
        u_val = np.sin(2.0 * np.pi * t)
        psi_hat = step_modal(
            psi_hat, dt, t, eigvals, u_next=u_val, mu=mu, length=length, nq=nq
        )

    psi_at_switch = psi_hat.copy()

    # Phase 2: unforced decay on (T_on, T_end]
    for _ in range(n_off):
        t += dt
        psi_hat = step_modal(
            psi_hat, dt, t, eigvals, u_next=0.0, mu=mu, length=length, nq=nq
        )

    # Exact discrete Backward Euler decay factor over n_off steps
    be_decay_factor = (1.0 + dt * mu * eigvals) ** (-n_off)
    discrete_expected = psi_at_switch * be_decay_factor
    discrete_err = np.max(np.abs(psi_hat - discrete_expected))

    # Continuous exponential reference (differs by O(dt))
    cont_expected = psi_at_switch * np.exp(-mu * eigvals * (n_off * dt))
    cont_err = np.max(np.abs(psi_hat - cont_expected))

    passed = discrete_err < tol
    return passed, discrete_err, cont_err, psi_at_switch, psi_hat


from dolfinx import geometry





if __name__ == "__main__":
    M, N = 4, 4
    mu = 0.02
    eigvals = eigenvalues(M, N)

    # 1. Check project_all_modes against project_actuator at t = 0
    chi_all = project_all_modes(0.0, M, N, length=0.12, nq=30)
    single_11 = project_actuator(0.0, 1, 1, length=0.12, nq=30)
    single_23 = project_actuator(0.0, 2, 3, length=0.12, nq=30)
    single_32 = project_actuator(0.0, 3, 2, length=0.12, nq=30)
    print("Diff (0,0):", abs(chi_all[0, 0] - single_11))
    print("Diff (2,3):", abs(chi_all[1, 2] - single_23))
    print("Diff (3,2):", abs(chi_all[2, 1] - single_32))

    # 2. Unforced decay check (u_next = 0.0) on mode (1, 1)
    psi_hat = np.zeros((M, N), dtype=float)
    psi_hat[0, 0] = 1.0

    
    T_end = 1.0
    errs = []
    exact_11 = np.exp(-mu * eigvals[0, 0] * T_end)
    dts = [0.1, 0.05, 0.025, 0.0125]
    for dt in dts:
        n_steps = int(round(T_end / dt))
        p = psi_hat.copy()
        for k in range(n_steps):
            t_next = (k + 1) * dt
            p = step_modal(p, dt, t_next, eigvals, u_next=0.0, mu=mu)

        err_11 = abs(p[0, 0] - exact_11)
        errs.append(err_11)
        print(f"dt={dt:7.4f} | num={p[0, 0]:.8f} | exact={exact_11:.8f} | err={err_11:.2e}")

    dts_arr = np.asarray(dts, dtype=float)
    errs_arr = np.asarray(errs, dtype=float)

    # Empirical convergence orders between consecutive time steps
    orders = np.log(errs_arr[:-1] / errs_arr[1:]) / np.log(dts_arr[:-1] / dts_arr[1:])
    for dt_hi, dt_lo, p_obs in zip(dts_arr[:-1], dts_arr[1:], orders):
        print(f"Observed order ({dt_hi:g} -> {dt_lo:g}): {p_obs:.3f}")

    # First-order reference line anchored at the smallest dt
    ref_line = errs_arr[-1] * (dts_arr / dts_arr[-1]) ** 1

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(dts_arr, ref_line, "--", color="gray", label=r"First-order reference $\mathcal{O}(\Delta t)$")
    ax.loglog(dts_arr, errs_arr, "o-", label="Backward Euler error (mode 1,1)")
    

    ax.invert_xaxis()  # Smaller dt (higher refinement) toward the right
    ax.set_xlabel(r"Time step $\Delta t$")
    ax.set_ylabel(r"Error $|\hat{\psi}_{1,1}^{\Delta t}(T) - \hat{\psi}_{1,1}^{\mathrm{exact}}(T)|$")
    ax.set_title(f"Backward Euler Temporal Convergence ($T = {T_end}$, $\\mu = {mu}$)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig("modal_stokes_backward_euler_convergence.png", dpi=200)
    plt.close(fig)

    # 3. Single forced step check (u_next = 1.0) from zero initial state
    psi_zero = np.zeros((M, N), dtype=float)
    psi_forced = step_modal(
        psi_zero, dt=0.01, t_next=0.01, eigvals=eigvals, u_next=1.0, mu=mu, length=0.12, nq=30
    )
    print("Forced step max |psi_hat|:", np.max(np.abs(psi_forced)))
    print("Forced step (1,1) value:", psi_forced[0, 0])

    # 4. Symmetry check
    assert abs(chi_all[0, 0] - single_11) < 1e-14
    assert abs(chi_all[1, 2] - single_23) < 1e-14
    assert abs(chi_all[2, 1] - single_32) < 1e-14
    passed, val_21 = verify_symmetry(M=4, N=4, length=0.12, nq=30, tol=1e-13)
    print(passed, val_21)

    msh = mesh.create_unit_square(MPI.COMM_WORLD, 10, 10)

    passed_vel, s1, s2, bc_lr, bc_bt  = verify_velocity_and_bc(
        M=M, N=N, n_grid=25
    )
    print(
    f"Velocity/BC check: passed={passed_vel} | "
    f"|v1-v1_exact|={s1:.2e} | "
    f"|v2-v2_exact|={s2:.2e} | "
    f"|v1|_x1_wall={bc_lr:.2e} | "
    f"|v2|_x2_wall={bc_bt:.2e}")

    # 5. Multi-mode forced-then-off decay check
    passed, discrete_err, cont_err, psi_at_switch, psi_hat = verify_forced_then_off_decay(
        M=M, N=N, mu=mu, dt=0.01, T_on=0.5, T_end=1.0, length=0.12, nq=30
    )
    assert passed, f"Forced-then-off decay check failed: max_err={discrete_err:.2e}"
    print(
        f"Forced-then-off decay: passed={passed} | "
        f"max_err={discrete_err:.2e} | max|psi(T_on)|={np.max(np.abs(psi_at_switch)):.2e} | "
        f"max|psi(T_end)|={np.max(np.abs(psi_hat)):.2e}"
    )

    # 4. Symmetry check: centered forcing at (0.5, 0.5) must not excite mode (2, 1) -> index [1, 0]
    assert abs(chi_all[0, 0] - single_11) < 1e-14
    assert abs(chi_all[1, 2] - single_23) < 1e-14
    assert abs(chi_all[2, 1] - single_32) < 1e-14

    passed_sym, val_21 = verify_symmetry(M=M, N=N, length=0.12, nq=30, tol=1e-13)
    chi_center = project_all_modes(0.0, M, N, length=0.12, nq=30, pt=(0.5, 0.5))
    psi_center_step = step_modal(
        psi_zero,
        dt=0.01,
        t_next=0.01,
        eigvals=eigvals,
        u_next=1.0, #g(t)=1 (u_next is my forcing term)
        mu=mu,
        length=0.12,
        nq=30,
        chi_hat=chi_center,
    )
    assert passed_sym and abs(psi_center_step[1, 0]) < 1e-15
    print(
        f"Centered (0.5, 0.5) symmetry check: passed={passed_sym} | "
        f"chi_hat(2,1)={val_21:.2e} | psi_step(2,1)={psi_center_step[1, 0]:.2e} | "
        f"psi_step(1,1)={psi_center_step[0, 0]:.2e}"
    )
    

