# import numpy as np
# import ufl
# import basix.ufl
# from mpi4py import MPI
# from dolfinx import fem, mesh
# from dolfinx.fem.petsc import LinearProblem

# l = 0.12

# def beta(s):
#     s_arr = np.asarray(s, dtype=float)
#     out = np.zeros_like(s_arr, dtype=float)
#     mask = np.abs(s_arr) < 1.0
#     if np.any(mask):
#         sm = s_arr[mask]
#         out[mask] = np.exp(1.0 - 1.0 / (1.0 - sm**2))
#     return float(out) if np.ndim(s) == 0 else out
    
# import numpy as np


# def q_square(t, center=(0.5, 0.5), half_size=0.15, period=1.0):
#     """Traverse a square centered at `center` with side length `2 * half_size`."""
#     c1, c2 = center
#     a = half_size
#     # Corners starting at bottom-left, going counter-clockwise
#     corners = np.array([
#         [c1 - a, c2 - a],
#         [c1 + a, c2 - a],
#         [c1 + a, c2 + a],
#         [c1 - a, c2 + a],
#     ], dtype=float)

#     # s in [0, 4): each unit interval [k, k+1) traces one edge
#     s = 4.0 * ((float(t) % period) / period)
#     edge = min(int(np.floor(s)), 3)
#     alpha = s - edge  # local progress along current edge in [0, 1)

#     p_start = corners[edge]
#     p_end = corners[(edge + 1) % 4]
#     return (1.0 - alpha) * p_start + alpha * p_end
    
# #Test q(t)
# import matplotlib.pyplot as plt
# t_vals = np.linspace(0, 1, 100)
# plt.plot(t_vals, [q_square(t)[0] for t in t_vals], label='q1(t)')
# plt.plot(t_vals, [q_square(t)[1] for t in t_vals], label='q2(t)')
# plt.xlabel('Time (t)')
# plt.ylabel('Actuator Position')
# plt.legend()
# plt.savefig("actuator_position_over_time.png")

# fig, ax = plt.subplots()
# sc = ax.scatter(q1_square, q2_square, c=t_vals, cmap="viridis", s=12)
# ax.set_xlabel("q1")
# ax.set_ylabel("q2")
# ax.set_aspect("equal")
# fig.colorbar(sc, ax=ax, label="Time (t)")
# fig.savefig("actuator_path.png", dpi=200)
# plt.close(fig)



# def chi_q(x, q, length=0.12):
#     x1, x2 = x
#     q1, q2 = q
#     return beta((x1 - q1) / length) * beta((x2 - q2) / length)

import matplotlib.pyplot as plt
import numpy as np


def beta(s):
    s_arr = np.asarray(s, dtype=float)
    out = np.zeros_like(s_arr, dtype=float)
    mask = np.abs(s_arr) < 1.0
    if np.any(mask):
        sm = s_arr[mask]
        out[mask] = np.exp(1.0 - 1.0 / (1.0 - sm**2))
    return float(out) if np.ndim(s) == 0 else out


def q_square(t, center=(0.5, 0.5), half_size=0.15, period=6.0):
    """Traverse a square centered at `center` with side length `2 * half_size`."""
    c1, c2 = center
    a = half_size
    corners = np.array(
        [
            [c1 - a, c2 - a],
            [c1 + a, c2 - a],
            [c1 + a, c2 + a],
            [c1 - a, c2 + a],
        ],
        dtype=float,
    )

    s = 4.0 * ((float(t) % period) / period)
    edge = min(int(np.floor(s)), 3)
    alpha = s - edge

    p_start = corners[edge]
    p_end = corners[(edge + 1) % 4]
    return (1.0 - alpha) * p_start + alpha * p_end




def chi_q(x, q, length=0.12):
    x1, x2 = x
    q1, q2 = q
    return beta((x1 - q1) / length) * beta((x2 - q2) / length)


if __name__ == "__main__":
    t_vals = np.linspace(0.0, 6.0, 100)
    pts = np.array([q_square(t) for t in t_vals])
    q1_square = pts[:, 0]
    q2_square = pts[:, 1]

    fig, ax = plt.subplots()
    ax.plot(t_vals, q1_square, label="q1(t)")
    ax.plot(t_vals, q2_square, label="q2(t)")
    ax.set_xlabel("Time (t)")
    ax.set_ylabel("Actuator Position")
    ax.set_title("Actuator Position Over Time")
    ax.legend()
    fig.savefig("actuator_position_over_time.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots()
    sc = ax.scatter(q1_square, q2_square, c=t_vals, cmap="viridis", s=12)
    ax.set_xlabel("q1")
    ax.set_ylabel("q2")
    ax.set_aspect("equal")
    fig.colorbar(sc, ax=ax, label="Time (t)")
    fig.savefig("actuator_path.png", dpi=200)
    plt.close(fig)

    grid_1d = np.linspace(0.0, 1.0, 101)
    X, Y = np.meshgrid(grid_1d, grid_1d, indexing="xy")
    chi_grid = chi_q((X, Y), (0.5, 0.5), length=0.12)

    assert np.isclose(chi_q((0.5, 0.5), (0.5, 0.5), length=0.12), 1.0)
    assert chi_q((0.5 + 0.12, 0.5), (0.5, 0.5), length=0.12) == 0.0
    assert np.allclose(chi_grid, chi_grid[:, ::-1], atol=1e-15)
    print(f"chi_q grid max={chi_grid.max():.6f}, min={chi_grid.min():.6f}")