from ufl import (
    SpatialCoordinate, TrialFunctions, TestFunctions,
    as_vector, curl, div, grad, inner, CellDiameter, Measure,
)
from dolfinx import fem


def create_bilinear_form(problem, mu, W, dt):
    """Subspaces: 0 = omega, 1 = pressure, 2 = velocity"""
    omega, p, u = TrialFunctions(W)
    xi, q, v = TestFunctions(W)

    domain = W.mesh
    dx = Measure("dx", domain=domain)

    R_mom = (1.0/dt) * u + mu * as_vector((omega.dx(1), -omega.dx(0))) + grad(p)
    R_mom_test = (1.0/dt) * v + mu * as_vector((xi.dx(1), -xi.dx(0))) + grad(q)

    R_div, R_div_test = div(u), div(v)
    R_curl, R_curl_test = curl(u) - omega, curl(v) - xi

    if problem.weighted == 0:
        a = (inner(R_mom, R_mom_test)
             + inner(R_div, R_div_test)
             + inner(R_curl, R_curl_test)) * dx
    else:
        h = CellDiameter(domain)
        a = (inner(R_mom, R_mom_test)
             + (1.0 / h) ** 2 * inner(R_div, R_div_test)
             + (1.0 / h) ** 2 * inner(R_curl, R_curl_test)) * dx

    return fem.form(a)


def create_linear_form(
    problem, mu, W, dt, u_prev, t, f_multiplier=1.0):
    xi, q, v = TestFunctions(W)

    domain = W.mesh
    dx = Measure("dx", domain=domain)

    R_mom_test = (1.0/dt) * v + mu * as_vector((xi.dx(1), -xi.dx(0))) + grad(q)
    R_div_test = div(v)
    R_curl_test = curl(v) - xi

    x = SpatialCoordinate(domain)
    f1 = f_multiplier * problem.source_f1(x, t)
    f2 = problem.source_f2(x, t)
    f3 = problem.source_f3(x, t)

    total_f1 = f1 + (1.0 / dt) * u_prev

    if problem.weighted == 0:
        L = (inner(total_f1, R_mom_test)
             + inner(f2, R_div_test)
             + inner(f3, R_curl_test)) * dx
    else:
        h = CellDiameter(domain)
        L = (inner(total_f1, R_mom_test)
             + (1.0 / h) ** 2 * inner(f2, R_div_test)
             + (1.0 / h) ** 2 * inner(f3, R_curl_test)) * dx

    return fem.form(L)


def create_bilinear_form_steady(problem, mu, W):
    """Subspaces: 0 = omega, 1 = pressure, 2 = velocity"""
    omega, p, u = TrialFunctions(W)
    xi, q, v = TestFunctions(W)

    domain = W.mesh
    dx = Measure("dx", domain=domain)

    R_mom =  mu * as_vector((omega.dx(1), -omega.dx(0))) + grad(p)
    R_mom_test =  mu * as_vector((xi.dx(1), -xi.dx(0))) + grad(q)

    R_div, R_div_test = div(u), div(v)
    R_curl, R_curl_test = curl(u) - omega, curl(v) - xi

    if problem.weighted == 0:
        a = (inner(R_mom, R_mom_test)
             + inner(R_div, R_div_test)
             + inner(R_curl, R_curl_test)) * dx
    else:
        h = CellDiameter(domain)
        a = (inner(R_mom, R_mom_test)
             + (1.0 / h) ** 2 * inner(R_div, R_div_test)
             + (1.0 / h) ** 2 * inner(R_curl, R_curl_test)) * dx

    return fem.form(a)

def create_linear_form_steady(problem, mu, W, f_multiplier):
    xi, q, v = TestFunctions(W)

    domain = W.mesh
    dx = Measure("dx", domain=domain)

    R_mom_test =  mu * as_vector((xi.dx(1), -xi.dx(0))) + grad(q)
    R_div_test = div(v)
    R_curl_test = curl(v) - xi

    x = SpatialCoordinate(domain)

    f1 = f_multiplier*problem.source_f1(x, 0)
    f2 = problem.source_f2(x, 0)
    f3 = problem.source_f3(x, 0)

    total_f1 = f1 

    if problem.weighted == 0:
        L = (inner(total_f1, R_mom_test)
             + inner(f2, R_div_test)
             + inner(f3, R_curl_test)) * dx
    else:
        h = CellDiameter(domain)
        L = (inner(total_f1, R_mom_test)
             + (1.0 / h) ** 2 * inner(f2, R_div_test)
             + (1.0 / h) ** 2 * inner(f3, R_curl_test)) * dx

    return fem.form(L)


def evaluate_least_squares_functional(problem, mu, W, dt, u_prev, t):
    omega, p, u = TrialFunctions(W)
    domain = W.mesh
    dx = Measure("dx", domain=domain)

    R_mom = ((1.0/dt) * u + mu * as_vector((omega.dx(1), -omega.dx(0))) + grad(p)
             - problem.source_f1(SpatialCoordinate(domain), t))
    R_div = div(u)
    R_curl = curl(u) - omega

    if problem.weighted == 0:
        LS = (inner(R_mom, R_mom) + inner(R_div, R_div) + inner(R_curl, R_curl)) * dx
    else:
        h = CellDiameter(domain)
        LS = (inner(R_mom, R_mom)
              + (1.0 / h) ** 2 * inner(R_div, R_div)
              + (1.0 / h) ** 2 * inner(R_curl, R_curl)) * dx

    return fem.form(LS)

def evaluate_steady_least_squares_functional(problem, mu, W, w):
    from ufl import (
        Measure, SpatialCoordinate, as_vector, grad, div, curl,
        inner, CellDiameter, split
    )
    from dolfinx import fem

    omega, p, u = split(w)

    domain = W.mesh
    dx = Measure("dx", domain=domain)

    x = SpatialCoordinate(domain)

    R_mom = (
        mu * as_vector((omega.dx(1), -omega.dx(0)))
        + grad(p)
        - problem.source_f1(x, 0)
    )

    R_div = div(u)
    R_curl = curl(u) - omega

    if problem.weighted == 0:
        LS = (
            inner(R_mom, R_mom)
            + inner(R_div, R_div)
            + inner(R_curl, R_curl)
        ) * dx
    else:
        h = CellDiameter(domain)
        LS = (
            inner(R_mom, R_mom)
            + (1.0 / h)**2 * inner(R_div, R_div)
            + (1.0 / h)**2 * inner(R_curl, R_curl)
        ) * dx

    return fem.assemble_scalar(fem.form(LS))

def evaluate_steady_residuals(problem, mu, W, w):
    import ufl
    from ufl import (
        Measure, SpatialCoordinate, as_vector, grad, div, curl,
        CellDiameter, split
    )

    omega, p, u = split(w)

    domain = W.mesh
    x = SpatialCoordinate(domain)

    R_mom = (
        mu * as_vector((omega.dx(1), -omega.dx(0)))
        + grad(p)
        - problem.source_f1(x, 0)
    )

    R_div = div(u)
    R_curl = curl(u) - omega

    # Magnitudes
    R_mom_norm = ufl.sqrt(ufl.inner(R_mom, R_mom))
    R_div_abs = ufl.sqrt(R_div**2)
    R_curl_abs = ufl.sqrt(R_curl**2)

    return {
        "R_mom": R_mom,
        "R_mom_x": R_mom[0],
        "R_mom_y": R_mom[1],
        "R_mom_norm": R_mom_norm,
        "R_div": R_div,
        "R_div_abs": R_div_abs,
        "R_curl": R_curl,
        "R_curl_abs": R_curl_abs,
    }