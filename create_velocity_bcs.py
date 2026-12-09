"""
Velocity Boundary Conditions and Traction Utilities

Purpose:
    Construct velocity Dirichlet boundary conditions for
    mixed finite element formulations of the Stokes equations
    using DOLFINx.

Main functions:
    create_velocity_bc:
        Construct homogeneous or nonhomogeneous Dirichlet
        velocity boundary conditions on the entire exterior
        boundary of the computational domain.

        If g_expr is None, homogeneous Dirichlet conditions
        are imposed. Otherwise, the prescribed velocity
        expression is interpolated into the velocity space.

    create_velocity_bc2:
        Alternative implementation intended to construct
        homogeneous Dirichlet velocity boundary conditions
        for a velocity subspace of a mixed function space.

    traction:
        Evaluate the Cauchy traction vector using the
        velocity, pressure, viscosity, and outward unit normal.

    _traction_g:
        Helper intended to evaluate the exact Cauchy traction
        for manufactured solution problems.

Implementation:
    Collapse the mixed velocity subspace and locate boundary
    degrees of freedom using the corresponding collapsed space.
    This ensures that Dirichlet conditions are applied to the
    appropriate degrees of freedom in the mixed system.

Dependencies:
    DOLFINx and UFL.

Usage:
    Import the required boundary condition functions into
    the steady or time-dependent Stokes solver.

    This module does not independently perform simulations.
"""

from ufl import (
    SpatialCoordinate, TrialFunctions, TestFunctions,
    as_vector, curl, div, grad, inner, dot, sym, Identity,
    FacetNormal, CellDiameter, Measure, sin, cos, pi, exp
)

from dolfinx import fem, mesh

def create_velocity_bc2(V_u_sub):
    """
    V_u_sub: Expected to be W.sub(2) (the velocity subspace)
    """
    domain = V_u_sub.mesh
    
    # 1. Collapse the subspace to get the scalar/vector function space and DOF map
    V_collapsed, _ = V_u_sub.collapse()
    
    # 2. Locate boundary facets (modify coordinate logic if you have specific inflow/walls)
    boundary_facets = mesh.locate_facet_boundary(
        domain, lambda x: np.full(x.shape[1], True, dtype=bool)
    )
    
    # 3. CRITICAL: Pass the tuple (subspace, collapsed space) so DOLFINx 
    # maps the DOFs correctly into the global mixed system indices
    u_dofs = fem.locate_dofs_topological(
        (V_u_sub, V_collapsed), 
        domain.topology.dim - 1, 
        boundary_facets
    )
    
    # 4. Define boundary values and create the DirichletBC object
    u_val = fem.Constant(domain, PETSc.ScalarType((0.0, 0.0)))
    bc = fem.dirichletbc(u_val, u_dofs, V_u_sub)
    
    return [bc]

def create_velocity_bc(velocity_subspace, g_expr=None):
    """
    Creates Dirichlet boundary conditions for the velocity vector subspace.
    """
    V_collapsed, dof_map = velocity_subspace.collapse()
    domain = velocity_subspace.mesh
    
    g = fem.Function(V_collapsed)

    # If g_expr is None, impose homogeneous Dirichlet velocity boundary conditions (no-slip).
    if g_expr is None:
        g.x.array[:] = 0.0
    else:
        g.interpolate(g_expr)

    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim - 1, tdim)
    bdry_facets = mesh.exterior_facet_indices(domain.topology)
    
    dofs = fem.locate_dofs_topological((velocity_subspace, V_collapsed), tdim - 1, bdry_facets)
    return [fem.dirichletbc(g, dofs, velocity_subspace)]

# ---------------------------------------------------------------------
# Traction helpers
# ---------------------------------------------------------------------
def traction(mu, p, u, n):
    """T(p,u) = (2 mu eps(u) - p I) n"""
    return dot(2.0 * mu * sym(grad(u)) - p * Identity(2), n)


def _traction_g(self, x, n):
    """Exact Cauchy traction sigma(u_ex, p_ex) n for the MMS."""
    u = self.u_ex(x)
    p = self.p_ex(x)
    sigma = 2.0 * self.mu * sym(grad(u)) - p * Identity(2)
    return dot(sigma, n)
