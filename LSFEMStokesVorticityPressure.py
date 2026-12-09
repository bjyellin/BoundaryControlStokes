"""
Mathematical Problem Definitions for the Stokes LSFEM Solvers

Purpose:
    Define exact solutions, vorticity, pressure, and source terms
    for the velocity-vorticity-pressure least-squares finite
    element formulation of the incompressible Stokes equations.

Supported problems:
    mms_smooth:
        Smooth, time-dependent manufactured solution with
        exponential temporal decay.

    mms_localized:
        Spatially localized, time-dependent manufactured solution
        constructed from a Gaussian-modulated stream function.

    cavity:
        Zero body forcing for the cavity flow problem.
        Boundary conditions are prescribed separately.

    constant_gaussian:
        Time-independent horizontal Gaussian forcing with
        configurable center, width, and amplitude.

    two_constant_gaussians:
        Superposition of two time-independent horizontal
        Gaussian forcing terms centered at (0.25, 0.25)
        and (0.75, 0.75).

    alternating_gaussian:
        Horizontal Gaussian forcing alternating between
        centers (0.25, 0.25) and (0.75, 0.75) at prescribed
        time intervals.

    zero_forcing:
        Zero body forcing for unforced Stokes experiments,
        including kinetic energy decay verification.

    stream_function:
        Steady manufactured solution constructed from a
        divergence-free stream function.

Class parameters:
    mu:
        Fluid viscosity.

    weighted:
        Selects the weighted (1) or unweighted (0)
        least-squares formulation in the associated solver.

    problem:
        Name of the mathematical test problem.

    T_switch:
        Switching interval for alternating Gaussian forcing.
        The complete forcing period is 2 * T_switch.

    gaussian_center:
        Center of the single constant Gaussian forcing term.

    gaussian_sigma:
        Width parameter of the single constant Gaussian.

    gaussian_amplitude:
        Amplitude of the single constant Gaussian.

Main methods:
    u_ex:
        Exact velocity for manufactured solution problems.

    p_ex:
        Exact pressure for manufactured solution problems.

    omega_ex:
        Exact scalar vorticity computed from the velocity.

    source_f1:
        Momentum equation source term.

    source_f2:
        Incompressibility equation source term.

    source_f3:
        Vorticity-velocity compatibility equation source term.

    traction_g:
        Intended to evaluate the exact Cauchy traction
        for manufactured solution problems.

    g2d:
        Construct a two-dimensional Gaussian function
        using NumPy.

Used by:
    lsfem_steady_test.py
    lsfem_time_step_loop_refactored.py

Dependencies:
    UFL and NumPy.

Usage:
    Import LSFEMStokesVorticityPressureClass into the
    appropriate steady or time-dependent Stokes solver.

    This module defines mathematical problem data and
    does not independently perform finite element simulations.
"""

from ufl import (
    SpatialCoordinate, TrialFunctions, TestFunctions,
    as_vector, curl, div, grad, inner, dot, sym, Identity,
    FacetNormal, CellDiameter, Measure, sin, cos, pi, exp, conditional
)
import numpy as np

class LSFEMStokesVorticityPressureClass:
    
    def __init__(
    self,
    mu,
    weighted,
    problem=None,
    T_switch=0.2,
    gaussian_center=(0.5, 0.5),
    gaussian_sigma=0.08,
    gaussian_amplitude=1.0,
):

        valid_problems = (
            "mms_smooth",
            "mms_localized",
            "cavity",
            "alternating_gaussian",
            "constant_gaussian",
            "two_constant_gaussians",
            "zero_forcing",
            "stream_function"
        )

        if problem is not None and problem not in valid_problems:
            raise ValueError(
                f"problem must be one of {valid_problems}, got {problem!r}"
            )

        self.mu = mu
        self.problem = problem
        self.weighted = int(weighted)  # 0: unweighted, 1: weighted LS functional
        self.period = 2 * T_switch

        self.gaussian_center = gaussian_center
        self.gaussian_sigma = gaussian_sigma
        self.gaussian_amplitude = gaussian_amplitude

    def u_ex(self, x, t):

        time_factor = exp(-t)

        if self.problem == "mms_smooth":
            sinx, siny = sin(pi * x[0]), sin(pi * x[1])
            cosx, cosy = cos(pi * x[0]), cos(pi * x[1])
            c_factor = 2 * pi * sinx * siny
            return time_factor * c_factor * as_vector((cosy * sinx, -cosx * siny))
        
        
        if self.problem == "mms_localized":
            dx = x[0] - 0.5
            dy = x[1] - 0.5
            r2 = dx**2 + dy**2

            envelope = exp(-15.0 * r2)

            sinx = sin(pi * x[0])
            siny = sin(pi * x[1])
            cosx = cos(pi * x[0])
            cosy = cos(pi * x[1])

            # Localized streamfunction
            psi = envelope * sinx**2 * siny**2

            # Velocity = (d psi / d y, -d psi / d x)
            u1 = envelope * sinx**2 * (
                2.0 * pi * siny * cosy
                - 30.0 * dy * siny**2
            )

            u2 = -envelope * siny**2 * (
                2.0 * pi * sinx * cosx
                - 30.0 * dx * sinx**2
            )

            return time_factor * as_vector((u1, u2))


        if self.problem == "alternating_gaussian" or self.problem == "constant_gaussian":
            return None
            # return as_vector((0.0 * x[0], 0.0 * x[0]))

        if self.problem == "stream_function":
            psi = sin(pi * x[0])**2 * sin(pi * x[1])**2
            u1 = psi.dx(1)
            u2 = -psi.dx(0)

            return as_vector((u1, u2))


    def p_ex(self, x, t):
        time_factor = exp(-t)
        if self.problem == "mms_smooth":
            return time_factor * sin(2 * pi * x[0]) * sin(2 * pi * x[1])
        
        if self.problem == "mms_localized":
            # Localized pressure variation with spatial decay
            return time_factor * cos(3.0 * pi * x[0]) * sin(3.0 * pi * x[1]) * exp(-5.0 * ((x[0] - 0.5)**2))

        if self.problem == "stream_function":
            return cos(2*pi*x[0]) * cos(2*pi*x[1])

    def omega_ex(self, x, t):
        if self.problem in ("alternating_gaussian", "constant_gaussian"):
            return None
        
        u = self.u_ex(x, t)
        return u[1].dx(0) - u[0].dx(1)

    def traction_g(self, x, n):
        """Exact Cauchy traction sigma(u_ex, p_ex) n (MMS only)."""
        u, p = self.u_ex(x), self.p_ex(x)
        sigma = 2.0 * self.mu * sym(grad(u)) - p * Identity(2)
        return dot(sigma, n)
    
    #THIS IS WHERE I WANT TO DEFINE THE GAUSSIAN BUMP FUNCTION THAT I'LL USE AS MY ALTERNATING FORCING TERMS

    def g2d(self, center_x, center_y, sigma_x, sigma_y):
        return lambda x, y: np.exp(-(((x - center_x)**2 / (2 * sigma_x**2)) + ((y - center_y)**2 / (2 * sigma_y**2))))
    

    def source_f1(self, x, t):
        if self.problem == "cavity":
            return as_vector((0.0 * x[0], 0.0 * x[0]))

        elif self.problem == "alternating_gaussian":
            G1 = exp(-((x[0] - 0.25)**2 + (x[1] - 0.25)**2) / (2 * 0.08**2))
            G2 = exp(-((x[0] - 0.75)**2 + (x[1] - 0.75)**2) / (2 * 0.08**2))

            half_period = self.period / 2.0
            
            if (t%self.period) < half_period:
                print("G1 active")
                return as_vector((G1, 0.0 * x[0]))
            else:
                print("G2 active")
                return as_vector((G2, 0.0 * x[0]))

        # elif self.problem == "constant_gaussian":
        #     u_max = 2.82695885e-3
        #     A = 1.0 / u_max

        #     G = A * exp(
        #         -((x[0] - self.gaussian_center[0])**2 + (x[1] - self.gaussian_center[1])**2)
        #         / (2 * self.gaussian_sigma**2)
        #     )

        #     return as_vector((G, 0.0 * x[0]))

        elif self.problem == "constant_gaussian":

            xc, yc = self.gaussian_center
            sigma = self.gaussian_sigma
            A = self.gaussian_amplitude

            G = A * exp(
                -((x[0] - xc)**2 + (x[1] - yc)**2)
                / (2.0 * sigma**2)
            )

            return as_vector((G, 0.0 * x[0]))
        
        elif self.problem == "two_constant_gaussians":
            G = exp(-((x[0] - 0.25)**2 + (x[1] - 0.25)**2) / (2 * self.gaussian_sigma**2)) + exp(-((x[0] - 0.75)**2 + (x[1] - 0.75)**2) / (2 * self.gaussian_sigma**2))
            return as_vector((G, 0.0 * x[0]))
        
        elif self.problem == "zero_forcing":
            return as_vector((0.0 * x[0], 0.0 * x[0]))

        elif self.problem == "stream_function":
            u = self.u_ex(x, t)
            omega = u[1].dx(0) - u[0].dx(1)
            p = self.p_ex(x, t)

            curl_omega = as_vector((omega.dx(1), -omega.dx(0)))
            
            return self.mu*curl_omega + grad(p) 

        else:
            omega, p = self.omega_ex(x, t), self.p_ex(x, t)
            u = self.u_ex(x, t)
            curl_omega = as_vector((omega.dx(1), -omega.dx(0)))

            du_dt = -1.0 * u
            return du_dt + self.mu * curl_omega + grad(p)

    def source_f2(self, x, t):
        if self.problem in ["cavity", "alternating_gaussian", "constant_gaussian", "zero_forcing", "two_constant_gaussians","stream_function"]:
            return 0.0 * x[0]
        return div(self.u_ex(x, t))

    def source_f3(self, x, t):
        if self.problem  in ["cavity", "alternating_gaussian", "constant_gaussian", "zero_forcing", "two_constant_gaussians", "stream_function"]:
            return 0.0 * x[0]
        return curl(self.u_ex(x, t)) - self.omega_ex(x, t)
