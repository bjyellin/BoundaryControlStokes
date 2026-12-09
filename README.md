# BoundaryControlStokes

## Project Overview

This project investigates the effects of different forcing terms and boundary conditions on incompressible fluid flow governed by the Stokes equations. The broader research objective is to develop and verify numerical methods for studying optimal control and fluid mixing.

The current focus is on the implementation and numerical verification of steady and time-dependent Stokes solvers.

## Numerical Methods

The project includes two finite element approaches:

- **Galerkin Finite Element Method (FEM):** Taylor–Hood ($P_2-P_1$) finite elements for the velocity-pressure formulation.
- **Least-Squares Finite Element Method (LSFEM):** A first-order velocity-vorticity-pressure formulation.

Time-dependent simulations use backward Euler time discretization.

## Numerical Verification

The verification experiments include:

- Spatial convergence under mesh refinement.
- Temporal convergence under time-step refinement.
- Verification using manufactured solutions.
- Kinetic energy evolution under constant Gaussian forcing.
- Verification of quadratic kinetic energy scaling with forcing magnitude.
- Comparison of final transient kinetic energies with independently computed steady solutions.
- Verification of kinetic energy decay under zero forcing using continuous-time and backward Euler spectral references.
- Numerical computation of Stokes eigenvalues, including mesh refinement studies and comparison with published results for the clamped plate buckling problem.

## Code Organization

| File | Description |
|---|---|
| `weak_form.py` | Defines the variational forms for the LSFEM formulation. |
| `solver.py` | Implements the LSFEM Stokes solver. |
| `time_step_loop_refactored.py` | Advances the LSFEM solution in time. |
| `unsteady_lsfem_plotter.py` | Generates plots for time-dependent LSFEM experiments. |
| `galerkin_time_convergence.py` | Implements time-dependent Galerkin simulations and numerical verification experiments. |
| `galerkin_verify_gaussian_scaling.py` | Analyzes Gaussian forcing experiments and verifies kinetic energy scaling. |
| `taylor_hood_validation_code.py` | Computes steady Taylor–Hood reference solutions and kinetic energies. |
| `generate_gaussian_energy_table.py` | Generates comparison tables and plots using transient Galerkin data and steady reference energies. |

## Software Dependencies

The numerical implementations primarily use:

- Python
- FEniCSx (DOLFINx)
- UFL
- Basix
- PETSc
- MPI
- NumPy
- SciPy
- Matplotlib

## Version Control and Reproducibility

Git tags identify specific versions of the code used for numerical verification experiments.

- `gaussian_verification-v1`: Galerkin Gaussian forcing and steady Stokes verification experiments.
- `stokes_verification-v1`: Updated Galerkin and LSFEM verification experiments and code documentation.

## Ongoing and Future Work

- Complete the verification of the time-dependent Stokes solvers.
- Assess the suitability of Galerkin FEM and LSFEM for subsequent optimal control problems.
- Investigate alternating and spatially varying Gaussian forcing.
- Study the influence of viscosity, forcing location, and switching frequency on fluid behavior.
- Develop numerical methods for optimal fluid mixing.
