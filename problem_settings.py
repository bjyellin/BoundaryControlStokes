"""
Shared Configuration for the Stokes LSFEM Solvers

Purpose:
    Define shared default parameters for the velocity-vorticity-
    pressure least-squares finite element formulation.

Configuration:
    mu:
        Fluid viscosity.

    weighted:
        Boolean flag selecting the weighted or unweighted
        least-squares formulation.

    Stokes_Problem:
        Default instance of LSFEMStokesVorticityPressureClass.
        No specific mathematical test problem is selected here.

    weight_str:
        String identifying the selected least-squares formulation.

    snapshots:
        Boolean flag indicating whether snapshot output is enabled
        in code that uses this setting.

Dependencies:
    LSFEMStokesVorticityPressure.py

Usage:
    Import the required configuration parameters into the
    appropriate Stokes solver or experiment driver.

    This module does not independently perform simulations.
"""

from LSFEMStokesVorticityPressure import LSFEMStokesVorticityPressureClass

mu=1
weighted = True
Stokes_Problem = LSFEMStokesVorticityPressureClass(
    mu=mu,
    weighted=weighted
)

if Stokes_Problem.weighted == 1:
    weight_str = "weighted"
else:
    weight_str = "unweighted"

snapshots = True

# LSFEMStokesVorticityPressure.traction_g = _traction_g