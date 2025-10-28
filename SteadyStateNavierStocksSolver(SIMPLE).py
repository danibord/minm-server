from fipy import *
from fipy.terms.term import Term
from scipy.sparse._csr import csr_matrix
from fipy import Gmsh2D
from numpy import ndarray
from typing import Dict
import time


def get_H_and_A_and_RHS_from_equation(
        equation: Term, field: CellVariable, dt: float=None, underRelaxation: float=0, boundaryConditions=()):
    """
    Calculates matrices for Navier-Stokes correction equations: H, A, RHS
    """
    equation.cacheMatrix()
    equation.cacheRHSvector()

    solver = equation._prepareLinearSystem(var=field, dt=dt, boundaryConditions=boundaryConditions, solver=None)
    if underRelaxation != 0:
        solver._applyUnderRelaxation(underRelaxation=underRelaxation)
    
    equation_matrix = equation.matrix
    RHS = equation.RHSvector
    A = equation_matrix.takeDiagonal()
    
    H = equation_matrix.copy()
    for i in range(len(A)):
        H.matrix[i,i] = 0 
    
    return H, A, RHS

def get_Hu_div_A(u: CellVariable, A: ndarray, H: csr_matrix, RHS: ndarray):
    """
    Calculates math formula: - (H * u - b) / A
    commentary: b = RHS
    """
    Hu_div_A = CellVariable(mesh=u.mesh, name=f"Hu divided by A for {u.name}")
    Hu_div_A.setValue( - (H * u.value - RHS) / A)
    return Hu_div_A

def main():
    # Initialization
    # Mesh
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\tutorials\\RectMeshTform0")
    mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\tutorials\\test.msh")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\testWithWallsUpdated.msh")

    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\testMoreTrUpdated.msh")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\testWithWallsUpdated.msh")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\tutorials\\testMoreUpdated.msh")

    density = CellVariable(name="density", mesh=mesh, value=998.2)
    #density = CellVariable(name="density", mesh=mesh, value=1.)
    dynamic_viscosity = CellVariable(name="dynamic viscosity", mesh=mesh, value=1.002e-3)
    kinematic_viscosity = CellVariable(name="kinemtaic viscosity", mesh=mesh, value= dynamic_viscosity / density)
    #kinematic_viscosity = CellVariable(name="kinemtaic viscosity", mesh=mesh, value= 1.0)    
    Ux_init = 0.1    # float or int - it matters for type of data in CellVariables
    g_vector = (0, -9.81)

    # default relaxation values provided for SIMPLE by OpenFOAM team
    pressureRelaxation = 0.3 #0.1
    velocityRelaxation = 0.7 #0.3

    # Scalar field init with boundary conditions
    pressure = CellVariable(mesh=mesh, name="Pressure", value=0.)
    pressure.constrain(0.0, mesh.physicalFaces["outlet"])
    pressure.constrain(300.0, mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    pressure.faceGrad.constrain(0.0, mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"] | mesh.physicalFaces["walls"])
    #pressure.constrain(0.0, mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])

    pressure_correction = CellVariable(mesh=mesh, name="Pressure correction", value=0.)
    pressure_correction.constrain(0.0, mesh.physicalFaces["outlet"])
    pressure_correction.constrain(300.0, mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    pressure_correction.faceGrad.constrain(0.0, mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"] | mesh.physicalFaces["walls"])

    xVelocity = CellVariable(mesh=mesh, name="X velocity", value=0.)
    xVelocity.constrain(0., mesh.physicalFaces["walls"])
    xVelocity.constrain(Ux_init, where=mesh.physicalFaces["inlet1"])
    xVelocity.constrain(-Ux_init, where= mesh.physicalFaces["inlet2"])
    xVelocity.faceGrad.constrain(0., where=mesh.physicalFaces["outlet"])

    yVelocity = CellVariable(mesh=mesh, name="Y velocity", value=0.)
    yVelocity.constrain(0., where=mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"] | mesh.physicalFaces["walls"])
    yVelocity.faceGrad.constrain(0., where=mesh.physicalFaces["outlet"])

    predicted_velocity_flux = FaceVariable(mesh=mesh, rank=1, name="Predicted velocity flux")
    predicted_velocity_flux[0].constrain(Ux_init, mesh.physicalFaces["inlet1"])
    predicted_velocity_flux[0].constrain(-Ux_init, mesh.physicalFaces["inlet2"])
    predicted_velocity_flux[1].constrain(0., mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    predicted_velocity_flux.constrain(0.0, where=mesh.physicalFaces["walls"])

    velocity_flux = FaceVariable(mesh=mesh, rank=1, name="Velocity flux")
    velocity_flux[0].constrain(Ux_init, mesh.physicalFaces["inlet1"])
    velocity_flux[0].constrain(-Ux_init, mesh.physicalFaces["inlet2"])
    velocity_flux[1].constrain(0., mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    velocity_flux.constrain(0.0, where=mesh.physicalFaces["walls"])

    volume = CellVariable(mesh=mesh, value=mesh.cellVolumes, name='Volume')
    contr_volume=volume.faceValue

    # Setting equations without pressure
    xAuBeq = PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity)
    yAuBeq = PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity)

    # Setting equations with pressure
    xVelocityEq = PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity) - pressure.grad.dot([1., 0.]) / density
    yVelocityEq = PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity) - pressure.grad.dot([0., 1.]) / density

    current_iteration = 0
    iteration_count = 10000

    viewer = Viewer(vars=(velocity_flux),#(pressure, xVelocity, yVelocity, velocity_flux),
               xmin=0., xmax=1., ymin=0., ymax=1., colorbar='vertical', scale=1)

    while current_iteration < iteration_count:
        
        # Get momentum matrix without pressure
        # H and A matrices are equal for both x and y velocity components
        # But RHS are different
        H, A, xRHS = get_H_and_A_and_RHS_from_equation(xAuBeq, xVelocity, underRelaxation=velocityRelaxation)
        _, _, yRHS = get_H_and_A_and_RHS_from_equation(yAuBeq, yVelocity, underRelaxation=velocityRelaxation)

        # Momentum predictor - solve momentum equations with pressure
        x_residual = xVelocityEq.sweep(var=xVelocity, underRelaxation=velocityRelaxation)
        y_residual = yVelocityEq.sweep(var=yVelocity, underRelaxation=velocityRelaxation)

        # Calculate H(u) / A 
        xHu_div_A = get_Hu_div_A(xVelocity, A, H, xRHS)
        yHu_div_A = get_Hu_div_A(yVelocity, A, H, yRHS)

        # Calculate coeff = 1 / A
        one_div_A = CellVariable(mesh=mesh, value=1./A)

        # Calculate velocity fluxes predictor
        predicted_velocity_flux.value = (xHu_div_A.faceValue, yHu_div_A.faceValue)

        # Solve pressure equation
        pressureCorrectionEq = DiffusionTerm(coeff=one_div_A) - predicted_velocity_flux.divergence
        pressureCorrectionEq.cacheRHSvector()
        pressure_corr_residual = pressureCorrectionEq.sweep(var=pressure_correction)
        pressure_corr_RHS = pressureCorrectionEq.RHSvector
        
        # Flux corrector
        # Update velocity fluxes including body force - gravity acceleration vector
        velocity_flux[0] = xHu_div_A.faceValue - one_div_A.faceValue * pressure.faceGrad[0] * contr_volume / density.faceValue #+ contr_volume * g_vector[0] * density.faceValue * one_div_A.faceValue
        velocity_flux[1] = yHu_div_A.faceValue - one_div_A.faceValue * pressure.faceGrad[1] * contr_volume / density.faceValue #+ contr_volume * g_vector[1] * density.faceValue * one_div_A.faceValue

        # Pressure under-relaxation
        pressure_delta = pressure_correction - pressure
        pressure.setValue(pressure + pressureRelaxation * pressure_delta)

        # Momentum corrector
        x_pressure_grad_div_A = mesh.cellVolumes * pressure.grad[0] * one_div_A / density
        y_pressure_grad_div_A = mesh.cellVolumes * pressure.grad[1] * one_div_A / density
        xVelocity.setValue(xHu_div_A - x_pressure_grad_div_A)
        yVelocity.setValue(yHu_div_A - y_pressure_grad_div_A)

        print('sweep:', current_iteration, ', x residual:', x_residual, \
                                 ', y residual', y_residual, \
                                 ', p residual:', pressure_corr_residual, \
                                 ', continuity:', max(abs(pressure_corr_RHS)))
        viewer.plot()

        current_iteration += 1
        print(current_iteration)

main()