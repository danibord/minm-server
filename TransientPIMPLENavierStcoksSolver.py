from fipy import *
from fipy.terms.term import Term
from fipy.variables.faceGradVariable import _FaceGradVariable
from scipy.sparse._csr import csr_matrix
from fipy import Gmsh2D
import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray
import time
from fipy.tools import numerix

COLORMAPS = {
    "Triglycerides": "YlOrBr",      # Желто-коричневая
    "Diglycerides": "Blues",        # Синяя
    "Monglycerides": "Greens",      # Зеленая
    "Ethanol": "Purples",           # Фиолетовая
    "Glycerol": "Reds",             # Красная
    "Biodiesel": "Oranges",         # Оранжевая
    "interface": "gray",            # Серый (для phases_interface)
    "ethanol_phase_distribution": "PuBuGn",      # Голубовато-зеленая
    "tr_phase_distribution": "cividis",           # Контрастная желто-синяя
    "ethanol_phase": "PuBuGn",      # Голубовато-зеленая
    "tr_phase": "cividis"           # Контрастная желто-синяя
}


def show_variables(variables, current_time_step, base_path="results", time_start = "12.92"):
    for var in variables:
         
         # Создаём подпапку с временем запуска
         time_dir = os.path.join(base_path, time_start)
         if not os.path.exists(time_dir):
            os.makedirs(time_dir)
        
         # Создаем папку для переменной
         var_dir = os.path.join(time_dir, var.name.strip())
         if not os.path.exists(var_dir):
            os.makedirs(var_dir)

         # Получение данных сетки
         vertices = var.mesh.vertexCoords.T  # Координаты вершин [N_vertices x 2]
         triangles = var.mesh._cellVertexIDs.T  # Индексы вершин треугольников [N_cells x 3]
         cell_values = var.value  # Значения в ячейках [N_cells]
         
         # Создание графика
         plt.figure(figsize=(10, 10))
         cmap = COLORMAPS.get(var.name.strip(), "viridis")

         vmax = var.value.max()
         if var.name == "Triglycerides" or var.name == "Ethanol" or var.name == "Biodiesel":
             vmax = 0.0001

         # Триангуляционный график
         trip = plt.tripcolor(
            vertices[:, 0],        # x-координаты
            vertices[:, 1],        # y-координаты
            triangles,             # матрица связности
            facecolors=cell_values, # значения для заливки
            shading='flat',        # одно значение на треугольник
            edgecolors='k',        # цвет граней
            linewidth=0.3,         # толщина линий
            cmap=cmap,         # цветовая карта
            vmin=0.,      # Минимальное значение colorbar
            vmax= vmax #0.00001 #var.value.max() #0.000001     # Максимальное значение colorbar
         )
         cbar = plt.colorbar(trip)
         cbar.set_label(f'Значения переменной: {var.name}')
         plt.title(f'Распределение переменной {var.name} на сетке')
         plt.xlabel('X-координата')
         plt.ylabel('Y-координата')
         plt.grid(alpha=0.3)
         plt.tight_layout()

         # Форматируем номер шага с ведущими нулями
         filename =  f"{var.name}_time_{current_time_step:06.5f}.png"
         filepath = os.path.join(var_dir, filename)
         plt.show(block=False)
         input()
         #time.sleep(10.0)
         plt.close()
         #plt.savefig(filepath)
         #plt.close()  # Закрываем фигуру для экономии памяти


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
    print("start")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\tutorials\\RectMeshTform0")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\tutorials\\test.msh")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\testWithWallsUpdated.msh")
    mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\tReverse.msh")

    density = CellVariable(name="density", mesh=mesh, value=998.2)
    #density = CellVariable(name="density", mesh=mesh, value=1.)
    dynamic_viscosity = CellVariable(name="dynamic viscosity", mesh=mesh, value=1.002e-3)
    kinematic_viscosity = CellVariable(name="kinematic viscosity", mesh=mesh, value= dynamic_viscosity / density)
    #kinematic_viscosity = CellVariable(name="kinemtaic viscosity", mesh=mesh, value= 1.0)       
    Ux_init = 0.1     # float or int - it matters for type of data in CellVariables
    Uy_init = 40 
    
    # default relaxation values provided for SIMPLE by fipy team
    #pressureRelaxation = 0.8
    #velocityRelaxation = 0.5

    # default relaxation values provided for SIMPLE by OpenFOAM team
    pressureRelaxation = 0.3 #0.1
    velocityRelaxation = 0.7 #0.3

    g_vector = (0, -9.81)

    # Scalar field init with boundary conditions
    pressure = CellVariable(mesh=mesh, name="Pressure", value=0.)
    pressure.constrain(0.0, mesh.physicalFaces["outlet"])
    pressure.constrain(300.0, mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    pressure.faceGrad.constrain(0.0, mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"] | mesh.physicalFaces["walls"])

    pressure_correction = CellVariable(mesh=mesh, name="Pressure correction", value=0.)
    pressure_correction.constrain(0.0, mesh.physicalFaces["outlet"])
    pressure_correction.constrain(300.0, mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    pressure_correction.faceGrad.constrain(0.0, mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"] | mesh.physicalFaces["walls"])
   
    xVelocity = CellVariable(mesh=mesh, name="X velocity", value=0.)
    xVelocity.constrain(0., mesh.physicalFaces["walls"])
    xVelocity.constrain(0., mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    # xVelocity.constrain(Ux_init, where=mesh.physicalFaces["inlet1"])
    # xVelocity.constrain(-Ux_init, where= mesh.physicalFaces["inlet2"])
    xVelocity.faceGrad.constrain(0., where=mesh.physicalFaces["outlet"])

    yVelocity = CellVariable(mesh=mesh, name="Y velocity", value=0.)
    #yVelocity.constrain(0., where=mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"] | mesh.physicalFaces["walls"])
    yVelocity.constrain(0.0, mesh.physicalFaces["walls"])
    yVelocity.constrain(Uy_init, mesh.physicalFaces["inlet1"])
    yVelocity.constrain(-Uy_init, mesh.physicalFaces["inlet2"])
    yVelocity.faceGrad.constrain(0., where=mesh.physicalFaces["outlet"])

    predicted_velocity_flux = FaceVariable(mesh=mesh, rank=1, name="Predicted velocity flux")
    #predicted_velocity_flux[0].constrain(Ux_init, mesh.physicalFaces["inlet1"])
    #predicted_velocity_flux[0].constrain(-Ux_init, mesh.physicalFaces["inlet2"])
    #predicted_velocity_flux[1].constrain(0., mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    predicted_velocity_flux[0].constrain(0.0, mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    predicted_velocity_flux[1].constrain(Uy_init, mesh.physicalFaces["inlet1"])
    predicted_velocity_flux[1].constrain(-Uy_init, mesh.physicalFaces["inlet2"])
    predicted_velocity_flux.constrain(0.0, where=mesh.physicalFaces["walls"])

    velocity_flux = FaceVariable(mesh=mesh, rank=1, name="Velocity flux")
    # velocity_flux[0].constrain(Ux_init, mesh.physicalFaces["inlet1"])
    # velocity_flux[0].constrain(-Ux_init, mesh.physicalFaces["inlet2"])
    # velocity_flux[1].constrain(0., mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    velocity_flux[0].constrain(0.0, mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    velocity_flux[1].constrain(Uy_init, mesh.physicalFaces["inlet1"])
    velocity_flux[1].constrain(-Uy_init, mesh.physicalFaces["inlet2"])
    velocity_flux.constrain(0.0, where=mesh.physicalFaces["walls"])

    volume = CellVariable(mesh=mesh, value=mesh.cellVolumes, name='Volume')
    contr_volume=volume.arithmeticFaceValue

    # Setting equations without pressure
    xAuBeq = TransientTerm() + PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity)
    yAuBeq = TransientTerm() + PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity)
    #xAuBeq = PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=viscosity)
    #yAuBeq = PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=viscosity)

    # Setting equations with pressure
    xVelocityEq = TransientTerm() + PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity) - pressure.grad.dot([1., 0.]) / density
    yVelocityEq = TransientTerm() + PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity) - pressure.grad.dot([0., 1.]) / density

    #viewer = Viewer(vars=(velocity_flux),#(pressure, xVelocity, yVelocity, velocity_flux),
    #          xmin=0., xmax=1., ymin=0., ymax=1., colorbar='vertical', scale=5)

    viewer = Viewer(vars=(velocity_flux),#(pressure, xVelocity, yVelocity, velocity_flux),
               xmin=0., xmax=600., ymin=0., ymax=300., colorbar='vertical', scale=10)

    current_time = 0
    dt = 0.01
    t_end = 100
    PIMPLE_iterations_max = 50
    PISO_loop_iteration_count = 2
    tolerance = 1e-5

    while current_time < t_end:
        start_iteration_time = time.time()

        PIMPLE_current_iteration = 0
        converged = False
        #print("dt")
        #print(dt)

        while not converged and PIMPLE_current_iteration < PIMPLE_iterations_max: 
            #print("pimple")
            #print(PIMPLE_current_iteration)

            xVelocity_prev = xVelocity.copy()
            yVelocity_prev = yVelocity.copy()

            # Get momentum matrix without pressure
            # H and A matrices are equal for both x and y velocity components
            # But RHS are different
            H, A, xRHS = get_H_and_A_and_RHS_from_equation(xAuBeq, xVelocity, underRelaxation=velocityRelaxation, dt=dt)
            _, _, yRHS = get_H_and_A_and_RHS_from_equation(yAuBeq, yVelocity, underRelaxation=velocityRelaxation, dt=dt)

            # Momentum predictor - solve momentum equations with pressure
            x_residual = xVelocityEq.sweep(var=xVelocity, underRelaxation=velocityRelaxation, dt=dt)
            y_residual = yVelocityEq.sweep(var=yVelocity, underRelaxation=velocityRelaxation, dt=dt)

            PISO_loop_current_iteration = 0

            # PISO loop
            while PISO_loop_current_iteration < PISO_loop_iteration_count:
                #print("PISO")
                #print(PISO_current_iteration)

                # Calculate H(u) / A 
                xHu_div_A = get_Hu_div_A(xVelocity, A, H, xRHS)
                yHu_div_A = get_Hu_div_A(yVelocity, A, H, yRHS)

                # Calculate coeff = 1 / A
                one_div_A = CellVariable(mesh=mesh, value=1./A)

                # Calculate velocity fluxes predictor
                predicted_velocity_flux.value = (xHu_div_A.faceValue, yHu_div_A.faceValue)

                # Solve pressure equation
                pressureCorrectionEq = DiffusionTerm(coeff=one_div_A) == predicted_velocity_flux.divergence
                pressureCorrectionEq.cacheRHSvector()
                pressure_corr_residual = pressureCorrectionEq.sweep(var=pressure_correction)
                pressure_corr_RHS = pressureCorrectionEq.RHSvector

                # Flux corrector
                # Update velocity fluxes including body force - gravity acceleration vector
                velocity_flux[0] = xHu_div_A.arithmeticFaceValue - one_div_A.arithmeticFaceValue * pressure_correction.faceGrad[0] * contr_volume / density.arithmeticFaceValue #+ contr_volume * g_vector[1] * density.faceValue * one_div_A.faceValue
                velocity_flux[1] = yHu_div_A.arithmeticFaceValue - one_div_A.arithmeticFaceValue * pressure_correction.faceGrad[1] * contr_volume / density.arithmeticFaceValue #+ contr_volume * g_vector[1] * density.faceValue * one_div_A.faceValue

                # Pressure under-relaxation
                pressure_delta = pressure_correction - pressure
                pressure.setValue(pressure + pressureRelaxation * pressure_delta)

                # Momentum corrector
                x_pressure_grad_div_A = mesh.cellVolumes * pressure.grad[0] * one_div_A / density
                y_pressure_grad_div_A = mesh.cellVolumes * pressure.grad[1] * one_div_A / density
                xVelocity.setValue(xHu_div_A - x_pressure_grad_div_A)
                yVelocity.setValue(yHu_div_A - y_pressure_grad_div_A)

                PISO_loop_current_iteration += 1

            # Convergence check with usin allclose
            ux_converged = numerix.allclose(xVelocity.value, xVelocity_prev.value, 
                                            atol=tolerance, rtol=tolerance)
            uy_converged = numerix.allclose(yVelocity.value, yVelocity_prev.value, 
                                            atol=tolerance, rtol=tolerance)
                
            converged = ux_converged and uy_converged

            PIMPLE_current_iteration += 1

        print(PIMPLE_current_iteration)

        print('sweep:', current_time, ', x residual:', x_residual, \
                                  ', y residual', y_residual, \
                                  ', p residual:', pressure_corr_residual, \
                                  ', continuity:', max(abs(pressure_corr_RHS)))
        end_iteration_time = time.time()
        print(f"time for 1 iterations = {end_iteration_time - start_iteration_time}")
        start_iteration_time = time.time()
        viewer.plot()
        velocityMagnitude = CellVariable(mesh=mesh, name="Velocity Magnitude", value=np.sqrt(xVelocity.value**2 + yVelocity.value**2))
        variables_to_show = [velocityMagnitude]
        show_variables(variables_to_show, current_time)
        current_time += dt

main()