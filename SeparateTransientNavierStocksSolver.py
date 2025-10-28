from fipy import *
from fipy.terms.term import Term
from fipy.variables.faceGradVariable import _FaceGradVariable
from scipy.sparse._csr import csr_matrix
from fipy import Gmsh2D
import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray
import time
import matplotlib.pyplot as plt
import matplotlib
from typing import List
from NavierStocksSolver import TransientNavierStocksSolver
#matplotlib.use('Agg')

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


def show_variables(variables, current_time_step, base_path="results", time_start = "t reverse u magnitude 2"):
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
         #input()
         #time.sleep(10.0)
         #plt.close()
         plt.savefig(filepath)
         plt.close()  # Закрываем фигуру для экономии памяти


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
        H.matrix[i,i] = 0.0
    
    return H, A, RHS

def get_Hu_div_A(u: CellVariable, A: ndarray, H: csr_matrix, RHS: ndarray):
    """
    Calculates math formula: - (H * u - b) / A
    commentary: b = RHS
    """
    Hu_div_A = CellVariable(mesh=u.mesh, name=f"Hu divided by A for {u.name}")
    Hu_div_A.setValue( - (H * u.value - RHS) / A)
    return Hu_div_A

def apply_boundary_conditions(
        mesh : Gmsh2D,
        xVelocity: CellVariable, yVelocity : CellVariable,
        predicted_velocity_flux : FaceVariable, velocity_flux : FaceVariable,
        pressure : CellVariable,
        wall_names : List[str], 
        pressure_outlets : List[tuple[str, float]], # outlet_name - pressure value
        pressure_inlets : dict[str, float] = None, # inlet_name - pressure value
        velocity_inlets : dict[str, tuple[float, float]] = None # inlet_name - (vx, vy)
):
    # Walls - common section
    for walls_name in wall_names:
        wall_faces = mesh.physicalFaces[walls_name]
        pressure.faceGrad.constrain(0.0, wall_faces)
        xVelocity.constrain(0.0, wall_faces)
        yVelocity.constrain(0.0, wall_faces)
        predicted_velocity_flux.constrain(0.0, wall_faces)
        velocity_flux.constrain(0.0, wall_faces)

    # Outlets - common section
    for outlet_name, outlet_value in pressure_outlets:
        outlet_faces = mesh.physicalFaces[outlet_name]
        pressure.constrain(outlet_value, outlet_faces)
        xVelocity.faceGrad.constrain(0.0, outlet_faces)
        yVelocity.faceGrad.constrain(0.0, outlet_faces)

    # Pressure section
    if pressure_inlets is not None:
        for inlet_name, pressure_value in pressure_inlets.items():
            pressure.constrain(pressure_value, mesh.physicalFaces[inlet_name])
            pressure.faceGrad.constrain(0.0, mesh.physicalFaces[inlet_name])

    # Velocity section
    if velocity_inlets is not None:
        for inlet_name, (vx, vy) in velocity_inlets.items():
            inlet_faces = mesh.physicalFaces[inlet_name]

            # Velocity X section
            xVelocity.constrain(vx, inlet_faces)
            predicted_velocity_flux[0].constrain(vx, inlet_faces)
            velocity_flux[0].constrain(vx, inlet_faces)

            # Velocity Y section
            yVelocity.constrain(vy, inlet_faces)
            predicted_velocity_flux[1].constrain(vy, inlet_faces)
            velocity_flux[1].constrain(vy, inlet_faces)

    return


def main():

    # Initialization
    # Mesh
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\tutorials\\RectMeshTform0")
    mesh = Gmsh2D(r"D:\gmsh-4.13.1-Windows64\tutorials\test.msh")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\testMoreTrUpdated.msh")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\tReverse.msh")
    #mesh = mesh * 1e-9
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\testWithWallsUpdated.msh")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\testWithWallsDetailedUpdated.msh")

    rho_ethanol = 789.0 # кг/м3
    rho_soybean_oil = 929.0 # кг/м3
    mu_ethanol = 1.2e-3 # Па·с
    mu_soybean_oil = 0.06  # Па·с

    density = CellVariable(name="density", mesh=mesh, value=998.2) # water
    #density = CellVariable(name="density", mesh=mesh, value=789.0) # ethanol
    #density = CellVariable(name="density", mesh=mesh, value=929.0) # soybean oil
    #density = CellVariable(name="density", mesh=mesh, value=1.)
    dynamic_viscosity = CellVariable(name="dynamic viscosity", mesh=mesh, value=1.002e-3) # water
    #dynamic_viscosity = CellVariable(name="dynamic viscosity", mesh=mesh, value=1.2e-3) # ethanol
    #dynamic_viscosity = CellVariable(name="dynamic viscosity", mesh=mesh, value=0.06) # soybean oil
    kinematic_viscosity = CellVariable(name="kinematic viscosity", mesh=mesh, value= dynamic_viscosity / density)

    # default relaxation values provided for SIMPLE by fipy team
    #pressureRelaxation = 0.8
    #velocityRelaxation = 0.5

    # default relaxation values provided for SIMPLE by OpenFOAM team
    #pressureRelaxation = 0.3
    velocityRelaxation = 0.7

    g_vector = (0, -9.81)

    pressure = CellVariable(mesh=mesh, name="Pressure", value=0.)
   
    xVelocity = CellVariable(mesh=mesh, name="X velocity", value=0.)
    yVelocity = CellVariable(mesh=mesh, name="Y velocity", value=0.)

    predicted_velocity_flux = FaceVariable(mesh=mesh, rank=1, name="Predicted velocity flux")
    velocity_flux = FaceVariable(mesh=mesh, rank=1, name="Velocity flux")

    apply_boundary_conditions(
        mesh=mesh,
        xVelocity=xVelocity,
        yVelocity=yVelocity,
        predicted_velocity_flux=predicted_velocity_flux,
        velocity_flux=velocity_flux,
        pressure=pressure,
        wall_names=['walls'],
        pressure_outlets=[('outlet', 0.0)],
        pressure_inlets={'inlet1': 300.0, 'inlet2': 300.0},
        #pressure_inlets=None,
        velocity_inlets={'inlet1': (1.0, 0.0),'inlet2': (-1.0, 0.0)}
        #velocity_inlets=None
    )

    volume = CellVariable(mesh=mesh, value=mesh.cellVolumes, name='Volume')
    contr_volume=volume.arithmeticFaceValue

    # Setting velocity components equations without pressure
    xAuBeq = TransientTerm() + PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity)
    yAuBeq = TransientTerm() + PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity)

    # Setting velocity components equations with pressure
    xVelocityEq = TransientTerm() + PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity) - pressure.grad.dot([1., 0.]) / density
    yVelocityEq = TransientTerm() + PowerLawConvectionTerm(coeff=velocity_flux) == DiffusionTerm(coeff=kinematic_viscosity) - pressure.grad.dot([0., 1.]) / density

    viewer = Viewer(vars=(velocity_flux),#(pressure, xVelocity, yVelocity, velocity_flux),
                xmin=0., xmax=mesh.vertexCoords[0].max(), ymin=0., ymax=mesh.vertexCoords[1].max(), colorbar='vertical', scale=10)

    start_iteration_time = time.time()
    current_time = 0
    finish_time = 50
    dt = 0.01

    #alpha = CellVariable(mesh=mesh, name="alpha", value=1.0)
    #alpha.constrain(0.876, mesh.physicalFaces["inlet1"])
    #alpha.constrain(0.124, mesh.physicalFaces["inlet2"])
    #alpha.faceGrad.constrain(0.0, mesh.physicalFaces["outlet"])
    
    # Setting phase distribution equation
    # alphaEq = TransientTerm() + ConvectionTerm(coeff=velocity_flux)

    # Time loop
    while current_time < finish_time:
        
        #ensity.setValue(alpha * rho_soybean_oil + (1 - alpha) * rho_ethanol)
        #dynamic_viscosity.setValue(alpha * mu_soybean_oil + (1 - alpha) * mu_ethanol)
        #kinematic_viscosity.setValue(dynamic_viscosity / density)

        # Get momentum matrix without pressure
        # H and A matrices are equal for both x and y velocity components
        # But RHS are different
        H, A, xRHS = get_H_and_A_and_RHS_from_equation(xAuBeq, xVelocity, underRelaxation=velocityRelaxation, dt=dt)
        _, _, yRHS = get_H_and_A_and_RHS_from_equation(yAuBeq, yVelocity, underRelaxation=velocityRelaxation, dt=dt)

        # Momentum predictor - solve momentum equations with pressure
        #x_residual = xVelocityEq.sweep(var=xVelocity, underRelaxation=velocityRelaxation, dt=dt)
        #y_residual = yVelocityEq.sweep(var=yVelocity, underRelaxation=velocityRelaxation, dt=dt)

        PISO_loop_iteration_count = 3
        PISO_loop_current_iteration = 0

        # PISO loop
        while PISO_loop_current_iteration < PISO_loop_iteration_count:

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
            pressure_corr_residual = pressureCorrectionEq.sweep(var=pressure)
            pressure_corr_RHS = pressureCorrectionEq.RHSvector

            # Momentum corrector
            x_pressure_grad_div_A = mesh.cellVolumes * pressure.grad[0] * one_div_A / density
            y_pressure_grad_div_A = mesh.cellVolumes * pressure.grad[1] * one_div_A / density
            xVelocity.setValue(xHu_div_A - x_pressure_grad_div_A)
            yVelocity.setValue(yHu_div_A - y_pressure_grad_div_A)
            
            PISO_loop_current_iteration += 1

        # Flux corrector
        # Update velocity fluxes including body force - gravity acceleration vector
        velocity_flux[0] = xHu_div_A.arithmeticFaceValue - one_div_A.arithmeticFaceValue * pressure.faceGrad[0] * contr_volume / density.arithmeticFaceValue + contr_volume * g_vector[0] * one_div_A.arithmeticFaceValue
        velocity_flux[1] = yHu_div_A.arithmeticFaceValue - one_div_A.arithmeticFaceValue * pressure.faceGrad[1] * contr_volume / density.arithmeticFaceValue + contr_volume * g_vector[1] * one_div_A.arithmeticFaceValue

        # Решение уравнения переноса alpha-поля
        #alphaEq.solve(var=alpha, dt=dt)
    
        # Обеспечение ограничений для alpha (0 ≤ α ≤ 1)
        #alpha.setValue(numerix.where(alpha.value < 0, 0, alpha.value))
        #alpha.setValue(numerix.where(alpha.value > 1, 1, alpha.value))

        print('sweep:', current_time, #', x residual:', x_residual, \
                                 #', y residual', y_residual, \
                                 ', p residual:', pressure_corr_residual, \
                                 ', continuity:', max(abs(pressure_corr_RHS)))
        
        end_iteration_time = time.time()
        print(f"time for 1 iteration = {end_iteration_time - start_iteration_time}")
        start_iteration_time = time.time()
        viewer.plot()

        #velocityMagnitude = CellVariable(mesh=mesh, name="Velocity Magnitude", value=np.sqrt(xVelocity.value**2 + yVelocity.value**2))
        #variables_to_show = [velocityMagnitude] #, alpha]
        #show_variables(variables_to_show, current_time)

        current_time += dt

def main2():
    # Initialization
    # Mesh
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\tutorials\\RectMeshTform0")
    mesh = Gmsh2D(r"D:\gmsh-4.13.1-Windows64\tutorials\test.msh")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\testMoreTrUpdated.msh")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\tReverse.msh")
    #mesh = mesh * 1e-9
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\testWithWallsUpdated.msh")
    #mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\testModels\\testWithWallsDetailedUpdated.msh")

    density = CellVariable(name="density", mesh=mesh, value=998.2) # water
    #density = CellVariable(name="density", mesh=mesh, value=789.0) # ethanol
    #density = CellVariable(name="density", mesh=mesh, value=929.0) # soybean oil
    #density = CellVariable(name="density", mesh=mesh, value=1.)
    dynamic_viscosity = CellVariable(name="dynamic viscosity", mesh=mesh, value=1.002e-3) # water
    #dynamic_viscosity = CellVariable(name="dynamic viscosity", mesh=mesh, value=1.2e-3) # ethanol
    #dynamic_viscosity = CellVariable(name="dynamic viscosity", mesh=mesh, value=0.06) # soybean oil

    dt = 0.01

    transient_navier_stocks_solver = TransientNavierStocksSolver(
        mesh=mesh,
        density=density,
        dynamic_viscosity=dynamic_viscosity,
        dt=dt,
        show_velocity_field=True,
        include_body_force=False)

    transient_navier_stocks_solver.setup_boundary_conditions(
        wall_names=['walls'],
        pressure_outlets=[('outlet', 0.0)],
        pressure_inlets={'inlet1': 300.0, 'inlet2': 300.0},
        #pressure_inlets=None,
        velocity_inlets={'inlet1': (1.0, 0.0),'inlet2': (-1.0, 0.0)}
        #velocity_inlets=None
    )

    current_time = 0
    finish_time = 50

    while current_time <= finish_time:
        transient_navier_stocks_solver.update(current_time=current_time)
        current_time += dt


start = time.time()
main()
end = time.time()
print("check")
print(start)
print(end)
print(f"whole time = {end - start}")
