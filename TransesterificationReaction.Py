from fipy import CellVariable, Gmsh2D, TransientTerm, DiffusionTerm, PowerLawConvectionTerm
from TransientNavierStocksSolver import TransientNavierStocksSolver
import os
#matplotlib.use('Agg')
import matplotlib.pyplot as plt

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


def save_variables(variables, current_time_step, base_path="results", time_start = "12.97"):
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
            vmax=vmax #0.00001 #var.value.max() #0.000001     # Максимальное значение colorbar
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
         plt.savefig(filepath)
         plt.close()  # Закрываем фигуру для экономии памяти


def main():
    # Initialization
    # Mesh
    mesh = Gmsh2D(r"D:\\gmsh-4.13.1-Windows64\\tutorials\\test.msh")

    density = CellVariable(name="Density", value=1.0, mesh=mesh)
    #density = CellVariable(name="density", mesh=mesh, value=929.0) # soybean oil
    #density.constrain(0.0, where=mesh.physicalFaces["walls"] | mesh.physicalFaces["outlet"])
    #density.faceGrad.constrain(0.0, where=mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    
    #viscosity = CellVariable(name="Viscosity", value=1.0, mesh=mesh)
    #viscosity.constrain(0.0, where=mesh.physicalFaces["walls"] | mesh.physicalFaces["outlet"])
    #viscosity.faceGrad.constrain(0.0, where=mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])

    dynamic_viscosity = CellVariable(name="dynamic viscosity", mesh=mesh, value=0.06) # soybean oil
    kinematic_viscosity = CellVariable(name="kinematic viscosity", mesh=mesh, value= dynamic_viscosity / density)
    kinematic_viscosity.setValue(1.0) 
   

    sum_concentration = CellVariable(name="Sum concentration", value=1.0, mesh=mesh)

    dt = 0.001
    u_init = {"inlet1": 30.0, "inlet2": 30.0}
    
    transient_navier_stocks_solver = TransientNavierStocksSolver(mesh=mesh, u_init=u_init, density=density, kinematic_viscosity=kinematic_viscosity, dt=dt)

    triglycerides = CellVariable(name="Triglycerides", value=1.0, mesh=mesh)
    triglycerides.faceValue.constrain(1.0, where=mesh.physicalFaces["inlet1"])
    triglycerides.constrain(0.0, where=mesh.physicalFaces["inlet2"] | mesh.physicalFaces["walls"])
    triglycerides.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    diglycerides = CellVariable(name="Diglycerides", value=0., mesh=mesh)
    diglycerides.constrain(0.0, where=mesh.physicalFaces["walls"] | mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    diglycerides.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    monoglycerides = CellVariable(name="Monglycerides", value=0., mesh=mesh)
    monoglycerides.constrain(0.0, where=mesh.physicalFaces["walls"] | mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    monoglycerides.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    ethanol = CellVariable(name="Ethanol", value=0., mesh=mesh)
    ethanol.faceValue.constrain(1.0, where=mesh.physicalFaces["inlet2"])
    ethanol.constrain(0.0, where=mesh.physicalFaces["inlet1"] | mesh.physicalFaces["walls"])
    ethanol.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    glycerol = CellVariable(name="Glycerol", value=0., mesh=mesh)
    glycerol.constrain(0.0, where=mesh.physicalFaces["walls"] | mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    glycerol.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    biodiesel = CellVariable(name="Biodiesel", value=0., mesh=mesh)
    biodiesel.constrain(0.0, where=mesh.physicalFaces["walls"] | mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    biodiesel.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    interface_min_val = 0.45
    interface_max_val = 0.55
    phases_interface = CellVariable(name="interface", value=0., mesh=mesh)
    ethanol_phase = CellVariable(name="ethanol_phase", value=0.0, mesh=mesh)
    tr_phase = CellVariable(name="tr_phase", value=0.0, mesh=mesh)
    ethanol_phase_distribution = CellVariable(name="ethanol_phase_distribution", value=0.0, mesh=mesh)
    ethanol_phase_distribution.setValue(1, where=(ethanol_phase .value >= interface_max_val))

    tr_phase_distribution = CellVariable(name="tr_phase_distribution", value=0.0, mesh=mesh)
    tr_phase_distribution.setValue(1, where=(tr_phase.value >= interface_max_val))

    variables_to_save = [
    triglycerides, 
    diglycerides,
    monoglycerides,
    ethanol,
    glycerol,
    biodiesel,
    phases_interface,
    ethanol_phase_distribution,
    tr_phase_distribution,
    ]

    tCDRequation = TransientTerm() == (
                    DiffusionTerm(1.0) #* tr_phase_distribution) 
                    - PowerLawConvectionTerm(transient_navier_stocks_solver.velocity_flux) #* tr_phase_distribution.faceValue)
                    + (-2.45e-1 * triglycerides * ethanol + 8.65e-11 * biodiesel * diglycerides) * phases_interface
                    )

    dCDRequation = TransientTerm() == (
                    DiffusionTerm(1.2e-9) #* tr_phase_distribution) 
                    - PowerLawConvectionTerm(transient_navier_stocks_solver.velocity_flux)# * tr_phase_distribution.faceValue)
                    + (2.45e-1 * triglycerides * ethanol - 8.65e-11 * biodiesel * diglycerides 
                       -1.22e-1 * diglycerides * ethanol + 3.75e-2 * biodiesel * monoglycerides) * phases_interface
                    )
    
    mCDRequation = TransientTerm() == (
                    DiffusionTerm(1.2e-9) #* tr_phase_distribution) 
                    - PowerLawConvectionTerm(transient_navier_stocks_solver.velocity_flux)# * tr_phase_distribution.faceValue)
                    + (1.22e-1 * diglycerides * ethanol - 3.75e-2 * biodiesel * monoglycerides
                       -5.37e-2 * monoglycerides * ethanol + 1.26e-2 * biodiesel * glycerol) * phases_interface
                    )
    
    etCDRequation = TransientTerm() == (
                    DiffusionTerm(1.0) #* ethanol_phase_distribution) 
                    - PowerLawConvectionTerm(transient_navier_stocks_solver.velocity_flux) #* ethanol_phase_distribution.faceValue)
                    + (-2.45e-1 * triglycerides * ethanol + 8.65e-11 * biodiesel * diglycerides 
                       -1.22e-1 * diglycerides * ethanol + 3.75e-2 * biodiesel * monoglycerides
                       -5.37e-2 * monoglycerides * ethanol + 1.26e-2 * biodiesel * glycerol ) * phases_interface
                    )
    
    glCDRequation = TransientTerm() == (
                    DiffusionTerm(3.5e-9) #* ethanol_phase_distribution) 
                    - PowerLawConvectionTerm(transient_navier_stocks_solver.velocity_flux) #* ethanol_phase_distribution.faceValue)
                     + (5.37e-2 * monoglycerides * ethanol - 1.26e-2 * biodiesel * glycerol) * phases_interface
                    )
    

    bCDRequation = TransientTerm() == (
                    DiffusionTerm(2.4e-9) #* tr_phase_distribution) 
                    - PowerLawConvectionTerm(transient_navier_stocks_solver.velocity_flux) #* tr_phase_distribution.faceValue)
                    + (2.45e-1 * triglycerides * ethanol - 8.65e-11 * biodiesel * diglycerides 
                       + 1.22e-1 * diglycerides * ethanol - 3.75e-2 * biodiesel * monoglycerides
                       + 5.37e-2 * monoglycerides * ethanol - 1.26e-2 * biodiesel * glycerol)
                    )


    current_time = 0.0
    finish_time = 10

    while current_time <= finish_time:
        save_variables(variables_to_save, current_time)
        sum_concentration.setValue(triglycerides.value + diglycerides.value + monoglycerides.value + ethanol.value + glycerol.value + biodiesel.value)
        tr_phase.setValue((triglycerides.value + diglycerides.value  + monoglycerides.value  + biodiesel.value ) / sum_concentration.value )
        ethanol_phase.setValue((ethanol.value + glycerol.value) / sum_concentration.value)
        #density.setValue((triglycerides.value * 900.0 + diglycerides.value * 915.0 + monoglycerides.value * 915.0 + ethanol.value * 789.0 + glycerol.value * 1260.00 + biodiesel.value * 910.00) / sum_concentration)
        #viscosity.setValue((triglycerides.value *  0.06 + diglycerides.value * 0.05 + monoglycerides.value * 0.04 + ethanol.value * 0.0012 + glycerol.value * 1.5 + biodiesel.value * 0.006) / sum_concentration)
        ethanol_phase_distribution.setValue(0)
        ethanol_phase_distribution.setValue(1, where=(ethanol_phase.value >= interface_max_val))
        tr_phase_distribution.setValue(0)
        tr_phase_distribution.setValue(1, where=(tr_phase.value >= interface_max_val))
        phases_interface.setValue(0.0)
        phases_interface.setValue(1, where=(tr_phase.value >= interface_min_val)
                         & (tr_phase.value <= interface_max_val))


        transient_navier_stocks_solver.update(current_time=current_time)

        tCDRequation.sweep(var=triglycerides, dt=dt)
        dCDRequation.sweep(var=diglycerides, dt=dt)
        mCDRequation.sweep(var=monoglycerides, dt=dt)
        etCDRequation.sweep(var=ethanol, dt=dt)
        glCDRequation.sweep(var=glycerol, dt=dt)
        bCDRequation.sweep(var=biodiesel, dt=dt)

        current_time += dt

    save_variables(variables_to_save, current_time)
    
    return 

main()