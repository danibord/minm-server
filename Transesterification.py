from fipy import CellVariable, Gmsh2D, TransientTerm, DiffusionTerm, PowerLawConvectionTerm
from fipy.terms.binaryTerm import _BinaryTerm
from NavierStocksSolver import NavierStocksSolver
from scipy.interpolate import griddata
import numpy as np
import os
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')

COLORMAPS = {
    "Triglycerides": "YlOrBr",      # Желто-коричневая
    "Diglycerides": "Blues",        # Синяя
    "Monoglycerides": "Greens",      # Зеленая
    "Ethanol": "Purples",           # Фиолетовая
    "Glycerol": "Reds",             # Красная
    "Biodiesel": "Oranges",         # Оранжевая
    "Interface": "gray",            # Серый (для phases_interface)
    "Eth_phase_distribution": "PuBuGn",      # Голубовато-зеленая
    "Tr_phase_distribution": "cividis",           # Контрастная желто-синяя
    "Eth_phase": "PuBuGn",      # Голубовато-зеленая
    "Tr_phase": "cividis"           # Контрастная желто-синяя
}


run_name = "traverse_5k_b_6_1"

def save_variables(variables, current_time_step, base_path="results"):
    for var in variables:
         
         # Создаём подпапку с временем запуска
         run_dir = os.path.join(base_path, run_name)
         if not os.path.exists(run_dir):
            os.makedirs(run_dir)
        
         # Создаем папку для переменной
         var_dir = os.path.join(run_dir, var.name.strip())
         if not os.path.exists(var_dir):
            os.makedirs(var_dir)

         # Получение данных сетки
         vertices = var.mesh.vertexCoords.T  # Координаты вершин [N_vertices x 2]
         triangles = var.mesh._cellVertexIDs.T  # Индексы вершин треугольников [N_cells x 3]
         cell_values = var.value  # Значения в ячейках [N_cells]
         
         # Создание графика
         plt.figure(figsize=(20, 10))
         cmap = COLORMAPS.get(var.name.strip(), "viridis")

         vmax = var.value.max()
         #if var.name == "Triglycerides" or var.name == "Ethanol" or var.name == "Biodiesel":
         #    vmax = 0.0001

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

         # Форматируем номер шага с ведущими нулямиhttps://www.perplexity.ai/
         filename =  f"{var.name}_time_{current_time_step:06.5f}.png"
         filepath = os.path.join(var_dir, filename)
         plt.show(block=False)
         #input()
         #time.sleep(10.0)
         #plt.close()
         plt.savefig(filepath)
         plt.close()  # Закрываем фигуру для экономии памяти


def plot_cellvariable_surface(cellVariable, current_time_step=0, base_path="results"):

    # x_coords = cellVariable.mesh.cellCenters[0]
    # y_coords = cellVariable.mesh.cellCenters[1]
    # z_values = cellVariable.value

    # # Создание регулярной сетки для интерполяции
    # x_min, x_max = x_coords.min(). x_coords.max()
    # y_min, y_max = y_coords.min(). y_coords.max()

    # # Адаптивное разрешение в зависимости от размера области
    # resolution = min(100, max(50, int(len(x_coords)**0.5)))
    # xi = np.linspace(x_min, x_max, resolution)
    # yi = np.linspace(y_min, y_max, resolution)
    # xmi, ymi = np.meshgrid(xi, yi)

    # try:
    #     zmi = griddata((x_coords, y_coords), z_values, (xmi, ymi), method='linear')
    #     # Заполнение NaN значаний мтеодом ближайшего соседа
    #     mask = np.isnan(zmi)
    #     if mask.any():
    #         zmi_filled = griddata((x_coords, y_coords), z_values, (xmi, ymi), method='near')
    #         zmi[mask] = zmi_filled[mask]
    # except:
    #     # Если линейная интерполяция не србаотала, делаем кубичесскую 
    #     zmi = griddata((x_coords, y_coords), z_values, (xmi, ymi), method='cubic')

    # # Создание графика поверхности
    # fig = plt.figure(figsize=(15, 11))
    # ax = fig.add_subplot(111, projection="3d")
    # cmap = COLORMAPS.get(cellVariable.name.strip(), "viridis")

    # surface = ax.plot_surface(xmi, ymi, zmi, cmap=cmap, alpha=0.9, antialiased=True, linewidth=1, rcount=50, ycount=50)

    # # Добавление контурных линий на нижнюю плоскость
    # #contours = ax.contour(xmi, ymi, zmi, zdir='z', offset=zmi.min(), cmap=cmap, alpha=0.6)

    # # Настройка осей
    # ax.set_xlabel('X координата (мкм)', fontsize=12)
    # ax.set_ylabel('Y координата (мкм)', fontsize=12)
    # ax.set_zlabel(f'Концентрация {cellVariable.name}', fontsize=12)
    # ax.set_title(f'3D Surface: {cellVariable.name} (t = {current_time_step:.3f})', 
    #                 fontsize=14, pad=20)

    # # Цветовая шкала
    # colorbar = plt.colorbar(surface, ax=ax, shrink=0.6, aspect=20, pad=0.1)
    # colorbar.set_label(f'Концентрация {cellVariable.name}', fontsize=11)

    # # Настройка внешнего вида
    # ax.view_init(elev=25, azim=45)

    # plt.tight_layout()

    """
    Строит 3D-сёрфейс график для CellVariable var
    по центрам ячеек расчетной сетки.
    """
    # Получаем координаты центров ячеек
    centers = cellVariable.mesh.cellCenters  # shape: (2, N_cells)
    x = centers[0]  # x-координаты центров
    y = centers[1]  # y-координаты центров
    z = cellVariable.value    # значения переменной (концентрации)

    fig = plt.figure(figsize=(16, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # График поверхности: удобнее использовать для нерегулярного меща scatter
    #surf = ax.plot_trisurf(x, y, z, cmap = COLORMAPS.get(cellVariable.name.strip(), "viridis"), linewidth=0.1, antialiased=True)
    scatter = ax.scatter(x, y, z, c=z, cmap=COLORMAPS.get(cellVariable.name.strip(), "viridis"), marker='o')
    #fig.colorbar(surf, shrink=0.5, aspect=5, label=f'Значения: {cellVariable.name}')
    fig.colorbar(scatter, shrink=0.5, aspect=5, label=f'Значения: {cellVariable.name}')

    
    ax.set_title(f'Распределение {cellVariable.name} в объеме микрореактора')
    ax.set_xlabel('X (мкм)')
    ax.set_ylabel('Y (мкм)')
    ax.set_zlabel(f'Концентрация {cellVariable.name}')

    # # Сохранение
    # Создаём подпапку с временем запуска
    run_dir = os.path.join(base_path, run_name)
    if not os.path.exists(run_dir):
            os.makedirs(run_dir)

    filename = f"{cellVariable.name}_3D_scatter_time_{current_time_step:06.3f}.png"
    surface_dir = os.path.join(run_dir, f"{cellVariable.name}_3D_scatter")
    if not os.path.exists(surface_dir):
            os.makedirs(surface_dir)

    filepath = os.path.join(surface_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()



# Файлы моделей
mesh_files = {
    'test' : r"D:\gmsh-4.13.1-Windows64\tutorials\test.msh",
    #r"D:\gmsh-4.13.1-Windows64\tutorials\RectMeshTform0",
    #r"D:\gmsh-4.13.1-Windows64\testModels\testMoreTrUpdated.msh",
    'treverse' : r"D:\gmsh-4.13.1-Windows64\testModels\tReverse.msh",
    'treverse6' : r"D:\gmsh-4.13.1-Windows64\testModels\tReverse — 6Updated.msh",
    'tlong-d' : r"D:\\gmsh-4.13.1-Windows64\\testModels\\tlong-d-upd.msh",
    'tlong' : r"D:\\gmsh-4.13.1-Windows64\\testModels\\tlong-upd.msh",
    'tlong-l' : r"D:\\gmsh-4.13.1-Windows64\\testModels\\tlong-l-upd.msh",
    'red2' : r"D:\gmsh-4.13.1-Windows64\testModels\tlong — red2-upd.msh",
    'treverse5k' : r"D:\gmsh-4.13.1-Windows64\testModels\tReverse-5k.msh"

    #r"D:\gmsh-4.13.1-Windows64\testModels\testWithWallsUpdated.msh",
    #r"D:\gmsh-4.13.1-Windows64\testModels\testWithWallsDetailedUpdated.msh"
}

# Плотности (kg/m^3)
densities = {
    "Ethanol": 789.0,
    "Triglycerides": 916.0,
    "Diglycerides": 950.0,
    "Monoglycerides": 980.0,
    "Biodiesel": 875.0,
    "Glycerol": 1261.0
}

# Динамические вязкости (Pa·s)
viscosities = {
    "Ethanol": 1.144e-3,
    "Triglycerides": 5.20e-2,
    "Diglycerides": 1.50e-2,
    "Monoglycerides": 2.50e-2,
    "Biodiesel": 4.40e-3,
    "Glycerol": 1.200
}

interface_min_val = 0.45
interface_max_val = 0.55

def update_phase_distribution(
        phase : CellVariable,
        phase_distribution : CellVariable,
        phase_min_value : float):
    
    phase_distribution.setValue(0.0)
    phase_distribution.setValue(1.0, where=(phase.value >= phase_min_value))

def update_phase_interface(
        phase_interface : CellVariable,
        key_phase : CellVariable
):
    phase_interface.setValue(0.0)
    phase_interface.setValue(1.0, where=(key_phase.value >= interface_min_val)
                                    & (key_phase.value <= interface_max_val))


def calculate_interface_area(phase_interface):
    """
    Расчет площади границы раздела фаз
    
    Parameters:
    phase_interface: CellVariable с значениями 0 или 1
    mesh: сетка FiPy
    
    Returns:
    float: общая площадь интерфейса
    """
    # Маска для ячеек интерфейса
    interface_mask = (phase_interface.value == 1.0)
    
    # Суммирование объемов/площадей ячеек интерфейса
    interface_area = phase_interface.mesh.cellVolumes[interface_mask].sum()
    
    return interface_area


def run_model():
    mesh = Gmsh2D(mesh_files["treverse5k"])
    
    # Physical fields initialization
    # Microreactor full with soybean oil before start of the modeling
    density = CellVariable(name="Density", value=densities["Triglycerides"], mesh=mesh)
    dynamic_viscosity = CellVariable(name="Dynamic viscosity", value=viscosities["Triglycerides"], mesh=mesh)
    kinematic_viscosity = CellVariable(name="Kinematic viscosity", mesh=mesh, value= dynamic_viscosity / density)
    dt = 0.01

    # Transient Navier-Stocks solver initialization
    navier_stocks_solver = NavierStocksSolver(
        mesh=mesh,
        density=density,
        dynamic_viscosity=dynamic_viscosity,
        kinematic_viscosity=kinematic_viscosity,
        dt=dt,
        include_momentum_predictor=False,
        show_velocity_field=False,
        include_body_force=True,
        PISO_loop_iteration_count=3,
        debug_eq_matrix=False,
        log_file_name="traverse_5k_b_6_1.txt",
        #matrix_error_threshold=1e-3
        #PIMPLE_iterations_count=2
    )
    
    navier_stocks_solver.setup_boundary_conditions(
        wall_names=['walls'],
        pressure_outlets=[('outlet', 0.0)],
        #pressure_inlets={'inlet1': 40000.0, 'inlet2': 50000.0},
        #pressure_inlets=None,
        velocity_inlets={'inlet1': (0.0, 200.0),'inlet2': (0.0, -181.3)}
        #velocity_inlets=None
    )
    
    # Concentrations initialization
    triglycerides = CellVariable(name="Triglycerides", value=0.0, mesh=mesh)
    triglycerides.constrain(1.0, where=mesh.physicalFaces["inlet1"])
    triglycerides.constrain(0.0, where=mesh.physicalFaces["inlet2"] | mesh.physicalFaces["walls"])
    triglycerides.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    ethanol = CellVariable(name="Ethanol", value=1.0, mesh=mesh)
    ethanol.constrain(1.0, where=mesh.physicalFaces["inlet2"])
    ethanol.constrain(0.0, where=mesh.physicalFaces["inlet1"] | mesh.physicalFaces["walls"])
    ethanol.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    diglycerides = CellVariable(name="Diglycerides", value=0.0, mesh=mesh)
    diglycerides.constrain(0.0, where=mesh.physicalFaces["walls"] | mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    diglycerides.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    monoglycerides = CellVariable(name="Monglycerides", value=0.0, mesh=mesh)
    monoglycerides.constrain(0.0, where=mesh.physicalFaces["walls"] | mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    monoglycerides.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    glycerol = CellVariable(name="Glycerol", value=0.0, mesh=mesh)
    glycerol.constrain(0.0, where=mesh.physicalFaces["walls"] | mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    glycerol.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    biodiesel = CellVariable(name="Biodiesel", value=0.0, mesh=mesh)
    biodiesel.constrain(0.0, where=mesh.physicalFaces["walls"] | mesh.physicalFaces["inlet1"] | mesh.physicalFaces["inlet2"])
    biodiesel.faceGrad.constrain(0.0, where=mesh.physicalFaces["outlet"])

    sum_concentration = CellVariable(name="Sum concentration", value=0.0, mesh=mesh)

    # Phase distribution fields initialization
    tr_phase = CellVariable(name="Tr_phase", value=0.0, mesh=mesh)
    eth_phase = CellVariable(name="Eth_phase", value=0.0, mesh=mesh)
    eth_phase_distribution = CellVariable(name="Eth_phase_distribution", value=0.0, mesh=mesh)
    tr_phase_distribution = CellVariable(name="Tr_phase_distribution", value=0.0, mesh=mesh)
    phase_interface = CellVariable(name="Interface", value=0.0, mesh=mesh)

    variables_to_save = [
    triglycerides, 
    diglycerides,
    monoglycerides,
    ethanol,
    glycerol,
    biodiesel,
    phase_interface,
    eth_phase_distribution,
    tr_phase_distribution,
    ]

    # Transesterefication reaction equations initialization
    # rate coefficients from Richard article https://doi.org/10.1016/j.ces.2012.10.014
    tCDRequation = TransientTerm() == (
                    DiffusionTerm(1.0)
                    - PowerLawConvectionTerm(navier_stocks_solver.velocity_flux)
                    + (-2.45e-1 * triglycerides * ethanol + 8.65e-11 * biodiesel * diglycerides) * phase_interface
                    )
    print(type(tCDRequation))

    dCDRequation = TransientTerm() == (
                    DiffusionTerm(1.2e-9)
                    - PowerLawConvectionTerm(navier_stocks_solver.velocity_flux)
                    + (2.45e-1 * triglycerides * ethanol - 8.65e-11 * biodiesel * diglycerides 
                       -1.22e-1 * diglycerides * ethanol + 3.75e-2 * biodiesel * monoglycerides) * phase_interface
                    )
    
    mCDRequation = TransientTerm() == (
                    DiffusionTerm(1.2e-9)
                    - PowerLawConvectionTerm(navier_stocks_solver.velocity_flux)
                    + (1.22e-1 * diglycerides * ethanol - 3.75e-2 * biodiesel * monoglycerides
                       -5.37e-2 * monoglycerides * ethanol + 1.26e-2 * biodiesel * glycerol) * phase_interface
                    )
    
    etCDRequation = TransientTerm() == (
                    DiffusionTerm(1.0)
                    - PowerLawConvectionTerm(navier_stocks_solver.velocity_flux)
                    + (-2.45e-1 * triglycerides * ethanol + 8.65e-11 * biodiesel * diglycerides 
                       -1.22e-1 * diglycerides * ethanol + 3.75e-2 * biodiesel * monoglycerides
                       -5.37e-2 * monoglycerides * ethanol + 1.26e-2 * biodiesel * glycerol ) * phase_interface
                    )
    
    glCDRequation = TransientTerm() == (
                    DiffusionTerm(3.5e-9)
                    - PowerLawConvectionTerm(navier_stocks_solver.velocity_flux)
                     + (5.37e-2 * monoglycerides * ethanol - 1.26e-2 * biodiesel * glycerol) * phase_interface
                    )
    
    bCDRequation = TransientTerm() == (
                    DiffusionTerm(2.4e-9)
                    - PowerLawConvectionTerm(navier_stocks_solver.velocity_flux)
                    + (2.45e-1 * triglycerides * ethanol - 8.65e-11 * biodiesel * diglycerides 
                       + 1.22e-1 * diglycerides * ethanol - 3.75e-2 * biodiesel * monoglycerides
                       + 5.37e-2 * monoglycerides * ethanol - 1.26e-2 * biodiesel * glycerol) * phase_interface
                    )
 
    current_time_step = 0.0
    finish_time = 150.0
    need_to_save = 0

    while current_time_step <= finish_time:

        if need_to_save == 20:
            save_variables(variables=variables_to_save, current_time_step=current_time_step)
            plot_cellvariable_surface(triglycerides, current_time_step)
            plot_cellvariable_surface(diglycerides, current_time_step)
            plot_cellvariable_surface(monoglycerides, current_time_step)
            plot_cellvariable_surface(ethanol, current_time_step)
            plot_cellvariable_surface(glycerol, current_time_step)
            plot_cellvariable_surface(biodiesel, current_time_step)
            need_to_save = 0
        need_to_save += 1

        # Update phase distribution
        sum_concentration.setValue(triglycerides + diglycerides + monoglycerides + ethanol + biodiesel + glycerol)
        tr_phase.setValue((triglycerides + diglycerides + monoglycerides + biodiesel) / sum_concentration)
        eth_phase.setValue((ethanol + glycerol) / sum_concentration)

        update_phase_distribution(tr_phase, tr_phase_distribution, interface_max_val)
        update_phase_distribution(eth_phase, eth_phase_distribution, interface_max_val)
        update_phase_interface(phase_interface=phase_interface, key_phase=tr_phase)

        interface_area = calculate_interface_area(phase_interface=phase_interface)
        interface_message = f"interface_area : {interface_area}"
        with open("traverse_5k_b_6_1.txt", "a") as log_file:
                print(interface_message, file=log_file)

        # Update physical fields
        density.setValue(
            (
                triglycerides * densities["Triglycerides"]
                + diglycerides * densities["Diglycerides"]
                + monoglycerides * densities["Monoglycerides"]
                + ethanol * densities["Ethanol"]
                + biodiesel * densities["Biodiesel"]
                + glycerol * densities["Glycerol"]               
            ) / sum_concentration
        )

        dynamic_viscosity.setValue(
            (
                triglycerides * viscosities["Triglycerides"]
                + diglycerides * viscosities["Diglycerides"]
                + monoglycerides * viscosities["Monoglycerides"]
                + ethanol * viscosities["Ethanol"]
                + biodiesel * viscosities["Biodiesel"]
                + glycerol * viscosities["Glycerol"]               
            ) / sum_concentration
        )

        kinematic_viscosity.setValue(dynamic_viscosity / density)

        # Update Velocity
        navier_stocks_solver.update(current_time_step=current_time_step)
        
        # Update concentrations
        tCDRequation.sweep(var=triglycerides, dt=dt)
        dCDRequation.sweep(var=diglycerides, dt=dt)
        mCDRequation.sweep(var=monoglycerides, dt=dt)
        etCDRequation.sweep(var=ethanol, dt=dt)
        glCDRequation.sweep(var=glycerol, dt=dt)
        bCDRequation.sweep(var=biodiesel, dt=dt)

        # go to next step
        current_time_step += dt


run_model()
