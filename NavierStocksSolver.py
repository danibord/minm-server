from fipy import *
from fipy.terms.term import Term
from scipy.sparse._csr import csr_matrix
from fipy import Gmsh2D
from numpy import ndarray
from typing import List
import time
import sys
import numpy as np
import gc
#from fipy.solvers.pyamgx import PyAMGXSolver

#amgx_solver = PyAMGXSolver(tolerance=1e-6, iterations=2000)

class NavierStocksSolver():
    def __init__(self, 
                 mesh: Gmsh2D,
                 density: CellVariable,
                 dynamic_viscosity: CellVariable,
                 kinematic_viscosity: CellVariable,
                 dt: float,
                 include_momentum_predictor: bool = False,
                 include_body_force: bool = False,
                 PISO_loop_iteration_count: int = 3,
                 show_velocity_field: bool = False,
                 PIMPLE_iterations_count: int = 0,
                 PIMPLE_tolerance: float = 1e-3,
                 debug_eq_matrix: bool = False,
                 log_file_name: str = None,
                 matrix_error_threshold: float = 1e-3
    ):

        # default relaxation values provided for SIMPLE by fipy team
        #pressureRelaxation = 0.8
        #velocityRelaxation = 0.5

        # default relaxation values provided for SIMPLE by OpenFOAM team
        self.pressureRelaxation = 0.3
        self.velocityRelaxation = 0.7

        self.mesh = mesh
        self.include_momentum_predictor = include_momentum_predictor
        self.include_body_force = include_body_force
        self.show_velocity_field = show_velocity_field
        self.dt = dt
        self.PISO_loop_iteration_count = PISO_loop_iteration_count
        self.g_vector = (0.0, -9.81)
        self.volume = CellVariable(mesh=mesh, value=mesh.cellVolumes, name='Volume')
        self.contr_volume= self.volume.faceValue
        self.viewer = None

        # Defines if it PIMPLE or transient solver
        self.PIMPLE_iterations_count = PIMPLE_iterations_count
        self.PIMPLE_tolerance = PIMPLE_tolerance

        # Physical fields
        self.density = density
        self.dynamic_viscosity = dynamic_viscosity
        self.kinematic_viscosity = kinematic_viscosity
        self.pressure = CellVariable(mesh=mesh, name="Pressure", value=0.0)
        self.pressure_correction = CellVariable(mesh=mesh, name="Pressure correction", value=0.0)
        self.xVelocity = CellVariable(mesh=mesh, name="X velocity", value=0.0)
        self.yVelocity = CellVariable(mesh=mesh, name="Y velocity", value=0.0)
        self.predicted_velocity_flux = FaceVariable(mesh=mesh, rank=1, name="Predicted velocity flux")
        self.velocity_flux = FaceVariable(mesh=mesh, rank=1, name="Velocity flux")
        self.velocity_flux_from_cells = FaceVariable(mesh=mesh, rank=1, name="Velocity flux from cells")

        # Equations
        self._create_equations()

        # Debug and numerical info
        self.x_residual = None
        self.y_residual = None
        self.pressure_corr_residual = None
        self.pressure_corr_RHS = None
        self.debug_eq_matrix = debug_eq_matrix
        self.log_file_name = log_file_name
        self.matrix_error_threshold = matrix_error_threshold

        if self.show_velocity_field:
            self.viewer = Viewer(vars=(self.velocity_flux),
                                 xmin=0., 
                                 xmax=self.mesh.vertexCoords[0].max(), 
                                 ymin=0., 
                                 ymax=self.mesh.vertexCoords[1].max(), 
                                 colorbar='vertical', 
                                 scale=1)

    @staticmethod        
    def _get_H_and_A_and_RHS_from_equation(
            equation: Term, field: CellVariable, dt: float=None, underRelaxation: float=0, boundaryConditions=(), cacheMatrix: bool = True):
        """
        Calculates matrices for Navier-Stokes correction equations: H, A, RHS
        """

        if cacheMatrix:
            equation.cacheMatrix()
        equation.cacheRHSvector()

        solver = equation._prepareLinearSystem(var=field, dt=dt, boundaryConditions=boundaryConditions, solver=None)
        if underRelaxation != 0:
            solver._applyUnderRelaxation(underRelaxation=underRelaxation)

        RHS = equation.RHSvector
        
        A = None
        H = None
        if cacheMatrix:
            equation_matrix = equation.matrix
            A = equation_matrix.takeDiagonal()
        
            H = equation_matrix.copy()
            for i in range(len(A)):
                H.matrix[i,i] = 0.0 
        
        return H, A, RHS

    @staticmethod    
    def _get_Hu_div_A(u: CellVariable, A: ndarray, H: csr_matrix, RHS: ndarray):
        """
        Calculates math formula: - (H * u - b) / A
        commentary: b = RHS
        """
        Hu_div_A = CellVariable(mesh=u.mesh, name=f"Hu divided by A for {u.name}")
        Hu_div_A.setValue( - (H * u.value - RHS) / A)
        return Hu_div_A

    @property
    def is_PIMPLE_solver(self):
        return self.PIMPLE_iterations_count is not None and self.PIMPLE_iterations_count > 0

    def _changed_elements_count(self, prev_matrix, curr_matrix):
        diff = curr_matrix - prev_matrix
        diff_array = np.array(diff.matrix)
        changed = np.sum(np.abs(diff_array) > self.matrix_error_threshold)
        non_zero = curr_matrix.matrix.nnz
        return changed, non_zero

    def _create_equations(self):
        # Setting equations without pressure
        self.xAuBeq = TransientTerm() + PowerLawConvectionTerm(coeff=self.velocity_flux) == DiffusionTerm(coeff=self.kinematic_viscosity) 
        self.yAuBeq = TransientTerm() + PowerLawConvectionTerm(coeff=self.velocity_flux) == DiffusionTerm(coeff=self.kinematic_viscosity)

        # Setting equations with pressureself.
        self.xVelocityEq = TransientTerm() + PowerLawConvectionTerm(coeff=self.velocity_flux) == DiffusionTerm(coeff=self.kinematic_viscosity) - self.pressure.grad.dot([1.0, 0.0]) / self.density
        self.yVelocityEq = TransientTerm() + PowerLawConvectionTerm(coeff=self.velocity_flux) == DiffusionTerm(coeff=self.kinematic_viscosity) - self.pressure.grad.dot([0.0, 1.0]) / self.density

    def setup_boundary_conditions(
        self,
        wall_names : List[str], 
        pressure_outlets : List[tuple[str, float]], # outlet_name - pressure value
        pressure_inlets : dict[str, float] = None, # inlet_name - pressure value
        velocity_inlets : dict[str, tuple[float, float]] = None # inlet_name - (vx, vy)
    ):
        # Walls - common section
        for walls_name in wall_names:
            wall_faces = self.mesh.physicalFaces[walls_name]
            self.pressure.faceGrad.constrain(0.0, wall_faces)
            self.pressure_correction.faceGrad.constrain(0.0, wall_faces)
            self.xVelocity.constrain(0.0, wall_faces)
            self.yVelocity.constrain(0.0, wall_faces)
            self.predicted_velocity_flux.constrain(0.0, wall_faces)
            self.velocity_flux.constrain(0.0, wall_faces)

        # Outlets - common section
        for outlet_name, outlet_value in pressure_outlets:
            outlet_faces = self.mesh.physicalFaces[outlet_name]
            self.pressure.constrain(outlet_value, outlet_faces)
            self.pressure_correction.constrain(outlet_value, outlet_faces)
            self.xVelocity.faceGrad.constrain(0.0, outlet_faces)
            self.yVelocity.faceGrad.constrain(0.0, outlet_faces)

        # Pressure section
        if pressure_inlets is not None:
            for inlet_name, pressure_value in pressure_inlets.items():
                inlet_faces = self.mesh.physicalFaces[inlet_name]
                self.pressure.constrain(pressure_value, inlet_faces)
                self.pressure.faceGrad.constrain(0.0, inlet_faces)
                self.pressure_correction.constrain(pressure_value, inlet_faces)
                self.pressure_correction.faceGrad.constrain(0.0, inlet_faces)

        # Velocity section
        if velocity_inlets is not None:
            for inlet_name, (vx, vy) in velocity_inlets.items():
                inlet_faces = self.mesh.physicalFaces[inlet_name]

                # Velocity X section
                self.xVelocity.constrain(vx, inlet_faces)
                self.predicted_velocity_flux[0].constrain(vx, inlet_faces)
                self.velocity_flux[0].constrain(vx, inlet_faces)

                # Velocity Y section
                self.yVelocity.constrain(vy, inlet_faces)
                self.predicted_velocity_flux[1].constrain(vy, inlet_faces)
                self.velocity_flux[1].constrain(vy, inlet_faces)

    def update(self, current_time_step: float = None):

        print("time = ", current_time_step)
        start_iteration_time = time.time()

        if self.debug_eq_matrix:
            start_prev_cache_time = time.time()
            self.xAuBeq_prev_matrix = self.xAuBeq.matrix
            self.yAuBeq_prev_matrix = self.yAuBeq.matrix

            self.xVelocityEq.cacheMatrix()
            self.yVelocityEq.cacheMatrix()
            self.xVelocityEq_prev_matrix = self.xVelocityEq.matrix
            self.yVelocityEq_prev_matrix = self.yVelocityEq.matrix
            end_prev_cache_time = time.time()
            self.prev_cache_time = end_prev_cache_time - start_prev_cache_time

        start_creation_eq_time = time.time()
        self._create_equations()
        end_creation_eq_time = time.time()
        self.creation_eq_time = end_creation_eq_time - start_creation_eq_time

        if self.debug_eq_matrix:
            start_curr_cache_time = time.time()
            self.xVelocityEq.cacheMatrix()
            self.yVelocityEq.cacheMatrix()
            end_curr_cache_time = time.time()
            self.curr_cache_time = end_curr_cache_time - start_curr_cache_time


        start_update_time = time.time()
        if self.is_PIMPLE_solver:
            self.update_PIMPLE()
        else:
            self.update_transient()
        end_update_time = time.time()
        self.update_time = end_update_time - start_update_time

        end_iteration_time = time.time()
        self.iteration_time = end_iteration_time - start_iteration_time
        #self.show_logs(iteration_time, current_time_step)
        
        if self.debug_eq_matrix:
            start_counting_elements_time = time.time()
            if self.xAuBeq_prev_matrix is not None and self.xAuBeq.matrix is not None:
                changed_count, non_zero = self._changed_elements_count(prev_matrix=self.xAuBeq_prev_matrix, curr_matrix=self.xAuBeq.matrix)
                self.changed_xAuBEq_count = changed_count
                self.non_zero_xAuBEq = non_zero

            if self.yAuBeq_prev_matrix is not None and self.yAuBeq.matrix is not None:                   
                changed_count, non_zero = self._changed_elements_count(self.yAuBeq_prev_matrix, self.yAuBeq.matrix)
                self.changed_yAuBEq_count = changed_count
                self.non_zero_yAuBEq = non_zero
            
            if self.xVelocityEq_prev_matrix is not None and self.xVelocityEq.matrix:           
                changed_count, non_zero = self._changed_elements_count(self.xVelocityEq_prev_matrix, self.xVelocityEq.matrix)
                self.changed_xVelocityEq_count = changed_count
                self.non_zero_xVelocityEq = non_zero

            if self.yVelocityEq_prev_matrix is not None and self.yVelocityEq.matrix:       
                changed_count, non_zero = self._changed_elements_count(self.yVelocityEq_prev_matrix, self.yVelocityEq.matrix)
                self.changed_yVelocityEq_count = changed_count
                self.non_zero_yVelocityEq = non_zero
            end_counting_elements_time = time.time()
            self.counting_elements_time = end_counting_elements_time - start_counting_elements_time

        self.show_logs(current_time_step)

        # Memory usage optimization
        gc.collect()

    def update_transient(self):

        # Get momentum matrix without pressure
        # H and A matrices are equal for both x and y velocity components
        # But RHS are different
        start_H_and_A_time = time.time()
        H, A, xRHS = self._get_H_and_A_and_RHS_from_equation(self.xAuBeq, self.xVelocity, underRelaxation=self.velocityRelaxation, dt=self.dt)
        _, _, yRHS = self._get_H_and_A_and_RHS_from_equation(self.yAuBeq, self.yVelocity, underRelaxation=self.velocityRelaxation, dt=self.dt, cacheMatrix=False)
        end_H_and_A_time = time.time()
        self.H_and_A_time = end_H_and_A_time - start_H_and_A_time

        # Momentum predictor - solve momentum equations with pressure
        start_momentum_predictor_time = time.time()
        if self.include_momentum_predictor:
            self.x_residual = self.xVelocityEq.sweep(var=self.xVelocity, underRelaxation=self.velocityRelaxation, dt=self.dt) #cacheResidual=True)
            self.y_residual = self.yVelocityEq.sweep(var=self.yVelocity, underRelaxation=self.velocityRelaxation, dt=self.dt) #cacheResidual=True)
        end_momentum_predictor_time = time.time()
        self.momentum_predictor_time = end_momentum_predictor_time - start_momentum_predictor_time

        PISO_loop_current_iteration = 0

        # PISO loop
        self.PISO_time = []
        while PISO_loop_current_iteration < self.PISO_loop_iteration_count:
            start_PISO_time = time.time()
            # Calculate H(u) / A 
            xHu_div_A = self._get_Hu_div_A(self.xVelocity, A, H, xRHS)
            yHu_div_A = self._get_Hu_div_A(self.yVelocity, A, H, yRHS)

            # Calculate coeff = 1 / A
            one_div_A = CellVariable(mesh=self.mesh, value= 1. / A)

            # Calculate velocity fluxes predictor
            self.predicted_velocity_flux.value = (xHu_div_A.faceValue, yHu_div_A.faceValue)

            # Solve pressure equation
            pressureCorrectionEq = DiffusionTerm(coeff=one_div_A) == self.predicted_velocity_flux.divergence
            pressureCorrectionEq.cacheRHSvector()
            self.pressure_corr_residual = pressureCorrectionEq.sweep(var=self.pressure)
            self.pressure_corr_RHS = pressureCorrectionEq.RHSvector

            # Momentum corrector
            x_pressure_grad_div_A = self.volume * self.pressure.grad[0] * one_div_A / self.density
            y_pressure_grad_div_A = self.volume * self.pressure.grad[1] * one_div_A / self.density
            #x_pressure_grad_div_A = self.pressure.grad[0] * one_div_A / self.density
            #y_pressure_grad_div_A = self.pressure.grad[1] * one_div_A / self.density
            self.xVelocity.setValue(xHu_div_A - x_pressure_grad_div_A)
            self.yVelocity.setValue(yHu_div_A - y_pressure_grad_div_A)
            
            PISO_loop_current_iteration += 1
            end_PISO_time = time.time()
            self.PISO_time.append(end_PISO_time - start_PISO_time)
        self.total_PISO_time = sum(self.PISO_time)

        start_fluxes_update_time = time.time()
        # Flux corrector: Update velocity fluxes
        self.velocity_flux[0] = xHu_div_A.faceValue - one_div_A.faceValue * self.pressure.faceGrad[0] * self.contr_volume / self.density.faceValue
        self.velocity_flux[1] = yHu_div_A.faceValue - one_div_A.faceValue * self.pressure.faceGrad[1] * self.contr_volume / self.density.faceValue

        # if required include gravity acceleration vector
        if self.include_body_force:
            self.velocity_flux[0] += self.contr_volume * self.g_vector[0] * one_div_A.faceValue
            self.velocity_flux[1] += self.contr_volume * self.g_vector[1] * one_div_A.faceValue
            
        self.velocity_flux_from_cells[0] = self.xVelocity.faceValue
        self.velocity_flux_from_cells[1] = self.yVelocity.faceValue
        end_fluxes_update_time = time.time()
        self.fluxes_update_time = end_fluxes_update_time - start_fluxes_update_time


    
    def update_PIMPLE(self):
        
        PIMPLE_current_iteration = 0
        converged = False

        while not converged and PIMPLE_current_iteration < self.PIMPLE_iterations_count:
            xVelocity_prev = self.xVelocity.copy()
            yVelocity_prev = self.yVelocity.copy()

            print("PIMPLE_current_iteration = ", PIMPLE_current_iteration)

            # Get momentum matrix without pressure
            # H and A matrices are equal for both x and y velocity components
            # But RHS are different
            H, A, xRHS = self._get_H_and_A_and_RHS_from_equation(self.xAuBeq, self.xVelocity, underRelaxation=self.velocityRelaxation, dt=self.dt)
            _, _, yRHS = self._get_H_and_A_and_RHS_from_equation(self.yAuBeq, self.yVelocity, underRelaxation=self.velocityRelaxation, dt=self.dt)

            # Momentum predictor - solve momentum equations with pressure
            self.x_residual = self.xVelocityEq.sweep(var=self.xVelocity, underRelaxation=self.velocityRelaxation, dt=self.dt) #cacheResidual=True)
            self.y_residual = self.yVelocityEq.sweep(var=self.yVelocity, underRelaxation=self.velocityRelaxation, dt=self.dt) #cacheResidual=True)

            PISO_loop_current_iteration = 0


            # PISO loop
            while PISO_loop_current_iteration < self.PISO_loop_iteration_count:
                previous_pressure = self.pressure.copy()
                
                # Calculate H(u) / A 
                xHu_div_A = self._get_Hu_div_A(self.xVelocity, A, H, xRHS)
                yHu_div_A = self._get_Hu_div_A(self.yVelocity, A, H, yRHS)

                # Calculate coeff = 1 / A
                one_div_A = CellVariable(mesh=self.mesh, value= 1. / A)

                # Calculate velocity fluxes predictor
                self.predicted_velocity_flux.value = (xHu_div_A.faceValue, yHu_div_A.faceValue)

                # Solve pressure equation
                pressureCorrectionEq = DiffusionTerm(coeff=one_div_A) == self.predicted_velocity_flux.divergence
                pressureCorrectionEq.cacheRHSvector()
                self.pressure_corr_residual = pressureCorrectionEq.sweep(var=self.pressure_correction)
                self.pressure_corr_RHS = pressureCorrectionEq.RHSvector

                # Flux corrector: Update velocity fluxes
                self.velocity_flux[0] = xHu_div_A.faceValue - one_div_A.faceValue * self.pressure.faceGrad[0] * self.contr_volume / self.density.faceValue
                self.velocity_flux[1] = yHu_div_A.faceValue - one_div_A.faceValue * self.pressure.faceGrad[1] * self.contr_volume / self.density.faceValue

                # if required include gravity acceleration vector
                if self.include_body_force:
                    self.velocity_flux[0] += self.contr_volume * self.g_vector[0] * one_div_A.faceValue
                    self.velocity_flux[1] += self.contr_volume * self.g_vector[1] * one_div_A.faceValue

                # Pressure under-relaxation
                self.pressure.setValue(self.pressure + self.pressureRelaxation * self.pressure_correction)

                # Momentum corrector
                #x_pressure_grad_div_A = self.mesh.cellVolumes * self.pressure.grad[0] * one_div_A / self.density
                #y_pressure_grad_div_A = self.mesh.cellVolumes * self.pressure.grad[1] * one_div_A / self.density
                x_pressure_grad_div_A = self.pressure.grad[0] * one_div_A / self.density
                y_pressure_grad_div_A = self.pressure.grad[1] * one_div_A / self.density
                self.xVelocity.setValue(xHu_div_A - x_pressure_grad_div_A)
                self.yVelocity.setValue(yHu_div_A - y_pressure_grad_div_A)

                PISO_loop_current_iteration += 1

                diff = np.linalg.norm(self.pressure - previous_pressure, ord=np.inf)
                if diff < 1e-3:
                    break
                print(PISO_loop_current_iteration)

            # Convergence check with usin allclose
            ux_converged = numerix.allclose(self.xVelocity.value, xVelocity_prev.value, 
                                            atol=self.PIMPLE_tolerance, rtol=self.PIMPLE_tolerance)
            uy_converged = numerix.allclose(self.yVelocity.value, yVelocity_prev.value, 
                                            atol=self.PIMPLE_tolerance, rtol=self.PIMPLE_tolerance)
                
            converged = ux_converged and uy_converged
            PIMPLE_current_iteration += 1
  
    def show_logs(self, current_time_step: float):
        
        log_parts = [
            f"sweep: {current_time_step}",
            f"p residual: {self.pressure_corr_residual}",
            f"continuity: {max(abs(self.pressure_corr_RHS))}"
        ]

        if self.include_momentum_predictor or self.is_PIMPLE_solver:
            log_parts.append(f"x residual: {self.x_residual}")
            log_parts.append(f"y residual: {self.y_residual}")
            #log_parts.insert(3, f"x r_vector: {self.xVelocityEq.residualVector}")
            #log_parts.insert(4, f"y r_vector: {self.yVelocityEq.residualVector}")

        if self.debug_eq_matrix:
                log_parts.append(f"prev_cache_time : {self.prev_cache_time}")
                log_parts.append(f"curr_cache_time : {self.curr_cache_time}")
                log_parts.append(f"counting_elements_time : {self.counting_elements_time}")

                if hasattr(self, 'changed_xAuBEq_count'):
                    log_parts.append(f"xAuBeq changed elements count: {self.changed_xAuBEq_count}")
                    log_parts.append(f"xAuBeq non zero elements count: {self.non_zero_xAuBEq}")
                
                if hasattr(self, 'changed_yAuBEq_count'):
                    log_parts.append(f"yAuBeq changed elements count: {self.changed_yAuBEq_count}")
                    log_parts.append(f"yAuBeq non zero elements count: {self.non_zero_yAuBEq}")
                
                if hasattr(self, 'changed_xVelocityEq_count'):
                    log_parts.append(f"x velocity equation changed elements count: {self.changed_xVelocityEq_count}")
                    log_parts.append(f"x velocity equation non zero elements count: {self.non_zero_xVelocityEq}")        
                
                if hasattr(self, 'changed_yVelocityEq_count'):                
                    log_parts.append(f"y velocity equation changed elements count: {self.changed_yVelocityEq_count}")
                    log_parts.append(f"y velocity equation non zero elements count: {self.non_zero_yVelocityEq}")        


        log_parts.append(f"creation_eq_time : {self.creation_eq_time}")
        log_parts.append(f"H_and_A_time : {self.H_and_A_time}")
        log_parts.append(f"momentum_predictor_time : {self.momentum_predictor_time}")
        log_parts.append(f"PISO_time : {self.PISO_time}")
        log_parts.append(f"total_PISO_time : {self.total_PISO_time}")
        log_parts.append(f"fluxes_update_time : {self.fluxes_update_time}")
        log_parts.append(f"update_time : {self.update_time}")

        log_message = ",\n".join(log_parts)
        time_message = f"time for 1 iteration = {self.iteration_time}"
    
        if self.log_file_name is not None:
            #np.set_printoptions(threshold=sys.maxsize)
            with open(self.log_file_name , "a") as log_file:
                print(log_message, file=log_file)
                print(time_message, file=log_file)
        else:
            print(log_message)
            print(time_message)

        if self.show_velocity_field:
            self.viewer.plot()
