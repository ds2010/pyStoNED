"""Shared implementation of the CNLS-G group constraint algorithm."""
from math import isfinite
import time

import numpy as np
from pyomo.environ import Constraint, Var, assert_optimal_termination

from .constant import CET_ADDI, CET_MULT, FUN_COST, FUN_PROD, RTS_CRS, RTS_VRS
from .utils import interpolation, sweet, tools
from .utils._arrays import variable_array


class _GModel:
    def __init__(self, y, x, z, cet, fun, rts):
        self.y, self.x, self.z = tools.assert_valid_basic_data(y, x, z)
        if cet not in (CET_ADDI, CET_MULT):
            raise ValueError("cet must be 'addi' or 'mult'.")
        self.cutactive = sweet.sweet(self.x)
        self.cet, self.fun, self.rts = cet, tools.validate_frontier(fun), tools.validate_rts(rts)
        self.active = np.zeros((len(x), len(x)))
        self.active2 = np.zeros((len(x), len(x)))
        self.optimization_status, self.problem_status = 0, 0

    def _optimize(self, stages, data, check, email, solver):
        """Solve the initial relaxation and add violated constraints by group."""
        self.optimization_status, self.problem_status = 0, 0
        self.__model__ = self.alpha = self.beta = None
        self.count = 0
        self.t0 = time.time()
        if not all(np.isfinite(np.asarray(v, dtype=float)).all() for v in data):
            raise ValueError("G model inputs must be finite.")

        initial, update = stages
        options = self.cet, self.fun, self.rts
        model = initial(*data, self.cutactive, *options)
        previous_cuts = 0
        while True:
            model.optimize(email, solver)
            self.problem_status = model.problem_status
            assert_optimal_termination(self.problem_status)
            for var in model.__model__.component_data_objects(Var):
                # Unused variables, e.g. intercepts under CRS, may be unset.
                if var.value is not None and not isfinite(var.value):
                    raise RuntimeError(f"Non-finite solution value for {var.name}.")

            alpha, beta = model.get_alpha(), model.get_beta()
            if self.count == 0:
                # Lee et al. (2013), Appendix B: accumulate cuts only within this solve.
                self.active.fill(0.0)
            violation = check(alpha, beta)
            if not isfinite(violation):
                raise RuntimeError("Non-finite maximum constraint violation.")
            if self.count:
                print("Group Constraint Generation Convergence : %8f" % violation)
            if violation <= 0.0001:
                break

            # Active grows monotonically. The stage models skip diagonal entries.
            cuts = np.count_nonzero(self.active) - np.count_nonzero(self.active.diagonal())
            if cuts <= previous_cuts:
                raise RuntimeError(
                    f"No new constraints at iteration {self.count} with maximum "
                    f"violation {violation:.8g} above tolerance."
                )
            previous_cuts = cuts
            # Keep the existing argument order so Pyomo builds constraints in the same order.
            model = update(*data, self.active, self.cutactive, *options)
            self.count += 1

        self.alpha, self.beta = alpha, beta
        self.__model__ = model.__model__
        self.optimization_status = 1
        self.tt = time.time() - self.t0

    def _convergence_test(self, alpha, beta):
        """Activate all positive row maxima and return the global maximum."""
        worst = 0.0
        for i, xi in enumerate(np.asarray(self.x)):
            row = self.active2[i]
            # Both error models use the same Afriat inequalities. Keep the
            # original one-dimensional sums and order of additions/subtractions.
            own = np.sum(beta[i, :] * xi)
            for j in range(len(row)):
                other = np.sum(beta[j, :] * xi)
                if self.rts == RTS_VRS:
                    if self.fun == FUN_PROD:
                        row[j] = alpha[i] + own - alpha[j] - other
                    elif self.fun == FUN_COST:
                        row[j] = -alpha[i] - own + alpha[j] + other
                elif self.rts == RTS_CRS:
                    if self.fun == FUN_PROD:
                        row[j] = own - other
                    elif self.fun == FUN_COST:
                        row[j] = -own + other

            if not np.isfinite(row).all():
                raise RuntimeError(f"Non-finite constraint violation in row {i}.")
            row_max = np.fmax.reduce(row, initial=0.0)
            if row_max > 0:
                self.active[i, row >= row_max] = 1
                worst = max(worst, row_max)
        return worst

    def display_status(self):
        """Display the status of problem"""
        print(self.optimization_status)

    def display_alpha(self):
        """Display alpha value"""
        tools.assert_optimized(self.optimization_status)
        tools.assert_various_return_to_scale(self.rts)
        self.__model__.alpha.display()

    def display_beta(self):
        """Display beta value"""
        tools.assert_optimized(self.optimization_status)
        self.__model__.beta.display()

    def display_lamda(self):
        """Display lamda value"""
        tools.assert_optimized(self.optimization_status)
        tools.assert_contextual_variable(self.z)
        self.__model__.lamda.display()

    def display_residual(self):
        """Display residual value"""
        tools.assert_optimized(self.optimization_status)
        self.__model__.epsilon.display()

    def get_status(self):
        """Return status"""
        return self.optimization_status

    def get_alpha(self):
        """Return alpha value by array"""
        tools.assert_optimized(self.optimization_status)
        tools.assert_various_return_to_scale(self.rts)
        alpha = list(self.__model__.alpha[:].value)
        return np.asarray(alpha)

    def get_beta(self):
        """Return beta value by array"""
        tools.assert_optimized(self.optimization_status)
        return variable_array(self.__model__.beta)

    def get_residual(self):
        """Return residual value by array"""
        tools.assert_optimized(self.optimization_status)
        residual = list(self.__model__.epsilon[:].value)
        return np.asarray(residual)

    def get_lamda(self):
        """Return lamda value by array"""
        tools.assert_optimized(self.optimization_status)
        tools.assert_contextual_variable(self.z)
        lamda = list(self.__model__.lamda[:].value)
        return np.asarray(lamda)

    def get_frontier(self):
        """Return estimated frontier value by array"""
        tools.assert_optimized(self.optimization_status)
        if self.cet == CET_MULT and type(self.z) == type(None):
            frontier = np.asarray(list(self.__model__.frontier[:].value))+1
        elif self.cet == CET_MULT and type(self.z) != type(None):
            frontier = np.multiply( (np.asarray(list(self.__model__.frontier[:].value))+1),
                                   np.exp(np.dot(np.asarray(self.z), self.get_lamda())) )
        elif self.cet == CET_ADDI:
            frontier = np.asarray(self.y) - self.get_residual()
        return np.asarray(frontier)

    def get_totalconstr(self):
        """Count active constraint rows in the last solved Pyomo model."""
        tools.assert_optimized(self.optimization_status)
        return sum(1 for _ in self.__model__.component_data_objects(Constraint, active=True))

    def get_runningtime(self):
        """Return the running time"""
        tools.assert_optimized(self.optimization_status)
        return self.tt

    def get_blocks(self):
        """Return the number of blocks"""
        tools.assert_optimized(self.optimization_status)
        return self.count

    def get_predict(self, x_test):
        """Return the estimated function in testing sample"""
        tools.assert_optimized(self.optimization_status)
        if self.rts == RTS_VRS:
            alpha, beta = self.get_alpha(), self.get_beta()
        elif self.rts == RTS_CRS:
            beta = self.get_beta()
            alpha = np.zeros(beta.shape[0])
        return interpolation.interpolation(alpha, beta, x_test, fun=self.fun)
