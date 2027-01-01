import numpy as np

from ._g import _GModel
from .constant import CET_ADDI, CET_MULT, FUN_PROD, FUN_COST, RTS_CRS, RTS_VRS, OPT_LOCAL, OPT_DEFAULT
from .utils import CQERG1, CQERG2, CQERZG1, CQERZG2, tools


class _CQERG(_GModel):
    """Residuals shared by the quantile and expectile models."""

    def display_positive_residual(self):
        """Display positive residual value"""
        tools.assert_optimized(self.optimization_status)
        self.__model__.epsilon_plus.display()

    def display_negative_residual(self):
        """Display negative residual value"""
        tools.assert_optimized(self.optimization_status)
        self.__model__.epsilon_minus.display()

    def get_positive_residual(self):
        """Return positive residual value by array"""
        tools.assert_optimized(self.optimization_status)
        residual_plus = list(self.__model__.epsilon_plus[:].value)
        return np.asarray(residual_plus)

    def get_negative_residual(self):
        """Return negative residual value by array"""
        tools.assert_optimized(self.optimization_status)
        residual_minus = list(self.__model__.epsilon_minus[:].value)
        return np.asarray(residual_minus)


class CQRG(_CQERG):
    """Convex quantile regression with group constraint generation."""

    def __init__(self, y, x, tau, z=None, cet=CET_ADDI, fun=FUN_PROD, rts=RTS_VRS):
        """CQRG model

        Args:
            y (float): output variable.
            x (float): input variables.
            tau (float): quantile.
            z (float, optional): Contextual variable(s). Defaults to None.
            cet (String, optional): CET_ADDI (additive composite error term) or CET_MULT (multiplicative composite error term). Defaults to CET_ADDI.
            fun (String, optional): FUN_PROD (production frontier) or FUN_COST (cost frontier). Defaults to FUN_PROD.
            rts (String, optional): RTS_VRS (variable returns to scale) or RTS_CRS (constant returns to scale). Defaults to RTS_VRS.
        """
        super().__init__(y, x, z, cet, fun, rts)
        self.tau = tools.validate_tau(tau)

    def optimize(self, email=OPT_LOCAL, solver=OPT_DEFAULT):
        """Optimize the function by requested method."""
        if self.z is None:
            stages = CQERG1.CQRG1, CQERG2.CQRG2
            data = self.y, self.x, self.tau
        else:
            stages = CQERZG1.CQRZG1, CQERZG2.CQRZG2
            data = self.y, self.x, self.z, self.tau
        self._optimize(stages, data, self.__convergence_test, email, solver)

    def __convergence_test(self, alpha, beta):
        return self._convergence_test(alpha, beta)


class CERG(_CQERG):
    """Convex expectile regression with group constraint generation."""

    def __init__(self, y, x, tau, z=None, cet=CET_ADDI, fun=FUN_PROD, rts=RTS_VRS):
        """CERG model

        Args:
            y (float): output variable.
            x (float): input variables.
            tau (float): expectile.
            z (float, optional): Contextual variable(s). Defaults to None.
            cet (String, optional): CET_ADDI (additive composite error term) or CET_MULT (multiplicative composite error term). Defaults to CET_ADDI.
            fun (String, optional): FUN_PROD (production frontier) or FUN_COST (cost frontier). Defaults to FUN_PROD.
            rts (String, optional): RTS_VRS (variable returns to scale) or RTS_CRS (constant returns to scale). Defaults to RTS_VRS.
        """
        super().__init__(y, x, z, cet, fun, rts)
        self.tau = tools.validate_tau(tau)

    def optimize(self, email=OPT_LOCAL, solver=OPT_DEFAULT):
        """Optimize the function by requested method."""
        if self.z is None:
            stages = CQERG1.CERG1, CQERG2.CERG2
            data = self.y, self.x, self.tau
        else:
            stages = CQERZG1.CERZG1, CQERZG2.CERZG2
            data = self.y, self.x, self.z, self.tau
        self._optimize(stages, data, self.__convergence_test, email, solver)

    def __convergence_test(self, alpha, beta):
        return self._convergence_test(alpha, beta)
