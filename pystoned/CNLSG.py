from ._g import _GModel
from .constant import CET_ADDI, CET_MULT, FUN_PROD, FUN_COST, RTS_CRS, RTS_VRS, OPT_LOCAL, OPT_DEFAULT
from .utils import CNLSG1, CNLSG2, CNLSZG1, CNLSZG2


class CNLSG(_GModel):
    """Convex nonparametric least squares with group constraint generation."""

    def __init__(self, y, x, z=None, cet=CET_ADDI, fun=FUN_PROD, rts=RTS_VRS):
        """CNLSG model

        Args:
            y (float): output variable.
            x (float): input variables.
            z (float, optional): Contextual variable(s). Defaults to None.
            cet (String, optional): CET_ADDI (additive composite error term) or CET_MULT (multiplicative composite error term). Defaults to CET_ADDI.
            fun (String, optional): FUN_PROD (production frontier) or FUN_COST (cost frontier). Defaults to FUN_PROD.
            rts (String, optional): RTS_VRS (variable returns to scale) or RTS_CRS (constant returns to scale). Defaults to RTS_VRS.
        """
        super().__init__(y, x, z, cet, fun, rts)

    def optimize(self, email=OPT_LOCAL, solver=OPT_DEFAULT):
        """Optimize the function by requested method."""
        if self.z is None:
            stages = CNLSG1.CNLSG1, CNLSG2.CNLSG2
            data = self.y, self.x
        else:
            stages = CNLSZG1.CNLSZG1, CNLSZG2.CNLSZG2
            data = self.y, self.x, self.z
        self._optimize(stages, data, self.__convergence_test, email, solver)

    def __convergence_test(self, alpha, beta):
        return self._convergence_test(alpha, beta)
