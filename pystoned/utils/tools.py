# import dependencies
from re import compile
from os import environ
import numpy as np
from pyomo.opt import (SolverFactory, SolverManagerFactory, assert_optimal_termination,
                       check_available_solvers, check_optimal_termination)

from ..constant import (CET_ADDI, CET_MULT, CET_Model_Categories, FUN_Categories,
                        OPT_LOCAL, OPT_DEFAULT, ORIENT_Categories, RTS_CRS, RTS_VRS)
__email_re = compile(r'([^@]+@[^@]+\.[a-zA-Z0-9]+)$')

def get_remote_solvers():
    import pyomo.neos.kestrel
    kestrel = pyomo.neos.kestrel.kestrelAMPL()
    return list(
        set(
            [
                name.split(":")[0].lower()
                for name in kestrel.solvers()
            ]
        )
    )

def check_remote_solver(solver="mosek"):
    solver_list = get_remote_solvers()
    return bool(solver in solver_list)

def check_local_solver(solver="mosek"):
    return bool(check_available_solvers(solver))

def set_neos_email(address):
    """pass email address to NEOS server 

    Args:
        address (String): your own vaild email address.
    """
    if address == OPT_LOCAL:
        print("Optimizing locally.")
        return False
    if not __email_re.match(address):
        raise ValueError("Invalid email address.")
    environ['NEOS_EMAIL'] = address
    return True


def optimize_model(model, email, cet, solver=OPT_DEFAULT):
    optimization_status = 0
    if not set_neos_email(email):
        if solver is not OPT_DEFAULT:
            assert_solver_available_locally(solver)
        elif cet == CET_ADDI:
            solver = "mosek"
        elif cet == CET_MULT:
            raise ValueError(
                "Please specify the solver for optimizing multiplicative model locally.")
        solver_instance = SolverFactory(solver)
        print("Estimating the {} locally with {} solver.".format(
            CET_Model_Categories[cet], solver), flush=True)
        result = solver_instance.solve(model, tee=True)
        return result, int(check_optimal_termination(result))
    else:
        if solver is OPT_DEFAULT and cet == CET_ADDI:
            solvers = ["mosek"]
        elif solver is OPT_DEFAULT and cet == CET_MULT:
            solvers = ["knitro"]
        else:
            solvers = [solver]
        for solver in solvers:
            model, optimization_status = __try_remote_solver(
                model, cet, solver)
            if optimization_status == 1:
                return model, int(check_optimal_termination(model))
        raise Exception("Remote solvers are temporarily not available.")


def __try_remote_solver(model, cet, solver):
    solver_instance = SolverManagerFactory('neos')
    try:
        print("Estimating the {} remotely with {} solver.".format(
            CET_Model_Categories[cet], solver), flush=True)
        return solver_instance.solve(model, tee=True, opt=solver), 1
    except Exception:
        print("Remote {} solver is not available now.".format(solver))
        return model, 0


def solve_model(estimator, email, cet, solver):
    """Keep the raw result for diagnostics and invalidate stale solutions on retry."""
    estimator.optimization_status, estimator.problem_status = 0, 0
    estimator.problem_status, _ = optimize_model(estimator.__model__, email, cet, solver)
    assert_optimal_termination(estimator.problem_status)
    estimator.optimization_status = 1


def trans_list(li):
    if isinstance(li, list):
        return li
    if hasattr(li, "to_numpy"):
        li = li.to_numpy()
    if hasattr(li, "tolist"):
        return li.tolist()
    return np.asarray(li).tolist()


def to_1d_list(li):
    if type(li) == int or type(li) == float:
        return [li]
    if type(li[0]) == list:
        rl = []
        for i in range(len(li)):
            rl.append(li[i][0])
        return rl
    return li


def to_2d_list(li):
    if type(li[0]) != list:
        rl = []
        for value in li:
            rl.append([value])
        return rl
    return li


def _matrix(data, name):
    """Accept one column or a rectangular table, preserving row order."""
    values = trans_list(data)
    arr = np.asarray(values)
    if arr.ndim not in (1, 2) or not arr.size:
        raise ValueError(f"{name} must be a nonempty vector or matrix.")
    if arr.dtype.kind not in "biuf" or not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values.")
    if arr.ndim == 1:
        return [[value] for value in values]
    return [list(row) for row in values]


def as_vector(data, name):
    if np.isscalar(data):
        data = [data]
    rows = _matrix(data, name)
    if len(rows[0]) != 1:
        raise ValueError(f"{name} must have a single column.")
    return [row[0] for row in rows]


def _check_rows(a, b, names):
    if len(a) != len(b):
        raise ValueError(f"Number of DMUs must be the same in {names}.")


def assert_valid_basic_data(y, x, z=None):
    y, x, z = assert_valid_mupltiple_x_y_data(y, x, z)
    if len(y[0]) != 1:
        raise ValueError("Select a single y column or use a multiple-output model.")
    return [row[0] for row in y], x, z


def assert_valid_mupltiple_y_data(y, x):
    y, x = _matrix(y, "y"), _matrix(x, "x")
    _check_rows(y, x, "x and y")
    return y, x


def assert_valid_reference_data(y, x, yref, xref):
    if yref is None or xref is None:
        raise ValueError("Supply both yref and xref.")
    yref, xref = _matrix(yref, "yref"), _matrix(xref, "xref")
    _check_rows(yref, xref, "xref and yref")
    if len(yref[0]) != len(y[0]):
        raise ValueError("Number of outputs must be the same in y and yref.")
    if len(xref[0]) != len(x[0]):
        raise ValueError("Number of inputs must be the same in x and xref.")
    return yref, xref


def assert_valid_reference_data_with_bad_outputs(y, x, b, yref, xref, bref):
    yref, xref = assert_valid_reference_data(y, x, yref, xref)
    if (b is None) != (bref is None):
        raise ValueError("For an external reference set, supply both b and bref or neither.")
    if b is not None:
        bref = _matrix(bref, "bref")
        _check_rows(yref, bref, "yref and bref")
        if len(bref[0]) != len(b[0]):
            raise ValueError("Number of undesirable outputs must be the same in b and bref.")
    return yref, xref, bref


def assert_valid_direciontal_data(y, x, b=None, gy=[1], gx=[1], gb=None):
    y, x = assert_valid_mupltiple_y_data(y, x)
    gy, gx = as_vector(gy, "gy"), as_vector(gx, "gx")
    if len(y[0]) != len(gy):
        raise ValueError("Number of outputs must be the same in y and gy.")
    if len(x[0]) != len(gx):
        raise ValueError("Number of inputs must be the same in x and gx.")
    if b is not None:
        b, gb = _matrix(b, "b"), as_vector(gb, "gb")
        _check_rows(y, b, "y and b")
        if len(b[0]) != len(gb):
            raise ValueError("Number of undesirable outputs must be the same in b and gb.")
    elif gb is not None:
        raise ValueError("gb requires undesirable outputs b.")
    return y, x, b, gy, gx, gb


def validate_weights(w, y):
    w = as_vector(w, "w")
    _check_rows(w, y, "w and y")
    if any(value < 0 for value in w) or not any(w):
        raise ValueError("Weights must be nonnegative with at least one positive value.")
    return w


def validate_tau(tau):
    if not isinstance(tau, (int, float, np.integer, np.floating)) or not 0 <= tau <= 1:
        raise ValueError("tau must be a scalar between 0 and 1.")
    return tau


def validate_orientation(orient):
    if orient not in ORIENT_Categories:
        raise ValueError("orient must be 'io' or 'oo'.")
    return orient


def validate_frontier(fun):
    if fun not in FUN_Categories:
        raise ValueError("fun must be 'prod' or 'cost'.")
    return fun


def validate_rts(rts):
    if rts not in (RTS_CRS, RTS_VRS):
        raise ValueError("rts must be 'crs' or 'vrs'.")
    return rts


def assert_optimized(optimization_status):
    if optimization_status == 0:
        raise Exception(
            "Model isn't optimized. Use optimize() method to estimate the model.")


def assert_contextual_variable(z):
    if type(z) == type(None):
        raise Exception(
            "Estimated coefficient (lambda) cannot be retrieved due to no contextual variable (z variable) included in the model.")


def assert_undesirable_output(b):
    if type(b) == type(None):
        raise Exception(
            "Estimated coefficient (delta) cannot be retrieved due to no undesirable output (b variable) included in the model.")


def assert_various_return_to_scale(rts):
    if rts == RTS_CRS:
        raise Exception(
            "Estimated intercept (alpha) cannot be retrieved due to the constant returns-to-scale assumption.")


def assert_various_return_to_scale_omega(rts):
    if rts == RTS_CRS:
        raise Exception(
            "Omega cannot be retrieved due to the constant returns-to-scale assumption.")


def assert_solver_available_locally(solver):
    if not SolverFactory(solver).available():
        raise ValueError("Solver {} is not available locally.".format(solver))


def assert_valid_wp_data(y, x, b, z=None):
    y, x, z = assert_valid_basic_data(y, x, z)
    b = _matrix(b, "b")
    _check_rows(x, b, "x and b")
    return y, x, b, z


def assert_valid_mupltiple_x_y_data(y, x, z=None):
    y, x = assert_valid_mupltiple_y_data(y, x)
    if z is not None:
        z = _matrix(z, "z")
        _check_rows(y, z, "y and z")
    return y, x, z
