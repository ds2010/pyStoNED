"""Extract indexed Pyomo variables in the order used by the model getters."""
from itertools import product

import numpy as np
import pandas as pd


# DataFrame.to_numpy() returns a read-only view with pandas copy-on-write.
_WRITEABLE = pd.DataFrame([[0.0]]).to_numpy().flags.writeable


def variable_array(variable):
    """Read a fresh array, sorting each axis as in the original pivot tables."""
    index = variable.index_set()
    axes = tuple(index.subsets())
    shape = tuple(map(len, axes))
    if not len(index):
        raise IndexError(f"{variable.name} has an empty index set.")
    if len(variable) != len(index):
        return _sparse_array(variable, shape)

    # All package models use dense Cartesian products of integer index sets.
    # Sort the axes separately to avoid materializing every index tuple at once.
    keys = product(*(sorted(axis) for axis in axes))
    values = np.asarray([variable[key].value for key in keys])
    # The old (index, ..., value) records included integer indices in dtype inference.
    values = values.astype(np.result_type(int, values.dtype), copy=False)
    result = values.reshape(shape)
    if result.ndim == 2:
        result.flags.writeable = _WRITEABLE
    return result


def _sparse_array(variable, shape):
    """Keep missing index pairs distinct from existing variables with value None."""
    if not len(variable):
        raise ValueError(f"{variable.name} has no entries to extract.")
    records = np.asarray([key + (item.value,) for key, item in variable.items()])

    def matrix(rows):
        index = pd.MultiIndex.from_arrays(rows[:, :-1].T)
        return pd.Series(rows[:, -1], index=index).unstack().to_numpy()

    if len(shape) == 2:
        return matrix(records)
    return np.array([matrix(records[records[:, 0] == k, 1:]) for k in range(shape[0])])
