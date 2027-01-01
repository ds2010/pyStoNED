.. _parameter-implementation:

Extracting parameters from Pyomo
================================

.. automodule:: pystoned.utils._arrays

The public getters check the solution status before reading the indexed
variables. The shared helper in ``pystoned/utils/_arrays.py`` reads the
current values on each call. Re-solving a model therefore does not reuse an
earlier coefficient matrix.

.. autofunction:: pystoned.utils._arrays.variable_array

For a dense variable, the input is a Pyomo variable indexed by two or three
integer sets. The result is a NumPy array in ascending index order on each
axis. For a sparse variable, an absent index pair and a present variable
with an unset value retain their distinct representations, ``NaN`` and
``None``, when both occur in the same matrix.

.. list-table:: Shapes returned by selected public getters
   :header-rows: 1
   :widths: 35 24 41

   * - Method
     - Shape
     - Axis order
   * - :meth:`~pystoned.CNLS.CNLS.get_beta` and :ref:`G models <group-implementation>`
     - ``(n, d)``
     - Observations, inputs
   * - :meth:`~pystoned.DEA.DEA.get_lamda`
     - ``(n, r)``
     - Evaluated units, reference units
   * - :meth:`~pystoned.sCQER.sCQR.get_beta`
     - ``(k * n, d)``
     - One block of observations per level, inputs
   * - :meth:`~pystoned.sCQER.sCQR.get_alpha` and signed residual components
     - ``(n, k)``
     - Observations, levels

The simultaneous estimators sCQR and sCER share this layout. Their internal
slope array has shape ``(k, n, d)`` before the public getter combines the
first two axes.
