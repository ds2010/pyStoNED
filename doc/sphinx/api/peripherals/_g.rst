.. _group-implementation:

Group constraint generation
===========================

.. automodule:: pystoned._g

The public estimators select the loss function and the two Pyomo models
used by the algorithm. They share the iteration and result handling in
``pystoned/_g.py``. Users can import the estimators directly from the modules
listed below.

.. list-table:: Public estimators and their initial and update stages
   :header-rows: 1
   :widths: 30 35 35

   * - Estimator
     - Without contextual variables
     - With contextual variables
   * - :class:`~pystoned.CNLSG.CNLSG`
     - ``CNLSG1``, ``CNLSG2``
     - ``CNLSZG1``, ``CNLSZG2``
   * - :class:`~pystoned.CQERG.CQRG`
     - ``CQRG1``, ``CQRG2``
     - ``CQRZG1``, ``CQRZG2``
   * - :class:`~pystoned.CQERG.CERG`
     - ``CERG1``, ``CERG2``
     - ``CERZG1``, ``CERZG2``

Data flow
---------

1. Supply a single output column ``y``, an input matrix ``x`` and, optionally,
   contextual variables ``z`` with the same row count. CQRG and CERG also
   take a scalar ``tau``.
2. The :doc:`sweet` routine selects initial pairs from the inputs. After
   solving each stage, the model reads the intercepts and the slope matrix
   using the :ref:`parameter extraction routines <parameter-implementation>`.
   Under constant returns to scale, intercepts are omitted from the test.
3. The convergence test marks all positive row maxima, including ties,
   and returns the largest violation over all rows. Iteration stops when
   that value is at most ``0.0001``. A violation above this tolerance without
   a new off-diagonal pair raises an error.
4. After a successful solve, use ``get_beta()`` for the slope matrix,
   ``get_frontier()`` for fitted values and ``get_blocks()`` for the number
   of update stages. Each new solve starts with a fresh set of added pairs.

Internal reference
------------------

.. autoclass:: pystoned._g._GModel
   :members: _optimize, _convergence_test
   :private-members: _optimize, _convergence_test
