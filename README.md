# [pyStoNED](https://pystoned.readthedocs.io/en/latest/) [![Documentation Status](https://readthedocs.org/projects/pystoned/badge/?version=latest)](https://pystoned.readthedocs.io/en/latest/?badge=latest)

pyStoNED is a Python package that provides functions for estimating multivariate convex regression, convex quantile regression, convex expectile regression, isotonic regression, stochastic nonparametric envelopment of data, and related methods. It also facilitates efficiency measurement using the conventional data envelopment analysis (DEA) and free disposable hull (FDH) approaches. The pyStoNED package allows practitioners to estimate these models in an open access environment under a GPL-3.0 License.

# Installation

The [`pyStoNED`](https://pypi.org/project/pystoned/) package is now available on PyPI and the latest development version can be installed from the Github repository [`pyStoNED`](https://github.com/ds2010/pyStoNED). Please feel free to download and test it. We welcome any bug reports and feedback.

#### PyPI [![PyPI version](https://img.shields.io/pypi/v/pystoned.svg?maxAge=3600)](https://pypi.org/project/pystoned/)[![PyPI downloads](https://img.shields.io/pypi/dm/pystoned.svg?maxAge=21600)](https://pypistats.org/packages/pystoned)

    pip install pystoned

Local optimization with the default MOSEK solver requires a valid MOSEK license.
For other solvers and remote estimation, see the [solver instructions](https://pystoned.readthedocs.io/en/latest/install/index.html).

Single-output models require a vector or one column of observations. For example,
select an output explicitly when using the Finnish electricity dataset.

```python
from pystoned import CNLS, dataset

data = dataset.load_Finnish_electricity_firm(y_select=["TOTEX"])
model = CNLS.CNLS(data.y, data.x, fun="cost")
```

#### GitHub

    pip install -U git+https://github.com/ds2010/pyStoNED

# Authors

 + [Sheng Dai](https://daisheng.org), Associate Professor, School of Economics, Zhongnan University of Economics and Law.
 + [Yu-Hsueh Fang](https://github.com/Fangop), Computer Engineer, Institute of Manufacturing Information and Systems, National Cheng Kung University.
 + [Chia-Yen Lee](http://polab.im.ntu.edu.tw/), Professor, College of Management, National Taiwan University.
 + [Timo Kuosmanen](https://www.researchgate.net/profile/Timo_Kuosmanen), Professor, Turku School of Economics, University of Turku.

# Citation

If you use [pyStoNED](https://pypi.org/project/pystoned/) for published work, we encourage you to cite our following paper and other related [works](https://pystoned.readthedocs.io/en/latest/citing/index.html). We appreciate it.

> Dai S, Fang YH, Lee CY, Kuosmanen T. (2024). pyStoNED: A Python Package for Convex Regression and Frontier Estimation. **Journal of Statistical Software**. 111, 1-43.
