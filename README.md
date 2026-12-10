<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/pycd-logo-dark.svg">
    <img src="docs/images/pycd-logo.svg" alt="PyCD: Python-based Charge Dynamics" width="420">
  </picture>
</p>

Python-based Charge Dynamics (PyCD)
===================================
[//]: # (Badges)
[![Tests](https://github.com/vpasumarthi/PyCD/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/vpasumarthi/PyCD/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/License-MPL%202.0-brightgreen.svg)](https://opensource.org/licenses/MPL-2.0)
[![Version](https://img.shields.io/badge/version-v4.0-blue)](https://github.com/vpasumarthi/PyCD/tree/v4.0)
[![python](https://img.shields.io/badge/python-3.7%2B-blue)](https://github.com/vpasumarthi/PyCD)
[![Documentation Status](https://readthedocs.org/projects/pycd/badge/?version=latest)](https://pycd.readthedocs.io/en/latest/?badge=latest)
[![DOI](https://zenodo.org/badge/90578885.svg)](https://zenodo.org/badge/latestdoi/90578885)

Open-source, cross-platform application supporting lattice-based kinetic Monte Carlo simulations in crystalline systems

![PyCD workflow: set up, pre-production, the KMC engine event loop and analysis](docs/images/pycd_architecture.png)

Documentation available at [`pycd.readthedocs.io`](https://pycd.readthedocs.io/en/latest/).

## Package Installation

### For production:

```bash
# Clone this repository
$ git clone https://github.com/vpasumarthi/PyCD.git

# Navigate to root directory
$ cd PyCD

# Perform a local installation of package with Pip 
$ pip install -e .
```

### For development:

Use Python 3.10 or newer; CI validates Python 3.10 and 3.11.

```bash
# Create a new conda environment
$ conda create -n pycd-env python=3.11

# Activate the new conda environment
$ conda activate pycd-env

# Clone this repository
$ git clone https://github.com/vpasumarthi/PyCD.git

# Navigate to root directory
$ cd PyCD

# Install PyCD in editable mode, its dependencies, and development tools
$ python -m pip install -r requirements.txt
$ python -m pip check
$ python -m pytest -q PyCD/tests
```

### Copyright

Copyright (c) 2020, Viswanath Pasumarthi


#### Acknowledgements
 
Project based on the 
[Computational Molecular Science Python Cookiecutter](https://github.com/molssi/cookiecutter-cms) version 1.1.


