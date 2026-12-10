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

## How PyCD works

A simulation runs in four steps, shown as the four rows of the figure. Each step is a Python function that reads the input files in a run directory.

1. **Set up** (`material_setup`). Reads the crystal structure (`POSCAR`) and the material parameters (`sys_config.yml`), builds the hopping-neighbor list from distance cutoffs, and precomputes the Ewald electrostatic terms for the fixed lattice. Periodic boundaries are set for each axis, so the same code handles bulk crystals, slabs and finite particles.
2. **Pre-production** (`material_preprod`). Reads `simulation_parameters.yml`, places dopants (randomly, as a gradient, in pairs or at chosen sites) and creates one folder per trajectory, each with its own random seed.
3. **Run** (`material_run`). The kinetic Monte Carlo engine uses the variable step size method. It computes the rate of every allowed event, selects one in proportion to its rate, advances the clock by a random time step drawn from the total rate, updates the site occupancy, and repeats until the end time. Hopping rates follow Marcus/Holstein theory, with energy changes from the Ewald terms and any applied electric field. With a field applied, the run also reports the drift mobility.
4. **Analysis** (`material_msd`). Computes the mean square displacement and diffusivity from the trajectories.

Polaron hopping is the event class implemented today. Photon absorption, exciton dissociation, recombination and surface redox, also shown in the engine, are planned extensions toward simulating how charge carriers are generated, move and react in a photoelectrode.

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


