# Taichi Instability Lab

GPU-accelerated solvers and reproducible test cases for two-dimensional
compressible Rayleigh-Taylor and Kelvin-Helmholtz instabilities.

The project combines a Taichi CFD core with a small Python package that handles
case configuration, checkpointing, result inspection and OpenFOAM field-file
exchange. CPU and CUDA backends use the same case format, so a small local run
can be moved to a GPU machine without changing the solver setup.

![Rayleigh-Taylor density field](docs/images/rayleigh-taylor-1200x3600.png)

## Numerical methods

Both solvers advance the two-dimensional compressible Euler equations on a
uniform Cartesian grid.

- **Rayleigh-Taylor:** component-wise WENO-Z reconstruction, Roe-speed scalar
  dissipation, SSP-RK3 time integration and a gravitational source term.
- **Kelvin-Helmholtz:** Jameson central discretization with second- and
  fourth-order artificial dissipation and four-stage time integration.
- **Smooth-wave validation:** periodic entropy-wave transport with an analytic
  one-period reference solution.

The runtime includes wall-time checkpoints, restart support, CPU/CUDA backend
selection, single/double precision and JSON run manifests.

## Installation

Python 3.11 or 3.12 is required.

```bash
git clone https://github.com/ai4sci-z/taichi-instability-lab.git
cd taichi-instability-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

Check the local environment:

```bash
taichi-flow doctor
```

## Quick start

Create and run a small Rayleigh-Taylor case:

```bash
taichi-flow init rt-demo --solver rayleigh-taylor
taichi-flow run --config rt-demo/case.json --dry-run
taichi-flow run --config rt-demo/case.json
taichi-flow inspect rt-demo/run
```

For Kelvin-Helmholtz, change the solver name:

```bash
taichi-flow init kh-demo --solver kelvin-helmholtz-baseline
taichi-flow run --config kh-demo/case.json
```

Ready-to-edit configurations are available in
[`examples/rt-case.json`](examples/rt-case.json) and
[`examples/kh-case.json`](examples/kh-case.json). Set
`execution.backend` to `cuda` for an NVIDIA GPU supported by Taichi.

## Validation

The periodic entropy-wave benchmark was run on three successively refined
grids in CUDA double precision. Density error decreases by a factor of four at
each refinement, matching second-order convergence.

| Grid | Density L2 error | Observed order |
|---:|---:|---:|
| 48 x 16 | 1.268439e-3 | - |
| 96 x 32 | 3.171911e-4 | 1.99963 |
| 192 x 64 | 7.929954e-5 | 1.99997 |

Mass variation remains at floating-point roundoff. The full command and the
remaining checks are listed in [the validation notes](docs/validation.md).

![Entropy-wave convergence](docs/images/entropy-wave-convergence.png)

## OpenFOAM exchange

`taichiFoam` converts a configured Taichi run into an OpenFOAM case containing
the mesh and the `rho`, `U` and `p` fields. The bridge is file-based: OpenFOAM
utilities can inspect and post-process the generated case while the numerical
time integration remains in the Taichi solver.

```bash
taichiFoam --help
taichi-flow acceptance -- --help
```

Two small exported cases are included in `examples/openfoam-rt` and
`examples/openfoam-kh`.

## PINN experiment

An optional physics-informed neural network is included for the smooth,
single-shear Kelvin-Helmholtz case over `0 <= t <= 0.5`. Install a PyTorch build
matching the host CUDA runtime before using the PINN commands. The tested CUDA
12.8 package set is recorded in `requirements-pinn-cu128.txt`.

```bash
taichi-flow pinn -- --help
taichi-flow pinn-foam -- --help
```

## Tests

```bash
python -m unittest discover -s tests -v
taichi-flow validate-entropy -- --help
```

## Repository layout

```text
src/taichi_flow/       installable package and solver runtime
examples/              JSON configurations and OpenFOAM field exports
tests/                 configuration and interface tests
validation/            acceptance and grid-refinement scripts
experiments/           CFD and PINN reproduction scripts and integration tests
docs/                  numerical validation notes and result figures
```

See [experiment commands](experiments/README.md) for the CPU smoke suite,
GPU benchmarks, and PINN reference runs.
