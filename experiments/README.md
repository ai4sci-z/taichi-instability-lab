# Reproduce the experiments

Install the package from the repository root, then add the bundled runtime
to the import path for the standalone experiment scripts:

```sh
python -m pip install -e .
export PYTHONPATH="$PWD/src:$PWD/src/taichi_flow/_runtime:$PWD/experiments"
python experiments/run_suite.py --profile smoke --arch cpu
python -m unittest discover -s experiments/tests -v
```

Run `python experiments/run_boundary_flux_budget.py --help` for the
Kelvin–Helmholtz flux balance and `python experiments/run_gpu_benchmark.py
--help` for the CUDA throughput comparison. The reference profiles are in
`profiles.json`.

`python experiments/run_pinn_references.py --arch cpu` generates the two
smooth Kelvin–Helmholtz CFD reference grids. Pass a trained checkpoint to
`run_pinn_snapshot_validation.py --checkpoint` together with `--output-dir`.
Select `--pinn-method v2` for a checkpoint trained with the causal PINN.
The checkpoint and the CFD arrays are outputs of the training and reference
runs.

The short-time causal PINN example can be trained with the following settings:

```sh
taichi-flow pinn -- train --output-dir pinn-tiny --device cuda \
  --batch-size 65536 --steps-per-stage 600 --learning-rate 0.0003 \
  --output-init-scale 0.001 --velocity-y-scale 0.02 --validation-points 4096
```

Use the solver output arrays to regenerate the multifield figures:

```sh
python experiments/plot_cfd_multifield.py --rt rt-run/rayleigh_taylor_final.npz \
  --kh kh-run/kelvin_helmholtz_final.npz --output-dir cfd-figures
```

The panel crops use the domain coordinates defined by the RT and KH examples.
Use `--rt-time` or `--kh-time` if the archive has no simulation-time field.

To package an installed release, build a wheel from the repository root with
`python -m pip wheel --no-deps -w dist .`, then pass the wheel to
`python build_delivery.py --wheel <wheel> --output <archive.zip>`.
Run `python sync_runtime.py` to refresh the source manifest after a change to
the packaged runtime.
