# Validation notes

## Periodic entropy wave

The entropy-wave case transports a smooth density perturbation through one
periodic domain traversal. Its analytic solution provides a direct error norm
for the spatial and temporal discretization.

```bash
taichi-flow validate-entropy -- \
  --solver enhanced \
  --arch cpu \
  --precision f64 \
  --grids 48x16 96x32 192x64 \
  --output-dir entropy-validation
```

The recorded CUDA double-precision run at `t = 3` produced:

| Grid | Density L1 | Density L2 | Density Linf | Order from L2 |
|---:|---:|---:|---:|---:|
| 48 x 16 | 1.140795e-3 | 1.268439e-3 | 1.808411e-3 | - |
| 96 x 32 | 2.855218e-4 | 3.171911e-4 | 4.508300e-4 | 1.99963 |
| 192 x 64 | 7.139248e-5 | 7.929954e-5 | 1.124301e-4 | 1.99997 |

The error curve follows the second-order reference slope.

![Entropy-wave convergence](images/entropy-wave-convergence.png)

## Rayleigh-Taylor case

The Rayleigh-Taylor test starts from a perturbed density interface in a
gravitational field. The high-resolution run uses a `1200 x 3600` grid. The
interface rolls up into paired mushroom structures while retaining the
expected vertical symmetry.

![Rayleigh-Taylor multifield view](images/rayleigh-taylor-fields.png)

## Kelvin-Helmholtz case

The Kelvin-Helmholtz test starts from a perturbed shear layer. The baseline
high-resolution run uses a `1200 x 400` grid. Vorticity concentrates along the
shear interface and develops into the characteristic rolled-up structures.

![Kelvin-Helmholtz multifield view](images/kelvin-helmholtz-fields.png)

## Runtime checks

The package performs four checks before a configured run starts:

1. the JSON schema and parameter ranges are validated;
2. the bundled runtime is checked against its SHA-256 manifest;
3. output paths are resolved relative to the case file and protected from
   accidental overwrite;
4. the run manifest records the resolved configuration, runtime hash and final
   process state.

Checkpoint files are written inside the run directory and can be used as the
input to a new output directory. This keeps completed and resumed runs
separate.
