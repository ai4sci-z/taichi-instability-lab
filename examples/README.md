# OpenFOAM bridge examples

`openfoam-rt` and `openfoam-kh` are small, nonzero-time OpenFOAM cases used by
the installed-package CUDA acceptance. They are self-contained input cases;
the Taichi solver writes to the new `run/` directory selected by each
`system/taichiDict`.

From an installed module environment, run one case with:

```bash
taichiFoam -case examples/openfoam-rt
taichiFoam -case examples/openfoam-kh
```

The cases use two CUDA steps from an initial field layer. They are interface
smoke tests, not spatial-convergence or long-time instability benchmarks.
The input fields and mesh are kept unchanged by the bridge.
