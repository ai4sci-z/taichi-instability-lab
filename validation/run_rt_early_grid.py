#!/usr/bin/env python3
"""Independent installed-wheel CUDA RT comparison at the common time t=1."""
import concurrent.futures
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np

INSTALL = Path('/workspace/taichi-flow-installed-0.1.0')
PYTHON = '/workspace/ti-env/bin/python'
ROOT = Path('/workspace/taichi-flow-rt-early-grid-0.1.0')
CLI = [PYTHON, str(INSTALL / 'bin/taichi-flow')]
ENV = dict(os.environ, PYTHONPATH=str(INSTALL), OMP_NUM_THREADS='2',
           OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def run_grid(nx):
    folder = ROOT / f'rt-{nx}x{3 * nx}'
    config = {
        'schema_version': 1, 'solver': 'rayleigh-taylor',
        'grid': {'nx': nx, 'ny': 3 * nx},
        'time': {'target': 1.0, 'max_steps': 200000, 'cfl': .5, 'max_dt': None},
        'execution': {'backend': 'cuda', 'precision': 'f64', 'block_dim': None,
                      'progress_every': 500, 'telemetry_ms': 2000,
                      'checkpoint_every_seconds': 120, 'wall_time_limit_seconds': 1800},
        'paths': {'output_dir': str(folder), 'checkpoint_path': None,
                  'resume_from': None, 'reference_npz': None},
    }
    config_path = ROOT / f'config-{nx}.json'
    write(config_path, config)
    command = CLI + ['run', '--config', str(config_path)]
    started = time.time()
    with (ROOT / f'cli-{nx}.log').open('x') as log:
        result = subprocess.run(command, env=ENV, stdout=log, stderr=subprocess.STDOUT)
    receipt = {'command': command, 'exit_code': result.returncode,
               'elapsed_wall_seconds': time.time() - started, 'grid': [nx, nx * 3]}
    write(ROOT / f'process-{nx}.json', receipt)
    if result.returncode:
        raise RuntimeError(f'grid {nx}: exit {result.returncode}')
    metadata = json.loads((folder / 'rayleigh_taylor_summary.json').read_text())
    assert metadata['status'] == 'ok', metadata
    assert abs(metadata['simulation_time'] - 1.) < 1e-12, metadata
    data_path = folder / 'rayleigh_taylor_final.npz'
    with np.load(data_path, allow_pickle=False) as data:
        assert abs(float(data['simulation_time']) - 1.) < 1e-12
        state = data['conserved'].copy()
        arrays = {key: {'shape': list(data[key].shape), 'dtype': data[key].dtype.str,
                       'c_order_sha256': hashlib.sha256(np.ascontiguousarray(data[key]).tobytes()).hexdigest(),
                       'finite': bool(np.isfinite(data[key]).all())} for key in data.files}
        assert all(v['finite'] for v in arrays.values())
    primitive = primitives(state)
    assert primitive['density'].min() > 0 and primitive['pressure'].min() > 0
    receipt.update(npz_sha256=sha(data_path), summary=metadata, arrays=arrays)
    write(ROOT / f'validated-{nx}.json', receipt)
    bundle = ROOT / f'rt-{nx}x{3 * nx}-fields.zip'
    with (ROOT / f'pack-{nx}.log').open('x') as log:
        subprocess.run(CLI + ['pack', '--', '--source', str(data_path), '--output', str(bundle),
                             '--gamma', '1.4'], env=ENV, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(json.dumps({'completed_grid': nx, 'steps': metadata['completed_steps'],
                      'bundle_bytes': bundle.stat().st_size, 'bundle_sha256': sha(bundle)}), flush=True)
    return state


def primitives(q):
    rho = q[..., 0]
    return {'density': rho, 'pressure': .4 * (q[..., 3] - .5 * (q[..., 1] ** 2 + q[..., 2] ** 2) / rho),
            'velocity': q[..., 1:3] / rho[..., None]}


def restrict(q, factor):
    nx, ny, nvar = q.shape
    return q.reshape(nx // factor, factor, ny // factor, factor, nvar).mean(axis=(1, 3))


def difference(coarse, fine):
    a, b = primitives(coarse), primitives(fine)
    answer = {}
    for name in a:
        difference = a[name] - b[name]
        norm = np.sqrt(np.mean(b[name] ** 2))
        answer[name] = {'rms_difference': float(np.sqrt(np.mean(difference ** 2))),
                        'relative_l2': float(np.sqrt(np.mean(difference ** 2)) / max(norm, 1e-300)),
                        'linf_difference': float(np.max(np.abs(difference)))}
    return answer


def main():
    ROOT.mkdir(exist_ok=False)
    shutil.copy2(__file__, ROOT / Path(__file__).name)
    shutil.copy2(INSTALL / 'taichi_flow/SOURCE_MANIFEST.json', ROOT / 'WHEEL_SOURCE_MANIFEST.json')
    provenance = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'wheel_sha256': sha('/workspace/taichi_flow_module-0.1.0-py3-none-any.whl'),
                  'driver_sha256': sha(__file__), 'install_root': str(INSTALL),
                  'environment': {k: ENV[k] for k in ['PYTHONPATH', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']}}
    write(ROOT / 'provenance.json', provenance)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        states = dict(zip([150, 300, 600], pool.map(run_grid, [150, 300, 600])))
    shared = {n: restrict(q, n // 150) for n, q in states.items()}
    metrics = {'target_time': 1., 'gamma': 1.4, 'method': 'Conservative area averaging of conserved fields before conversion to primitive variables.',
               'caveat': 'Inter-grid differences are not exact errors or a proof of asymptotic convergence. RT initial density is discontinuous.',
               'adjacent_grids': {'150_vs_300': difference(states[150], restrict(states[300], 2)),
                                  '300_vs_600': difference(states[300], restrict(states[600], 2))},
               'common_150_grid': {'150_vs_300': difference(shared[150], shared[300]),
                                   '300_vs_600': difference(shared[300], shared[600]),
                                   '150_vs_600': difference(shared[150], shared[600])}}
    for name in ('density', 'pressure', 'velocity'):
        a = metrics['common_150_grid']['150_vs_300'][name]['rms_difference']
        b = metrics['common_150_grid']['300_vs_600'][name]['rms_difference']
        metrics.setdefault('common_grid_difference_decreases', {})[name] = b < a
    write(ROOT / 'grid_comparison.json', metrics)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(9, 7), constrained_layout=True)
    for ax, n in zip(axs, (150, 300, 600)):
        im = ax.imshow(states[n][..., 0].T, origin='lower', extent=[0, .5, -.75, .75], vmin=1, vmax=2, cmap='viridis')
        ax.set_title(f'{n} x {3*n}, t=1'); ax.set_xlabel('x'); ax.set_ylabel('y')
    fig.colorbar(im, ax=axs, label='Density')
    fig.savefig(ROOT / 'rt_t1_grid_density.png', dpi=160); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    y = (np.arange(450) + .5) / 300 - .75
    profiles = {}
    for n in (150, 300, 600):
        p = primitives(shared[n]); rho = p['density'].mean(axis=0); v = p['velocity'][..., 1].mean(axis=0)
        axs[0].plot(rho, y, label=str(n)); axs[1].plot(v, y, label=str(n))
        profiles[str(n)] = {'mean_density': rho.tolist(), 'mean_velocity_y': v.tolist()}
    for ax, label in zip(axs, ('Mean density', 'Mean vertical velocity')):
        ax.set_xlabel(label); ax.set_ylabel('y'); ax.legend(); ax.grid(alpha=.3)
    fig.savefig(ROOT / 'rt_t1_mean_profiles.png', dpi=150); plt.close(fig)
    write(ROOT / 'profiles.json', {'y': y.tolist(), 'profiles': profiles})
    # Exact common-grid conserved states permit independent local comparison at low transfer cost.
    np.savez_compressed(ROOT / 'common_grid_comparison.npz', **{f'q{n}': q for n, q in shared.items()})
    excluded = {'rayleigh_taylor_final.npz', 'latest_checkpoint.npz', 'rayleigh_taylor_checkpoint.npz'}
    evidence_files = [p for p in ROOT.rglob('*') if p.is_file() and p.name not in excluded and p.suffix != '.zip']
    manifest = {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in evidence_files}
    write(ROOT / 'EVIDENCE_MANIFEST.json', manifest)
    package = ROOT / 'rt-t1-grid-evidence.zip'
    with zipfile.ZipFile(package, 'x', zipfile.ZIP_DEFLATED) as z:
        for p in evidence_files + [ROOT / 'EVIDENCE_MANIFEST.json']:
            z.write(p, str(p.relative_to(ROOT)))
    ready = {'status': 'complete', 'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'files': {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in ROOT.glob('*.zip')}}
    write(ROOT / 'ready.json', ready)
    print(json.dumps(ready), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if ROOT.is_dir():
            write(ROOT / 'FAILED.json', {'type': type(exc).__name__, 'message': str(exc)})
        raise
