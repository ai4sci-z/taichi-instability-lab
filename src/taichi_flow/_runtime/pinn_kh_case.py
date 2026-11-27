"""Shared, explicit initial-value problem for PINN and Taichi comparisons."""
from __future__ import annotations

import numpy as np


CASE_CONFIG = {
    "case_id": "kh-smooth-single-v1",
    "lx": 3.0,
    "ly": 1.0,
    "gamma": 5.0 / 3.0,
    "shear_delta": 0.05,
    "perturbation_width": 0.1,
    "perturbation_amplitude": 0.01,
    "mode": 3,
    "pressure": 2.5,
    "boundary_x": "periodic",
    "boundary_y": "fixed initial far-field values",
    "relation_to_original": "Smooth single shear layer and periodic small perturbation; not the original discontinuous initial condition.",
}


def initial_primitive_numpy(x, y, config=None):
    c = CASE_CONFIG if config is None else config
    xx, yy = np.broadcast_arrays(np.asarray(x, dtype=np.float64),
                                 np.asarray(y, dtype=np.float64))
    eta = yy / c["ly"]
    layer = 0.5 * (1.0 - np.tanh((eta - 0.5) / c["shear_delta"])
                   / np.tanh(0.5 / c["shear_delta"]))
    density = 1.0 + layer
    velocity_x = layer - 0.5
    velocity_y = (c["perturbation_amplitude"]
                  * np.sin(2 * np.pi * c["mode"] * xx / c["lx"])
                  * np.exp(-((eta - 0.5) / c["perturbation_width"]) ** 2)
                  * 4.0 * eta * (1.0 - eta))
    return {"density": density, "velocity_x": velocity_x,
            "velocity_y": velocity_y,
            "pressure": np.full_like(density, c["pressure"])}


def conserved_numpy(primitive, gamma=CASE_CONFIG["gamma"]):
    rho = primitive["density"]
    ux, uy = primitive["velocity_x"], primitive["velocity_y"]
    energy = primitive["pressure"] / (gamma - 1) + 0.5 * rho * (ux**2 + uy**2)
    return np.stack((rho, rho * ux, rho * uy, energy), axis=-1)
