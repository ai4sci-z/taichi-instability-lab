from __future__ import annotations

import unittest

import numpy as np

import pinn_kh
from pinn_kh_case import CASE_CONFIG, conserved_numpy, initial_primitive_numpy


class PinnKhNumpyTests(unittest.TestCase):
    def test_regularized_initial_condition_and_conserved_state(self) -> None:
        x = np.linspace(0.0, CASE_CONFIG["lx"], 13)[:, None]
        y = np.linspace(0.0, CASE_CONFIG["ly"], 9)[None, :]
        primitive = initial_primitive_numpy(x, y)
        conserved = conserved_numpy(primitive)

        self.assertEqual(conserved.shape, (13, 9, 4))
        self.assertTrue(np.isfinite(conserved).all())
        self.assertTrue(np.all(primitive["density"] > 0.0))
        self.assertTrue(np.all(primitive["pressure"] > 0.0))
        np.testing.assert_allclose(primitive["density"][:, 0], 2.0)
        np.testing.assert_allclose(primitive["density"][:, -1], 1.0)
        np.testing.assert_allclose(primitive["velocity_x"][:, 0], 0.5)
        np.testing.assert_allclose(primitive["velocity_x"][:, -1], -0.5)
        np.testing.assert_allclose(primitive["velocity_y"][:, [0, -1]], 0.0)
        np.testing.assert_allclose(primitive["velocity_y"][0], primitive["velocity_y"][-1], atol=1e-15)

    def test_prediction_domain_rejection(self) -> None:
        config = pinn_kh.case_config(0.5)
        x = np.asarray([0.25, 2.75])
        y = np.asarray([0.1, 0.9])
        observed_x, observed_y = pinn_kh.validate_prediction_coordinates(x, y, 0.5, config)
        np.testing.assert_array_equal(observed_x, x)
        np.testing.assert_array_equal(observed_y, y)
        with self.assertRaisesRegex(ValueError, "training interval"):
            pinn_kh.validate_prediction_coordinates(x, y, 0.5001, config)
        with self.assertRaisesRegex(ValueError, "training domain"):
            pinn_kh.validate_prediction_coordinates(np.asarray([-0.1, 1.0]), y, 0.1, config)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            pinn_kh.validate_prediction_coordinates(x[::-1], y, 0.1, config)


@unittest.skipIf(pinn_kh.torch is None, "PyTorch is not installed in the local test environment")
class PinnKhTorchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.torch = pinn_kh.torch
        self.torch.manual_seed(7)
        self.config = pinn_kh.case_config(0.5)
        self.model_config = pinn_kh.ModelConfig(width=16, depth=2, fourier_modes=3, time_end=0.5)
        self.model = pinn_kh.PeriodicEulerPINN(self.model_config, self.config).to(dtype=self.torch.float64)

    def test_torch_initial_condition_matches_shared_numpy_formula(self) -> None:
        x = self.torch.linspace(0.0, 3.0, 11, dtype=self.torch.float64)
        y = self.torch.linspace(0.0, 1.0, 11, dtype=self.torch.float64)
        torch_fields = pinn_kh.initial_primitive_torch(x, y, self.config)
        numpy_fields = initial_primitive_numpy(x.numpy(), y.numpy())
        for name in numpy_fields:
            np.testing.assert_allclose(torch_fields[name].detach().numpy(), numpy_fields[name], rtol=1e-13, atol=1e-13)

    def test_hard_initial_boundary_and_periodicity_constraints(self) -> None:
        x = self.torch.tensor([0.0, 0.7, 3.0], dtype=self.torch.float64)
        y = self.torch.tensor([0.2, 0.5, 0.8], dtype=self.torch.float64)
        at_initial = self.model(self.torch.stack((x, y, self.torch.zeros_like(x)), dim=1))
        expected = pinn_kh.initial_primitive_torch(x, y, self.config)
        for name in ("density", "velocity_x", "velocity_y", "pressure"):
            self.torch.testing.assert_close(at_initial[name], expected[name], rtol=0.0, atol=1e-14)

        boundary_x = self.torch.tensor([0.4, 1.2], dtype=self.torch.float64)
        boundary_y = self.torch.tensor([0.0, 1.0], dtype=self.torch.float64)
        boundary_t = self.torch.full_like(boundary_x, 0.3)
        at_boundary = self.model(self.torch.stack((boundary_x, boundary_y, boundary_t), dim=1))
        expected_boundary = pinn_kh.initial_primitive_torch(boundary_x, boundary_y, self.config)
        for name in ("density", "velocity_x", "velocity_y", "pressure"):
            self.torch.testing.assert_close(at_boundary[name], expected_boundary[name], rtol=0.0, atol=1e-14)

        periodic = self.torch.tensor([[0.0, 0.37, 0.2], [3.0, 0.37, 0.2]], dtype=self.torch.float64)
        fields = self.model(periodic)
        for name in ("density", "velocity_x", "velocity_y", "pressure"):
            self.torch.testing.assert_close(fields[name][0], fields[name][1], rtol=1e-12, atol=1e-12)

    def test_constant_state_has_zero_euler_residual(self) -> None:
        torch = self.torch

        class ConstantState(torch.nn.Module):
            def forward(self, coordinates):
                rho = torch.ones_like(coordinates[:, 0]) * 1.5
                ux = torch.ones_like(rho) * 0.2
                uy = torch.ones_like(rho) * -0.1
                pressure = torch.ones_like(rho) * 2.5
                energy = pressure / (5.0 / 3.0 - 1.0) + 0.5 * rho * (ux.square() + uy.square())
                return {
                    "density": rho,
                    "velocity_x": ux,
                    "velocity_y": uy,
                    "pressure": pressure,
                    "energy": energy,
                    "conserved": torch.stack((rho, rho * ux, rho * uy, energy), dim=1),
                }

        coordinates = torch.rand((17, 3), dtype=torch.float64)
        residual, _ = pinn_kh.euler_residuals(ConstantState(), coordinates, 5.0 / 3.0, create_graph=True)
        torch.testing.assert_close(residual, torch.zeros_like(residual), rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
