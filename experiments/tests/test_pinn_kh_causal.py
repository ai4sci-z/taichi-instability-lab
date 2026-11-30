from __future__ import annotations

import math
import unittest

import numpy as np

import pinn_kh
import pinn_kh_causal as causal


class CausalPinnNumpyTests(unittest.TestCase):
    def test_curriculum_is_strict_and_reaches_planned_time(self):
        stages = causal.validate_curriculum_stages(causal.CURRICULUM_STAGES)
        self.assertEqual(stages, (0.025, 0.05, 0.10, 0.25, 0.50))
        self.assertTrue(all(left < right for left, right in zip(stages, stages[1:])))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            causal.validate_curriculum_stages((0.025, 0.025, 0.5))
        with self.assertRaisesRegex(ValueError, "must end"):
            causal.validate_curriculum_stages((0.025, 0.25))

    def test_batch_allocation_is_exact_for_arbitrary_sizes(self):
        self.assertEqual(
            causal.sampling_batch_counts(32768),
            {"initial": 4096, "near_zero": 8192, "uniform": 20480},
        )
        for batch_size in (1, 2, 7, 31, 4097):
            counts = causal.sampling_batch_counts(batch_size)
            self.assertEqual(sum(counts.values()), batch_size)
            self.assertTrue(all(value >= 0 for value in counts.values()))

    def test_time_sampler_contains_exact_initial_and_bounded_early_points(self):
        batch_size = 103
        stage_time_max = 0.025
        counts = causal.sampling_batch_counts(batch_size)
        times = causal.sample_causal_times_numpy(
            batch_size, stage_time_max, seed=20261014
        )
        initial_end = counts["initial"]
        near_end = initial_end + counts["near_zero"]
        np.testing.assert_array_equal(times[:initial_end], 0.0)
        self.assertTrue(np.all(times[initial_end:near_end] >= 0.0))
        self.assertTrue(
            np.all(times[initial_end:near_end] <= causal.NEAR_ZERO_TIME_CAP)
        )
        self.assertTrue(np.all(times[near_end:] >= 0.0))
        self.assertTrue(np.all(times[near_end:] <= stage_time_max))

    def test_equation_weights_equalize_recorded_frozen_contributions(self):
        baseline = np.asarray(causal.FROZEN_INITIAL_COMPONENT_MSE)
        weights = np.asarray(causal.derive_equation_weights(baseline))
        contributions = baseline * weights
        expected = math.exp(float(np.log(baseline).mean()))
        np.testing.assert_allclose(contributions, expected, rtol=2e-15, atol=0.0)
        self.assertGreater(weights[2], 20.0)
        metadata = causal.equation_weight_metadata()
        self.assertEqual(metadata["formula"], causal.WEIGHT_FORMULA)
        np.testing.assert_allclose(metadata["weights"], weights, rtol=0.0, atol=0.0)

    def test_completed_stage_controls_checkpoint_time_scope(self):
        none = causal.stage_completion_metadata(-1)
        first = causal.stage_completion_metadata(0)
        third = causal.stage_completion_metadata(2)
        final = causal.stage_completion_metadata(4)
        self.assertEqual(none["trained_time_max"], 0.0)
        self.assertEqual(first["trained_time_max"], 0.025)
        self.assertEqual(third["trained_time_max"], 0.10)
        self.assertEqual(final["trained_time_max"], 0.50)
        self.assertEqual(third["validity_scope"], {"t": [0.0, 0.10]})

    def test_checkpoint_contract_rejects_false_trained_time(self):
        payload = {
            "schema_version": causal.SCHEMA_VERSION,
            "method": causal.METHOD,
            "reference_data_used_for_training": False,
            "curriculum_stages": list(causal.CURRICULUM_STAGES),
            "completed_stage_index": 1,
            "trained_time_max": 0.05,
            "validity_scope": {"t": [0.0, 0.05]},
            "case_config": pinn_kh.case_config(0.5),
        }
        causal._validate_checkpoint_payload(payload)
        payload["trained_time_max"] = 0.10
        with self.assertRaisesRegex(ValueError, "does not match"):
            causal._validate_checkpoint_payload(payload)

    def test_inference_rejects_uncompleted_future_stage(self):
        self.assertEqual(causal.validate_inference_time(0.05, 0.05), 0.05)
        with self.assertRaisesRegex(ValueError, "completed training interval"):
            causal.validate_inference_time(0.050001, 0.05)

    def test_server_defaults_match_the_bounded_run_contract(self):
        args = causal.build_parser().parse_args(
            ["train", "--output-dir", "unused", "--device", "cuda"]
        )
        self.assertEqual(args.batch_size, 32768)
        self.assertEqual(args.steps_per_stage, 1200)
        self.assertEqual(args.wall_time_limit_seconds, 900.0)
        self.assertEqual(args.steps_per_stage * len(causal.CURRICULUM_STAGES), 6000)


@unittest.skipIf(causal.torch is None, "PyTorch is not installed in the local test environment")
class CausalPinnTorchTests(unittest.TestCase):
    def test_small_output_initialization_preserves_ic_and_hidden_gradients(self):
        torch = causal.torch
        torch.manual_seed(20261014)
        config = pinn_kh.case_config(0.5)
        model = pinn_kh.PeriodicEulerPINN(
            pinn_kh.ModelConfig(width=16, depth=2, velocity_y_scale=0.02), config
        ).double()
        causal.scale_initial_output(model, 1e-3)
        coordinates = torch.tensor(
            [[0.25, 0.48, 0.0], [0.6, 0.52, 0.0], [1.2, 0.45, 0.0]],
            dtype=torch.float64, requires_grad=True,
        )
        initial = pinn_kh.initial_primitive_torch(coordinates[:, 0], coordinates[:, 1], config)
        fields = model(coordinates)
        for name in initial:
            torch.testing.assert_close(fields[name], initial[name], rtol=0, atol=0)
        loss, _ = causal.weighted_physics_loss(model, coordinates, config)
        loss.backward()
        gradient = model.network[0].weight.grad
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().max()), 0.0)

    def test_tiny_model_uses_one_combined_causal_batch(self):
        torch = causal.torch
        device = torch.device("cpu")
        dtype = torch.float64
        generator = torch.Generator(device=device)
        generator.manual_seed(123)
        config = pinn_kh.case_config(0.5)
        coordinates = causal.sample_causal_collocation(
            32,
            0.025,
            config,
            device=device,
            dtype=dtype,
            generator=generator,
            interface_fraction=0.5,
            interface_sigma=0.1,
        )
        counts = causal.sampling_batch_counts(32)
        self.assertEqual(int((coordinates[:, 2] == 0).sum()), counts["initial"])
        self.assertLessEqual(float(coordinates[:, 2].max()), 0.025)

        model_config = pinn_kh.ModelConfig(
            width=8, depth=1, fourier_modes=2, time_end=0.5
        )
        model = pinn_kh.PeriodicEulerPINN(model_config, config).to(dtype=dtype)
        loss, details = causal.weighted_physics_loss(model, coordinates, config)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertEqual(tuple(details["component_losses"].shape), (4,))
        loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_time_bands_do_not_select_only_interface_focused_rows(self):
        torch = causal.torch
        generator = torch.Generator(device="cpu").manual_seed(123)
        coordinates = causal.sample_causal_collocation(
            32768, 0.5, pinn_kh.case_config(0.5), device=torch.device("cpu"),
            dtype=torch.float64, generator=generator,
            interface_fraction=0.5, interface_sigma=0.1,
        )
        for rows in (coordinates[:16384], coordinates[16384:]):
            self.assertAlmostEqual(float((rows[:, 2] == 0).double().mean()), 0.125, delta=0.015)
            self.assertGreater(float((rows[:, 2] > 0.25).double().mean()), 0.25)


if __name__ == "__main__":
    unittest.main()
