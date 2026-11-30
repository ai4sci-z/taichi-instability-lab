from __future__ import annotations

import time
import unittest

from run_openfoam_case import advance_to_end_time, validate_time_controls


class OpenFOAMTimeControlTests(unittest.TestCase):
    def test_end_time_delta_t_and_write_interval_control_execution(self) -> None:
        limits: list[float] = []
        validations: list[tuple[int, float]] = []
        writes: list[tuple[int, float, str]] = []

        def advance(step: int, limit: float) -> float:
            limits.append(limit)
            return limit

        def validate(step: int, step_dt: float) -> dict[str, float]:
            validations.append((step, step_dt))
            return {"dt": step_dt}

        def write(step: int, simulation_time: float, reason: str) -> str:
            writes.append((step, simulation_time, reason))
            return format(simulation_time, ".17g")

        completed, final_time, diagnostics, layers = advance_to_end_time(
            advance_step=advance,
            validate_step=validate,
            write_layer=write,
            initial_diagnostics={"dt": None},
            input_time=2.0,
            end_time=3.0,
            max_dt=0.3,
            max_steps=10,
            check_every=3,
            write_interval=2,
            started=time.perf_counter(),
        )

        self.assertEqual(completed, 4)
        self.assertEqual(final_time, 3.0)
        self.assertEqual(limits[:3], [0.3, 0.3, 0.3])
        self.assertAlmostEqual(limits[3], 0.1)
        self.assertEqual([item[0] for item in validations], [3, 4])
        self.assertAlmostEqual(validations[-1][1], 0.1)
        self.assertAlmostEqual(diagnostics["dt"], 0.1)
        self.assertEqual([layer["step"] for layer in layers], [0, 2, 4])
        self.assertEqual([item[2] for item in writes], ["initial", "writeInterval", "endTime"])
        self.assertEqual(layers[-1]["simulation_time"], 3.0)

    def test_max_steps_is_a_failing_safety_limit(self) -> None:
        writes: list[tuple[int, float, str]] = []
        progress: dict[str, object] = {}

        def write(step: int, simulation_time: float, reason: str) -> str:
            writes.append((step, simulation_time, reason))
            return str(simulation_time)

        with self.assertRaisesRegex(RuntimeError, "not reached within maxSteps=4"):
            advance_to_end_time(
                advance_step=lambda _step, limit: limit,
                validate_step=lambda _step, step_dt: {"dt": step_dt},
                write_layer=write,
                initial_diagnostics={"dt": None},
                input_time=0.0,
                end_time=1.0,
                max_dt=0.2,
                max_steps=4,
                check_every=2,
                write_interval=2,
                started=time.perf_counter(),
                progress_state=progress,
            )
        self.assertEqual([item[0] for item in writes], [0, 2, 4])
        self.assertNotEqual(writes[-1][1], 1.0)
        self.assertEqual(progress["completed_steps"], 4)
        self.assertAlmostEqual(float(progress["simulation_time"]), 0.8)
        self.assertLessEqual(float(progress["max_observed_dt"]), 0.2)

    def test_rejects_end_time_not_after_input_time(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be greater than input time"):
            validate_time_controls(1.0, 1.0, 0.1, 10, 1)


if __name__ == "__main__":
    unittest.main()
