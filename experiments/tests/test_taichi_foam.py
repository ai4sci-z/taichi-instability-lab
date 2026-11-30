import tempfile
import unittest
from pathlib import Path

from taichi_foam import ConfigurationError, build_solver_command, load_configuration


CONTROL = """FoamFile
{
    format ascii;
    class dictionary;
    object controlDict;
}
application taichiFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 1;
deltaT 0.1;
writeControl timeStep;
writeInterval 1;
runTimeModifiable false;
"""


def taichi_dict(output_dir: str) -> str:
    return f"""FoamFile
{{
    format ascii;
    class dictionary;
    object taichiDict;
}}
solver rt;
maxSteps 20;
cfl 0.5;
arch cpu;
precision f64;
checkEvery 1;
outputDir \"{output_dir}\";
nativeValidation true;
"""


class TaichiFoamConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.case = self.root / "input case"
        (self.case / "system").mkdir(parents=True)
        (self.case / "system" / "controlDict").write_text(CONTROL)

    def tearDown(self):
        self.temporary.cleanup()

    def test_loads_explicit_configuration(self):
        output = self.root / "output case"
        (self.case / "system" / "taichiDict").write_text(
            taichi_dict(str(output))
        )
        config = load_configuration(self.case)
        self.assertEqual(config.input_time, "0")
        self.assertEqual(config.end_time, 1.0)
        self.assertEqual(config.max_dt, 0.1)
        self.assertEqual(config.write_interval, 1)
        self.assertEqual(config.max_steps, 20)
        self.assertEqual(config.output_dir, output.resolve())
        command = build_solver_command(config)
        self.assertIn("--solver", command)
        self.assertIn("rt", command)
        self.assertIn("--arch", command)
        self.assertIn("cpu", command)
        self.assertEqual(command[command.index("--end-time") + 1], "1.0")
        self.assertEqual(command[command.index("--max-dt") + 1], "0.1")
        self.assertEqual(command[command.index("--write-interval") + 1], "1")
        self.assertEqual(command[command.index("--max-steps") + 1], "20")
        self.assertNotIn("--steps", command)

    def test_rejects_output_inside_input_case(self):
        (self.case / "system" / "taichiDict").write_text(
            taichi_dict("postProcessing/taichiFoam")
        )
        with self.assertRaisesRegex(ConfigurationError, "outside the input case"):
            load_configuration(self.case)

    def test_rejects_wrong_control_application(self):
        (self.case / "system" / "controlDict").write_text(
            CONTROL.replace("application taichiFoam", "application rhoPimpleFoam")
        )
        (self.case / "system" / "taichiDict").write_text(
            taichi_dict(str(self.root / "output"))
        )
        with self.assertRaisesRegex(ConfigurationError, "application must be"):
            load_configuration(self.case)

    def test_rejects_unknown_taichi_entry(self):
        value = taichi_dict(str(self.root / "output")) + "typoKey 1;\n"
        (self.case / "system" / "taichiDict").write_text(value)
        with self.assertRaisesRegex(ConfigurationError, "unsupported entries"):
            load_configuration(self.case)

    def test_rejects_wrong_taichi_dictionary_object(self):
        value = taichi_dict(str(self.root / "output")).replace(
            "object taichiDict", "object controlDict"
        )
        (self.case / "system" / "taichiDict").write_text(value)
        with self.assertRaisesRegex(ConfigurationError, "object must be taichiDict"):
            load_configuration(self.case)

    def test_rejects_zero_length_time_window(self):
        (self.case / "system" / "controlDict").write_text(
            CONTROL.replace("endTime 1", "endTime 0")
        )
        (self.case / "system" / "taichiDict").write_text(
            taichi_dict(str(self.root / "output"))
        )
        with self.assertRaisesRegex(ConfigurationError, "startTime < endTime"):
            load_configuration(self.case)

    def test_rejects_runtime_dictionary_reload(self):
        (self.case / "system" / "controlDict").write_text(
            CONTROL.replace("runTimeModifiable false", "runTimeModifiable true")
        )
        (self.case / "system" / "taichiDict").write_text(
            taichi_dict(str(self.root / "output"))
        )
        with self.assertRaisesRegex(ConfigurationError, "must be false"):
            load_configuration(self.case)

    def test_rejects_unsupported_output_and_time_controls(self):
        (self.case / "system" / "taichiDict").write_text(
            taichi_dict(str(self.root / "output"))
        )
        for entry, message in (
            ("writeFormat binary;", "writeFormat must be ascii"),
            ("adjustTimeStep false;", "unsupported time controls: adjustTimeStep"),
            ("adjustTimeStep true;", "unsupported time controls: adjustTimeStep"),
            ("maxCo 0.5;", "unsupported time controls: maxCo"),
        ):
            with self.subTest(entry=entry):
                (self.case / "system" / "controlDict").write_text(
                    CONTROL + entry + "\n"
                )
                with self.assertRaisesRegex(ConfigurationError, message):
                    load_configuration(self.case)

    def test_rejects_legacy_steps_key(self):
        value = taichi_dict(str(self.root / "output")).replace(
            "maxSteps 20", "steps 20"
        )
        (self.case / "system" / "taichiDict").write_text(value)
        with self.assertRaisesRegex(ConfigurationError, "unsupported entries: steps"):
            load_configuration(self.case)


if __name__ == "__main__":
    unittest.main()
