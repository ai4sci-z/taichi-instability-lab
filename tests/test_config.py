import json
from pathlib import Path
import tempfile
import unittest

from taichi_flow.config import ConfigError, load_config, template


class ConfigTests(unittest.TestCase):
    def write(self, payload):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "case.json"
        path.write_text(json.dumps(payload))
        return path

    def test_relative_output_is_resolved_from_config(self):
        path = self.write(template("rayleigh-taylor"))
        config = load_config(path)
        self.assertEqual(config.output_dir, (path.parent / "run").resolve())

    def test_unknown_nested_field_is_rejected(self):
        value = template("rayleigh-taylor")
        value["grid"]["nz"] = 1
        with self.assertRaisesRegex(ConfigError, "unknown fields: nz"):
            load_config(self.write(value))

    def test_boolean_is_not_an_integer(self):
        value = template("rayleigh-taylor")
        value["grid"]["nx"] = True
        with self.assertRaisesRegex(ConfigError, "integer greater than or equal to"):
            load_config(self.write(value))

    def test_nonpositive_max_dt_is_rejected(self):
        value = template("rayleigh-taylor")
        value["time"]["max_dt"] = 0
        with self.assertRaisesRegex(ConfigError, "finite and positive"):
            load_config(self.write(value))

    def test_grid_smaller_than_kernel_stencil_is_rejected(self):
        value = template("rayleigh-taylor")
        value["grid"]["nx"] = 3
        with self.assertRaisesRegex(ConfigError, "greater than or equal to 4"):
            load_config(self.write(value))

    def test_cfl_must_be_less_than_one(self):
        value = template("rayleigh-taylor")
        value["time"]["cfl"] = 1.0
        with self.assertRaisesRegex(ConfigError, "less than 1"):
            load_config(self.write(value))

    def test_duplicate_json_key_is_rejected(self):
        path = self.write(template("rayleigh-taylor"))
        path.write_text('{"schema_version":1,"schema_version":1}')
        with self.assertRaisesRegex(ConfigError, "duplicate JSON key"):
            load_config(path)

    def test_nul_path_is_rejected(self):
        value = template("rayleigh-taylor")
        value["paths"]["output_dir"] = "bad\0path"
        with self.assertRaisesRegex(ConfigError, "non-empty path string"):
            load_config(self.write(value))

    def test_checkpoint_must_be_inside_new_output(self):
        value = template("rayleigh-taylor")
        value["paths"]["checkpoint_path"] = "../checkpoint.npz"
        with self.assertRaisesRegex(ConfigError, "inside paths.output_dir"):
            load_config(self.write(value))

    def test_resume_uses_new_output_checkpoint_by_default(self):
        value = template("rayleigh-taylor")
        path = self.write(value)
        resume = path.parent / "resume.npz"
        resume.write_bytes(b"checkpoint")
        value["paths"]["resume_from"] = "resume.npz"
        path.write_text(json.dumps(value))
        config = load_config(path)
        command = config.command(Path("/runtime/run_fixed_time.py"), "python")
        index = command.index("--checkpoint-path")
        self.assertEqual(Path(command[index + 1]), config.output_dir / "latest_checkpoint.npz")
