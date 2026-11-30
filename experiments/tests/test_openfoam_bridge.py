from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import openfoam_bridge as bridge


class OpenFOAMBridgeTests(unittest.TestCase):
    def test_cluster_axis_preserves_running_mean_threshold(self) -> None:
        values = np.asarray([0.0, 0.04, 0.08, 1.0, 1.02, 1.04])
        clustered = bridge._cluster_axis(values[::-1], tolerance=0.1)
        np.testing.assert_allclose(clustered, [0.04, 1.02])

        repeated = bridge._cluster_axis(np.zeros(120_000), tolerance=1.0e-9)
        np.testing.assert_array_equal(repeated, [0.0])

    def test_round_trip_preserves_fields_and_topology(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "kelvin_helmholtz_final.npz"
            x = np.asarray([0.25, 0.75, 1.25, 1.75])
            y = np.asarray([0.125, 0.375, 0.625])
            shape = (x.size, y.size)
            density = 1.0 + np.arange(np.prod(shape)).reshape(shape) / 20.0
            velocity_x = np.linspace(-0.5, 0.5, np.prod(shape)).reshape(shape)
            velocity_y = np.linspace(0.0, 0.1, np.prod(shape)).reshape(shape)
            pressure = np.full(shape, 2.5)
            np.savez_compressed(
                source,
                x=x,
                y=y,
                density=density,
                velocity_x=velocity_x,
                velocity_y=velocity_y,
                pressure=pressure,
            )

            manifest = bridge.export_taichi_npz(source, root / "case")
            loaded = bridge.read_openfoam_case(root / "case")

            np.testing.assert_allclose(loaded.density, density)
            np.testing.assert_allclose(loaded.velocity[..., 0], velocity_x)
            np.testing.assert_allclose(loaded.velocity[..., 1], velocity_y)
            np.testing.assert_allclose(loaded.pressure, pressure)
            self.assertEqual(manifest["mesh_counts"]["cells"], 12)
            self.assertEqual(manifest["mesh_counts"]["internal_faces"], 17)
            self.assertEqual(manifest["mesh_counts"]["faces"], 55)
            self.assertEqual(loaded.mesh.boundary["left"]["type"], "cyclic")
            self.assertEqual(loaded.mesh.boundary["frontAndBack"]["type"], "empty")
            internal_pairs = list(
                zip(
                    loaded.mesh.owner[: loaded.mesh.neighbour.size].tolist(),
                    loaded.mesh.neighbour.tolist(),
                )
            )
            self.assertEqual(internal_pairs, sorted(internal_pairs))
            self.assertTrue(all(owner < neighbour for owner, neighbour in internal_pairs))
            fv_schemes = root / "case" / "system" / "fvSchemes"
            fv_solution = root / "case" / "system" / "fvSolution"
            decompose = root / "case" / "system" / "decomposeParDict"
            self.assertTrue(fv_schemes.is_file())
            self.assertTrue(fv_solution.is_file())
            self.assertTrue(decompose.is_file())
            self.assertIn("divSchemes", fv_schemes.read_text(encoding="utf-8"))
            self.assertIn("solvers", fv_solution.read_text(encoding="utf-8"))
            self.assertIn(
                "numberOfSubdomains 1;", decompose.read_text(encoding="utf-8")
            )

            # A normal OpenFOAM case has no bridge metadata.  Rectilinear
            # detection must still recover Taichi's x-y ordering.
            (root / "case" / "constant" / "taichiBridge.json").unlink()
            detected = bridge.read_openfoam_case(
                root / "case", gamma=5.0 / 3.0
            )
            np.testing.assert_allclose(detected.density, density)
            np.testing.assert_allclose(detected.velocity[..., 0], velocity_x)

            imported_path, metadata_path = bridge.write_imported_npz(
                detected, root / "imported.npz"
            )
            self.assertTrue(imported_path.is_file())
            self.assertTrue(metadata_path.is_file())

            # Metadata describes axes, not a promise that OpenFOAM retained the
            # original cell numbering.  Geometry must still drive the mapping.
            permutation = np.asarray([5, 0, 9, 2, 11, 4, 1, 8, 3, 10, 7, 6])
            permuted_mesh = bridge.MeshData(
                points=loaded.mesh.points,
                faces=loaded.mesh.faces,
                owner=loaded.mesh.owner,
                neighbour=loaded.mesh.neighbour,
                boundary=loaded.mesh.boundary,
                cell_centres=loaded.mesh.cell_centres[permutation],
            )
            mapped_x, mapped_y, mapping = bridge._structured_mapping(
                root / "case", permuted_mesh
            )
            np.testing.assert_allclose(mapped_x, x)
            np.testing.assert_allclose(mapped_y, y)
            np.testing.assert_array_equal(permutation[mapping], np.arange(12).reshape(shape))

            # OpenFOAM uses face orientation to distinguish owner and neighbour.
            for face_index, face in enumerate(loaded.mesh.faces):
                vertices = loaded.mesh.points[face]
                normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
                face_centre = vertices.mean(axis=0)
                owner = int(loaded.mesh.owner[face_index])
                if face_index < loaded.mesh.neighbour.size:
                    neighbour = int(loaded.mesh.neighbour[face_index])
                    direction = (
                        loaded.mesh.cell_centres[neighbour]
                        - loaded.mesh.cell_centres[owner]
                    )
                else:
                    direction = face_centre - loaded.mesh.cell_centres[owner]
                self.assertGreater(float(np.dot(normal, direction)), 0.0)

    def test_import_accepts_uniform_internal_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "rayleigh_taylor_final.npz"
            shape = (2, 2)
            np.savez_compressed(
                source,
                x=np.asarray([0.25, 0.75]),
                y=np.asarray([-0.25, 0.25]),
                density=np.ones(shape),
                velocity_x=np.zeros(shape),
                velocity_y=np.zeros(shape),
                pressure=np.full(shape, 2.5),
            )
            bridge.export_taichi_npz(source, root / "case")
            time_dir = root / "case" / "0"
            for name, value in (("rho", "1.25"), ("p", "3")):
                path = time_dir / name
                text = path.read_text(encoding="utf-8")
                start = text.index("internalField")
                boundary = text.index("boundaryField")
                text = text[:start] + f"internalField   uniform {value};\n\n" + text[boundary:]
                path.write_text(text, encoding="utf-8")
            path = time_dir / "U"
            text = path.read_text(encoding="utf-8")
            start = text.index("internalField")
            boundary = text.index("boundaryField")
            text = text[:start] + "internalField   uniform (0.5 -0.25 0);\n\n" + text[boundary:]
            path.write_text(text, encoding="utf-8")

            loaded = bridge.read_openfoam_case(root / "case", time_name="0")
            np.testing.assert_allclose(loaded.density, 1.25)
            np.testing.assert_allclose(loaded.pressure, 3.0)
            np.testing.assert_allclose(loaded.velocity[..., 0], 0.5)
            np.testing.assert_allclose(loaded.velocity[..., 1], -0.25)

    def test_existing_case_requires_force(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "generic.npz"
            shape = (2, 2)
            np.savez_compressed(
                source,
                x=np.asarray([0.25, 0.75]),
                y=np.asarray([0.25, 0.75]),
                density=np.ones(shape),
                velocity_x=np.zeros(shape),
                velocity_y=np.zeros(shape),
                pressure=np.ones(shape),
            )
            bridge.export_taichi_npz(
                source, root / "case", case_kind="generic", gamma=1.4
            )
            with self.assertRaises(FileExistsError):
                bridge.export_taichi_npz(
                    source, root / "case", case_kind="generic", gamma=1.4
                )
            bridge.export_taichi_npz(
                source,
                root / "case",
                case_kind="generic",
                gamma=1.4,
                subdomains=16,
                force=True,
            )
            decompose = (root / "case" / "system" / "decomposeParDict").read_text(
                encoding="utf-8"
            )
            self.assertIn("numberOfSubdomains 16;", decompose)
            self.assertIn("method          hierarchical;", decompose)
            self.assertIn("n           (16 1 1);", decompose)

    def test_append_time_layer_preserves_static_mesh(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "rayleigh_taylor_initial.npz"
            shape = (2, 3)
            density = np.ones(shape)
            velocity_x = np.zeros(shape)
            velocity_y = np.zeros(shape)
            pressure = np.full(shape, 2.5)
            np.savez_compressed(
                source,
                x=np.asarray([0.125, 0.375]),
                y=np.asarray([-0.5, 0.0, 0.5]),
                density=density,
                velocity_x=velocity_x,
                velocity_y=velocity_y,
                pressure=pressure,
                simulation_time=np.asarray(0.0),
            )
            case_dir = root / "case"
            bridge.export_taichi_npz(
                source,
                case_dir,
                case_kind="rayleigh_taylor",
                gamma=1.4,
                time_value=0.0,
            )
            mesh_dir = case_dir / "constant" / "polyMesh"
            before = {
                name: (mesh_dir / name).read_bytes()
                for name in ("points", "faces", "owner", "neighbour", "boundary")
            }

            result = bridge.append_openfoam_time_layer(
                case_dir,
                density=density * 1.01,
                velocity_x=velocity_x,
                velocity_y=velocity_y,
                pressure=pressure,
                time_value=0.1,
            )

            self.assertEqual(result["time"], "0.10000000000000001")
            self.assertTrue(result["mesh_reused"])
            for name, content in before.items():
                self.assertEqual((mesh_dir / name).read_bytes(), content)
            self.assertTrue((case_dir / "0" / "rho").is_file())
            self.assertTrue((case_dir / result["time"] / "rho").is_file())
            manifest = json.loads(
                (case_dir / "constant" / "taichiBridge.json").read_text()
            )
            self.assertEqual(manifest["time_layers"], ["0", result["time"]])


if __name__ == "__main__":
    unittest.main()
