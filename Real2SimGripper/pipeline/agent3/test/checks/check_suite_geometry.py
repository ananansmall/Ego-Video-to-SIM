"""A frozen-suite input check must notice a swapped collider even if geometry.json is unchanged."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from validate_mobile_suite import digest, verify_geometry


def main():
    with tempfile.TemporaryDirectory() as directory:
        package = Path(directory)
        mesh, collider = package / "object.obj", package / "collision.obj"
        mesh.write_bytes(b"render mesh")
        collider.write_bytes(b"collision mesh")
        spec = {"objects": {"object": {"mesh": mesh.name, "collision_mesh": collider.name}},
                "supports": {"table": {"center": [0, 0, 0], "half_extents": [1, 1]}}}
        (package / "geometry.json").write_text(json.dumps(spec))
        expected = {p.name: digest(p) for p in (mesh, collider)}
        assert verify_geometry(package, expected) == 2
        collider.write_bytes(b"replacement collider")
        try:
            verify_geometry(package, expected)
        except ValueError as error:
            assert collider.name in str(error) and "SHA-256 mismatch" in str(error)
        else:
            raise AssertionError("A swapped collider passed")


if __name__ == "__main__":
    main()
