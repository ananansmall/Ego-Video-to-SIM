"""Verify that the VLM child inherits the selected devices and owns its log."""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline" / "vlm"))
import vlm_lifecycle as lifecycle


def main():
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "server.py"
        script.write_text("import os\nprint(os.environ['CUDA_VISIBLE_DEVICES'], flush=True)\n")
        env = {"CUDA_VISIBLE_DEVICES": "selected-for-this-run", "R1_OUTPUT_DIR": tmp}
        with patch.dict(os.environ, env), patch.object(lifecycle, "VLM_PYTHON", sys.executable), \
                patch.object(lifecycle, "VLM_SERVER_SCRIPT", str(script)), \
                patch.object(lifecycle, "gpu_mem_summary", return_value=None):
            server = lifecycle.VlmServer()
            with patch.object(server, "is_up", return_value=False):
                server.start(wait_s=0)
            assert server.proc.wait(timeout=10) == 0
            assert (Path(tmp) / "vlm_server.log").read_text().strip() == env["CUDA_VISIBLE_DEVICES"]
            assert server.stop()[1]
    print("PASS: the VLM child inherited the device selection and wrote the run log")


if __name__ == "__main__":
    main()
