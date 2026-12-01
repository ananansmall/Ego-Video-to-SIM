# ep5 cached Stage1 resume plan

**Goal:** Continue the in-flight original RAS run from its completed VLM outputs through Stage2, Stage3, and the baseline final-scene export without repeating the six detection prompts.

**Architecture:** Let the current Stage1 subprocess finish and serialize scene_file-004_stage1.json. Stop only the outer orchestrator before it enters Stage2, then invoke the original mainv3.main() with a tiny attempt-local wrapper whose run_stage1 returns that exact JSON. Prepend the private ffmpeg shim and set the known SAM3D CONDA_PREFIX/CUDA_HOME in this invocation.

**Files:** Existing ras_gpu6/scene_file-004_stage1.json and keyframes/vlm_conversation.jsonl are the preserved Stage1 inputs. New resume_from_cached_stage1.py only supplies paths/default args and bypasses re-detection. All subsequent artifacts stay under ras_gpu6/.

**Run:** RAS_FROZEN_MAP=<same-source ep5 ras_raw.npz> PATH=<attempt>/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin CONDA_PREFIX=/tmp/sam3d-local CUDA_HOME=/tmp/sam3d-local /tmp/sam3d-local/bin/python <attempt>/resume_from_cached_stage1.py

**Checks:** Confirm the resumed log says Stage2 reused frozen map and stage1_strict gravity; verify final_scene.glb exists, hash it, inspect its scene up-axis conversion and export metadata, and preserve all failures/logs. Do not call VLM detection again.
