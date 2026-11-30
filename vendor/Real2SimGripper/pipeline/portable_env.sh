# Source from bash. Python interpreters come from the installed runtimes.
r1_root=$(cd -- "$(dirname -- "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)
export R1_EXTERNAL_DIR=${R1_EXTERNAL_DIR:-"$r1_root/third_party"}
export R1_RUN_ROOT=${R1_RUN_ROOT:-"$r1_root/outputs"}
export R1_ASSET_DIR=${R1_ASSET_DIR:-"$R1_EXTERNAL_DIR/GalaxeaManipSim/galaxea_sim/assets/r1"}
export RAS_ROOT=${RAS_ROOT:-"$R1_EXTERNAL_DIR/ReplicateAnyScene"}
export RAS_MAP_SCRIPT=${RAS_MAP_SCRIPT:-"$r1_root/pipeline/agent1/export_ras_map.py"}
export RAS_CHECKPOINT=${RAS_CHECKPOINT:-"$r1_root/weights/vggt_omega_1b_512.pt"}
export RAS_VLM=${RAS_VLM:-"$r1_root/weights/Qwen3.8-27B"}
export TORCH_HOME=${TORCH_HOME:-"$r1_root/weights/torch-cache"}
export RAS_CLIP_PATH=${RAS_CLIP_PATH:-"$r1_root/weights/clip-vit-base-patch32"}
export RAS_PYTHONPATH=${RAS_PYTHONPATH:-"$R1_EXTERNAL_DIR/ReplicateAnyScene/pyshims:$R1_EXTERNAL_DIR/VGGT-Omega:$R1_EXTERNAL_DIR/SAM3:$R1_EXTERNAL_DIR/SAM3D-Objects"}
export EF3R_ROOT=${EF3R_ROOT:-"$R1_EXTERNAL_DIR/EgoFound3R"}
export VIDIHAND2_ROOT=${VIDIHAND2_ROOT:-"$R1_EXTERNAL_DIR/ViDiHand2"}
export AGILE_ROOT=${AGILE_ROOT:-"$R1_EXTERNAL_DIR/AGILE"}
export HOF_ROOT=${HOF_ROOT:-"$R1_EXTERNAL_DIR/4D-HOF"}
export DINO_MODEL_PATH=${DINO_MODEL_PATH:-"$r1_root/weights/AGILE/dinov3"}
export HO3D_MANO_ROOT=${HO3D_MANO_ROOT:-"$r1_root/weights/AGILE/MANO"}
export VLM_SERVER_SCRIPT=${VLM_SERVER_SCRIPT:-"$R1_EXTERNAL_DIR/LegacyVLM/openai_server.py"}
export PATH="$r1_root/bin:$PATH"
unset r1_root
