"""RoboTwin 2.0 官方任务回放 + GIF 录制（自动换 seed 重试）。

真实加载 envs.<task>（走 CuRobo 规划 + mplib），执行官方 play_once()，
在仿真步进过程中抓取 head_camera + observer 画面，输出 gif/mp4。
仅当 check_success=True 时落盘。

单任务:
  CUDA_VISIBLE_DEVICES=0 python scripts/robotwin_task_gif.py stack_blocks_two demo_clean [seed]
批量:
  CUDA_VISIBLE_DEVICES=0 python scripts/robotwin_task_gif.py --batch lift_pot move_can_pot ...
"""
import os
import sys
import yaml
import importlib
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(REPO_ROOT)
os.chdir(REPO_ROOT)

import imageio

from envs._GLOBAL_CONFIGS import CONFIGS_PATH

OUT_DIR = os.path.join(REPO_ROOT, "demo_output")
os.makedirs(OUT_DIR, exist_ok=True)

CAP_EVERY = 4       # 每 N 个仿真步抓一帧
MAX_SEED_TRIES = 8  # 失败自动换 seed 的最大次数
VIEW_MODE = "default"  # default=head|observer, wrist=head|left|right|observer, depth=head RGB|depth


def _fit_height(img, h):
    """按比例缩放到统一高度，便于横向拼接。"""
    from PIL import Image
    img = np.asarray(img)[:, :, :3]
    if img.shape[0] == h:
        return img
    w = int(img.shape[1] * h / img.shape[0])
    return np.array(Image.fromarray(img).resize((w, h)))


def _depth_to_rgb(depth):
    """深度(mm) -> 伪彩色图，方便目视。"""
    import cv2
    d = np.asarray(depth, dtype=np.float64)
    valid = d > 0
    lo, hi = 200.0, 1500.0
    d = np.clip((d - lo) / (hi - lo), 0, 1)
    d = (d * 255).astype(np.uint8)
    color = cv2.applyColorMap(d, cv2.COLORMAP_TURBO)[:, :, ::-1]  # BGR->RGB
    color[~valid] = 0
    return color


def compose_frame(task):
    """按 VIEW_MODE 组装一帧。"""
    task._update_render()
    task.cameras.update_picture()
    rgba = task.cameras.get_rgba()
    obs = task.cameras.get_observer_rgb()
    head = rgba.get("head_camera", {}).get("rgba")

    if VIEW_MODE == "wrist":
        parts = [head, rgba.get("left_camera", {}).get("rgba"),
                 rgba.get("right_camera", {}).get("rgba"), obs]
        parts = [p for p in parts if p is not None]
        h = min(p.shape[0] for p in parts)
        return np.concatenate([_fit_height(p, h) for p in parts], axis=1)

    if VIEW_MODE == "depth":
        depth = task.cameras.get_depth()
        d_rgb = _depth_to_rgb(depth["head_camera"]["depth"])
        parts = [head, d_rgb]
        parts = [p for p in parts if p is not None]
        h = min(p.shape[0] for p in parts)
        return np.concatenate([_fit_height(p, h) for p in parts], axis=1)

    parts = [head, obs]
    parts = [p for p in parts if p is not None]
    h = min(p.shape[0] for p in parts)
    return np.concatenate([_fit_height(p, h) for p in parts], axis=1)


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def build_args(task_name, task_config):
    """复用 collect_data.py 的配置装配逻辑。"""
    args = load_yaml(os.path.join(CONFIGS_PATH, f"{task_config}.yml"))
    args["task_name"] = task_name
    args["task_config"] = task_config

    embodiment_type = args["embodiment"]
    _embodiment_types = load_yaml(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"))

    def get_embodiment_file(t):
        return _embodiment_types[t]["file_path"]

    if len(embodiment_type) != 1:
        raise SystemExit("本示例仅支持单 embodiment 双臂配置")

    args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
    args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
    args["dual_arm_embodied"] = True
    args["left_embodiment_config"] = load_yaml(os.path.join(args["left_robot_file"], "config.yml"))
    args["right_embodiment_config"] = load_yaml(os.path.join(args["right_robot_file"], "config.yml"))
    args["embodiment_name"] = str(embodiment_type[0])

    args["save_data"] = False
    args["collect_data"] = False
    args["save_freq"] = None
    args["render_freq"] = 0
    args["need_plan"] = True
    return args


def run_once(task_name, task_config, seed):
    """跑一个 (task, seed)，返回 (success, frames)。"""
    envs_module = importlib.import_module(f"envs.{task_name}")
    env_class = getattr(envs_module, task_name)
    task = env_class()

    args = build_args(task_name, task_config)
    task.setup_demo(now_ep_num=0, seed=seed, **args)

    frames = {"n": 0, "list": []}
    orig_step = task.scene.step

    def cap_step(*a, **k):
        r = orig_step(*a, **k)
        frames["n"] += 1
        if frames["n"] % CAP_EVERY == 0:
            try:
                frames["list"].append(compose_frame(task))
            except Exception:
                pass
        return r

    task.scene.step = cap_step
    try:
        task.play_once()
        plan_ok = bool(task.plan_success)
        success = bool(task.check_success())
    finally:
        task.scene.step = orig_step

    return plan_ok, success, frames["list"], frames["n"]


def save(task_name, task_config, frames, tag=""):
    gif_path = os.path.join(OUT_DIR, f"robotwin_{task_name}{tag}.gif")
    mp4_path = os.path.join(OUT_DIR, f"robotwin_{task_name}{tag}.mp4")
    imageio.mimsave(gif_path, frames, fps=20, loop=0)
    try:
        imageio.mimsave(mp4_path, frames, fps=20)
    except Exception as e:
        print("   mp4 skipped:", repr(e)[:100])
    return gif_path, mp4_path


def run_task(task_name, task_config="demo_clean", seed=0, tag=""):
    print(f"\n{'='*72}\n### 任务: {task_name}  (config={task_config})\n{'='*72}")
    importlib.import_module(f"envs.{task_name}")

    for attempt in range(MAX_SEED_TRIES):
        s = seed + attempt
        try:
            plan_ok, success, frames, n = run_once(task_name, task_config, s)
        except Exception as e:
            print(f"  seed={s} 异常: {repr(e)[:120]}")
            continue
        print(f"  seed={s}: plan={plan_ok} success={success} frames={len(frames)} steps={n}")
        if success and frames:
            gp, mp = save(task_name, task_config, frames, tag)
            print(f"  ✅ GIF -> {gp}")
            return True
    print(f"  ❌ {task_name}: {MAX_SEED_TRIES} 个 seed 均未成功")
    return False


def main():
    from scripts.test_render import Sapien_TEST
    Sapien_TEST()

    global VIEW_MODE
    if "--view" in sys.argv:
        i = sys.argv.index("--view")
        VIEW_MODE = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    view_tag = "" if VIEW_MODE == "default" else f"_{VIEW_MODE}"
    print(f"VIEW_MODE = {VIEW_MODE}")

    if len(sys.argv) > 1 and sys.argv[1] == "--batch":
        # 用法: --batch <config> task1 task2 ...
        args = sys.argv[2:]
        if args and args[0] in ("demo_clean", "demo_randomized"):
            task_config, tasks = args[0], args[1:]
        else:
            task_config, tasks = "demo_clean", args
        tag = f"_{task_config}{view_tag}"
        ok = 0
        for t in tasks:
            if run_task(t, task_config, seed=0, tag=tag):
                ok += 1
        print(f"\n批量结果: {ok}/{len(tasks)} 成功 (config={task_config})")
    else:
        task_name = sys.argv[1] if len(sys.argv) > 1 else "stack_blocks_two"
        task_config = sys.argv[2] if len(sys.argv) > 2 else "demo_clean"
        seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        run_task(task_name, task_config, seed, tag=f"_{task_config}{view_tag}")


if __name__ == "__main__":
    main()
