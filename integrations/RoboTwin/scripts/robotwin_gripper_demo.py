"""RoboTwin 2.0 最小夹爪仿真示例。

复用 RoboTwin 官方组件，不依赖 CuRobo 规划：
  - envs.robot.robot.Robot       官方机器人封装（Aloha-AgileX, 双臂 14-DOF）
  - envs.camera.camera.Camera    官方相机（head_camera / D435）
  - envs.utils.create_actor     官方建桌/建墙 API
场景与渲染参数与 envs/_base_task.py 的 setup_scene 保持一致。

动作：双臂抬起到目标关节角 + 双夹爪 开->合->开，逐帧渲染成 gif/mp4。
"""
import os
import sys
import types
import yaml
from importlib.metadata import version as _pkg_version
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)


def _install_lightweight_envs_package():
    """把 envs 包注册成“命名空间包”，绕过 envs/__init__.py。

    原因：envs/__init__.py 会 import envs.utils，而后者在 import 期就需要
    assets/objects 物体库（list.json），并会拉起整套 actor 依赖；
    envs/robot/planner.py 虽然用 try/except 包了 curobo，但 robot.py 顶层
    仍 `from .planner import CuroboPlanner`，没装 curobo 会 ImportError。
    本示例只驱动关节、不做规划，因此用桩模块跳过这些无关依赖，
    不改动仓库任何源码。
    """
    envs_dir = os.path.join(REPO_ROOT, "envs")
    for name, path in (
        ("envs", envs_dir),
        ("envs.utils", os.path.join(envs_dir, "utils")),
        ("envs.robot", os.path.join(envs_dir, "robot")),
        ("envs.camera", os.path.join(envs_dir, "camera")),
    ):
        pkg = types.ModuleType(name)
        pkg.__path__ = [path]
        pkg.__package__ = name
        sys.modules[name] = pkg

    # planner 桩：本示例不使用任何运动规划
    planner_stub = types.ModuleType("envs.robot.planner")
    planner_stub.MplibPlanner = None
    planner_stub.CuroboPlanner = None
    sys.modules["envs.robot.planner"] = planner_stub


_install_lightweight_envs_package()

import sapien.core as sapien
import imageio

from envs._GLOBAL_CONFIGS import CONFIGS_PATH, ROOT_PATH
from envs.robot.robot import Robot
from envs.camera.camera import Camera
from envs.utils.create_actor import create_table, create_box

OUT_DIR = os.path.join(REPO_ROOT, "demo_output")
os.makedirs(OUT_DIR, exist_ok=True)

EMBODIMENT = "aloha-agilex"


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def setup_scene(engine):
    """与 envs/_base_task.py::setup_scene 对齐的场景/渲染设置。"""
    from sapien.render import set_global_config

    set_global_config(max_num_materials=50000, max_num_textures=50000)
    renderer = sapien.SapienRenderer()
    engine.set_renderer(renderer)

    # RoboTwin 使用 ray tracing 渲染
    sapien.render.set_camera_shader_dir("rt")
    sapien.render.set_ray_tracing_samples_per_pixel(32)
    sapien.render.set_ray_tracing_path_depth(8)
    sapien.render.set_ray_tracing_denoiser("oidn")

    scene = engine.create_scene(sapien.SceneConfig())
    scene.set_timestep(1 / 250)  # RoboTwin 默认仿真步长
    scene.add_ground(0)
    scene.default_physical_material = scene.create_physical_material(0.5, 0.5, 0)
    scene.set_ambient_light([0.5, 0.5, 0.5])
    scene.add_directional_light([0, 0.5, -1], [0.5, 0.5, 0.5], shadow=True)
    scene.add_point_light([1, 0, 1.8], [1, 1, 1], shadow=True)
    scene.add_point_light([-1, 0, 1.8], [1, 1, 1], shadow=True)
    return scene


def main():
    engine = sapien.Engine()
    scene = setup_scene(engine)

    # ---- 桌子/墙：与 _base_task.create_table_and_wall 相同尺寸 ----
    create_table(
        scene, sapien.Pose(p=[0, 0, 0.74]),
        length=1.2, width=0.7, height=0.74, thickness=0.05, is_static=True,
    )
    create_box(
        scene, sapien.Pose(p=[0, 1, 1.5]),
        half_size=[3, 0.6, 1.5], color=(1, 0.9, 0.9), name="wall", is_static=True,
    )
    # 桌上放一个彩色方块作空间参照（便于观察夹爪动作）
    create_box(
        scene, sapien.Pose(p=[0.25, 0.05, 0.78]),
        half_size=[0.035, 0.035, 0.035], color=(0.2, 0.4, 0.9), name="cube", is_static=False,
    )

    # ---- 加载官方 embodiment 配置 ----
    robot_file = os.path.join(ROOT_PATH, "assets/embodiments", EMBODIMENT)
    embodiment_cfg = load_yaml(os.path.join(robot_file, "config.yml"))

    # ---- 官方 Robot 类：加载 URDF + 初始化关节/夹爪 ----
    robot = Robot(
        scene,
        need_topp=False,  # 不需要 toppra/mplib，跳过规划
        left_embodiment_config=embodiment_cfg,
        right_embodiment_config=embodiment_cfg,
        left_robot_file=robot_file,
        right_robot_file=robot_file,
        dual_arm_embodied=True,
    )
    robot.init_joints()          # 解析 active joints / arm joints / gripper joints
    robot.move_to_homestate()    # 双臂回到 homestate

    # ---- 官方 Camera：head_camera (D435) ----
    task_cfg = load_yaml(os.path.join(CONFIGS_PATH, "demo_clean.yml"))
    camera = Camera(
        bias=0,
        camera=task_cfg["camera"],
        left_embodiment_config=embodiment_cfg,
        pcd_crop=False,
        pcd_down_sample_num=0,
    )
    camera.load_camera(scene)

    scene.step()
    scene.update_render()

    # ---- 打印仿真配置 ----
    print("=" * 70)
    print("RoboTwin 2.0 夹爪仿真示例 - 配置")
    print("=" * 70)
    print(f"SAPIEN 版本        : {_pkg_version('sapien')}")
    print(f"仿真步长 (timestep): {1/250:.4f} s  (250 Hz)")
    print(f"渲染方式           : ray tracing, 32 spp, path_depth=8, denoiser=oidn")
    print(f"本体内 embodiment  : {EMBODIMENT}  ({robot_file})")
    print(f"URDF               : {embodiment_cfg['urdf_path']}")
    print(f"双臂               : dual_arm={embodiment_cfg.get('dual_arm')}")
    print(f"左臂关节           : {embodiment_cfg['arm_joints_name'][0]}")
    print(f"右臂关节           : {embodiment_cfg['arm_joints_name'][1]}")
    print(f"左夹爪 joint/mimic : {embodiment_cfg['gripper_name'][0]}")
    print(f"右夹爪 joint/mimic : {embodiment_cfg['gripper_name'][1]}")
    print(f"夹爪 scale         : {embodiment_cfg['gripper_scale']} (归一化[0,1]->实际开合)")
    print(f"机器人 root pose   : {embodiment_cfg['robot_pose']}")
    print(f"相机               : head_camera type={task_cfg['camera']['head_camera_type']}, 320x240, fovy=37")
    print("=" * 70)
    print(f"loaded links       : {len(robot.left_entity.get_links())}")
    print(f"active joints      : {[j.get_name() for j in robot.left_entity.get_active_joints()]}")
    print("=" * 70)

    # ---- 稳定一下 ----
    for _ in range(60):
        scene.step()

    def render_pair():
        """左：官方 head_camera(D435) 数据采集视角；右：官方 observer 相机第三人称视角。"""
        scene.update_render()
        camera.update_picture()
        head = camera.get_rgba()["head_camera"]["rgba"][:, :, :3]
        obs = camera.get_observer_rgb()[:, :, :3]
        return np.concatenate([head, obs], axis=1)

    # ---- 动作：抬臂 + 夹爪开->合->开 ----
    left_target = np.array([0.35, -0.45, 0.30, -1.05, 0.25, 0.45])
    right_target = np.array([0.35, -0.45, 0.30, -1.05, 0.25, 0.45])
    vel = np.zeros(len(left_target))

    frames = []
    steps = 240
    for i in range(steps):
        t = i / (steps - 1)
        # 前半段抬臂到位
        a = min(1.0, t * 2.0)
        robot.set_arm_joints(left_target * a, vel, "left")
        robot.set_arm_joints(right_target * a, vel, "right")
        # 夹爪：1=张开 -> 0=闭合 -> 1=张开
        gv = abs(2.0 * t - 1.0)
        robot.set_gripper(gv, "left")
        robot.set_gripper(gv, "right")

        scene.step()
        if i % 4 == 0:
            frames.append(render_pair())

    gif_path = os.path.join(OUT_DIR, "robotwin_gripper_demo.gif")
    mp4_path = os.path.join(OUT_DIR, "robotwin_gripper_demo.mp4")
    imageio.mimsave(gif_path, frames, fps=30, loop=0)
    try:
        imageio.mimsave(mp4_path, frames, fps=30)
    except Exception as e:
        print(f"mp4 save skipped: {e}")

    print(f"\nframes = {len(frames)}  size = {frames[0].shape}")
    print(f"GIF  -> {gif_path}")
    print(f"MP4  -> {mp4_path}")
    print(f"gripper joints (left ) : {[j[0].get_name() for j in robot.left_gripper]}")
    print(f"gripper joints (right) : {[j[0].get_name() for j in robot.right_gripper]}")


if __name__ == "__main__":
    main()
