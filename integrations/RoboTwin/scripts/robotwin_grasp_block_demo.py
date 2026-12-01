"""RoboTwin 2.0 物理抓取示例（真实接触/摩擦）。

流程：夹爪张开下探到桌面方块 -> 闭合夹住 -> 抬起，方块随夹爪上升。
使用官方 Robot / Camera / create_actor 组件 + SAPIEN 物理。
不依赖 CuRobo：关节轨迹用 FK 选定的构型做插值。
输出 gif/mp4（左：近景相机（抓取点）；右：observer 第三人称视角）。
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
    envs_dir = os.path.join(REPO_ROOT, "envs")
    for name, path in (
        ("envs", envs_dir),
        ("envs.utils", os.path.join(envs_dir, "utils")),
        ("envs.robot", os.path.join(envs_dir, "robot")),
        ("envs.camera", os.path.join(envs_dir, "camera")),
    ):
        pkg = types.ModuleType(name)
        pkg.__path__ = [path]
        sys.modules[name] = pkg
    stub = types.ModuleType("envs.robot.planner")
    stub.MplibPlanner = None
    stub.CuroboPlanner = None
    sys.modules["envs.robot.planner"] = stub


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
TABLE_TOP = 0.74
CUBE_HALF = 0.025  # 5cm 方块（手指开合区间 4.9~5.9cm）


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def setup_scene(engine):
    from sapien.render import set_global_config

    set_global_config(max_num_materials=50000, max_num_textures=50000)
    renderer = sapien.SapienRenderer()
    engine.set_renderer(renderer)

    sapien.render.set_camera_shader_dir("rt")
    sapien.render.set_ray_tracing_samples_per_pixel(32)
    sapien.render.set_ray_tracing_path_depth(8)
    sapien.render.set_ray_tracing_denoiser("oidn")

    scene = engine.create_scene(sapien.SceneConfig())
    scene.set_timestep(1 / 250)
    scene.add_ground(0)
    scene.default_physical_material = scene.create_physical_material(0.8, 0.8, 0)
    scene.set_ambient_light([0.5, 0.5, 0.5])
    scene.add_directional_light([0, 0.5, -1], [0.5, 0.5, 0.5], shadow=True)
    scene.add_point_light([1, 0, 1.8], [1, 1, 1], shadow=True)
    scene.add_point_light([-1, 0, 1.8], [1, 1, 1], shadow=True)
    return scene


def main():
    engine = sapien.Engine()
    scene = setup_scene(engine)

    create_table(scene, sapien.Pose(p=[0, 0, TABLE_TOP]),
                 length=1.2, width=0.7, height=TABLE_TOP, thickness=0.05, is_static=True)
    create_box(scene, sapien.Pose(p=[0, 1, 1.5]),
               half_size=[3, 0.6, 1.5], color=(1, 0.9, 0.9), name="wall", is_static=True)

    robot_file = os.path.join(ROOT_PATH, "assets/embodiments", EMBODIMENT)
    cfg = load_yaml(os.path.join(robot_file, "config.yml"))
    robot = Robot(scene, need_topp=False,
                  left_embodiment_config=cfg, right_embodiment_config=cfg,
                  left_robot_file=robot_file, right_robot_file=robot_file,
                  dual_arm_embodied=True)
    robot.init_joints()
    robot.move_to_homestate()

    task_cfg = load_yaml(os.path.join(CONFIGS_PATH, "demo_clean.yml"))
    camera = Camera(bias=0, camera=task_cfg["camera"], left_embodiment_config=cfg,
                    pcd_crop=False, pcd_down_sample_num=0)
    camera.load_camera(scene)

    for _ in range(150):
        scene.step()

    # 由 FK 搜索选定的两个构型：低位抓取 / 高位抬起（j2 越小越抬）
    q_low = np.array([-0.15, 0.90, 0.20, -0.60, 0.0, 0.0])
    q_high = np.array([-0.15, 0.30, 0.20, -0.60, 0.0, 0.0])

    # 先到低位构型，用 FK 得到抓取中心，把方块放在桌面
    robot.set_gripper(1.0, "left")  # 张开
    robot.set_arm_joints(q_low, np.zeros(6), "left")
    for _ in range(200):
        scene.step()
    tcp = np.array(robot.get_left_tcp_pose()[:3])
    cube_p = [float(tcp[0]), float(tcp[1]), TABLE_TOP + CUBE_HALF]
    cube = create_box(scene, sapien.Pose(p=cube_p, q=[1, 0, 0, 0]),
                      half_size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
                      color=(0.2, 0.45, 0.9), name="cube", is_static=False)
    cube.set_mass(0.05)

    # 近景相机：对准抓取点
    def add_camera(name, pos, target, fovy=50, w=320, h=240):
        cam = scene.add_camera(name=name, width=w, height=h,
                               fovy=np.deg2rad(fovy), near=0.05, far=10)
        pos = np.array(pos, dtype=float)
        fwd = np.array(target, dtype=float) - pos
        fwd /= np.linalg.norm(fwd)
        left = np.cross(np.array([0, 0, 1.0]), fwd)
        left /= np.linalg.norm(left)
        up = np.cross(fwd, left)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = fwd, left, up, pos
        cam.entity.set_pose(sapien.Pose(m))
        return cam

    close_cam = add_camera("close_cam",
                           [cube_p[0] + 0.30, cube_p[1] - 0.34, cube_p[2] + 0.26],
                           [cube_p[0], cube_p[1], cube_p[2] + 0.05], fovy=52)

    # ---- 仿真配置打印 ----
    print("=" * 72)
    print("RoboTwin 2.0 物理抓取示例 - 配置")
    print("=" * 72)
    print(f"SAPIEN 版本        : {_pkg_version('sapien')}")
    print(f"仿真步长           : {1/250:.4f} s (250 Hz)")
    print(f"渲染               : ray tracing 32spp depth8 oidn | head_camera D435 320x240 + observer 320x240")
    print(f"本体               : {EMBODIMENT} (dual_arm)")
    print(f"抓取臂             : left (fl_joint1..6), 夹爪 fl_joint7/fl_joint8")
    print(f"夹爪开合           : 归一化 value 1=张开 0=闭合; scale={cfg['gripper_scale']}")
    print(f"低位构型 q_low     : {q_low.tolist()}")
    print(f"高位构型 q_high    : {q_high.tolist()}")
    print(f"抓取中心 tcp(FK)   : {np.round(tcp, 4).tolist()}")
    print(f"方块               : half={CUBE_HALF} m (5cm), mass=0.05kg, 落点={np.round(cube_p,4).tolist()}")
    print(f"摩擦               : static/dynamic=0.8, restitution=0")
    print("=" * 72)

    # 把手臂先抬到高位（方块留在桌上），便于展示“下探”
    robot.set_arm_joints(q_high, np.zeros(6), "left")
    for _ in range(200):
        scene.step()
    p_high = np.array(robot.get_left_tcp_pose()[:3])

    def render_pair():
        scene.update_render()
        close_cam.take_picture()
        close = (close_cam.get_picture("Color") * 255).clip(0, 255).astype("uint8")[:, :, :3]
        obs = camera.get_observer_rgb()[:, :, :3]
        return np.concatenate([close, obs], axis=1)

    frames = []
    frames.append(render_pair())

    def interp(q_from, q_to, n, g_from=None, g_to=None, capture=True):
        for i in range(n):
            a = (i + 1) / n
            q = (1 - a) * q_from + a * q_to
            robot.set_arm_joints(q, np.zeros(6), "left")
            if g_from is not None:
                robot.set_gripper((1 - a) * g_from + a * g_to, "left")
            scene.step()
            if capture and i % 3 == 0:
                frames.append(render_pair())

    # 1) 下探到方块
    interp(q_high, q_low, 300)
    for _ in range(60):
        scene.step()
    print(f"下探后 tcp: {np.round(robot.get_left_tcp_pose()[:3],4).tolist()}")
    cube_before = np.array(cube.get_pose().p)

    # 2) 闭合夹爪
    interp(q_low, q_low, 250, g_from=1.0, g_to=0.0)
    for _ in range(80):
        scene.step()
    cube_grasped = np.array(cube.get_pose().p)

    # 3) 抬起
    interp(q_low, q_high, 350, g_from=0.0, g_to=0.0)
    for _ in range(120):
        scene.step()
    cube_after = np.array(cube.get_pose().p)

    print(f"方块 z  : 落桌={cube_before[2]:.4f} | 夹住={cube_grasped[2]:.4f} | 抬起后={cube_after[2]:.4f}")
    print(f"抬起位移: {cube_after[2] - cube_grasped[2]:.4f} m  (夹住后随臂上升)")
    print(f"frames  : {len(frames)}  size={frames[0].shape}")

    gif_path = os.path.join(OUT_DIR, "robotwin_grasp_block_demo.gif")
    mp4_path = os.path.join(OUT_DIR, "robotwin_grasp_block_demo.mp4")
    imageio.mimsave(gif_path, frames, fps=25, loop=0)
    try:
        imageio.mimsave(mp4_path, frames, fps=25)
    except Exception as e:
        print("mp4 skipped:", e)
    print("GIF ->", gif_path)
    print("MP4 ->", mp4_path)


if __name__ == "__main__":
    main()
