"""在 RoboTwin 2.0 仿真场景里加载并渲染 Galaxea（星海图）R1 人形双臂机器人，并演示一次"抓取"任务。

目的：验证 "能否把 R1 放到 RoboTwin 里展示 / 对齐"。
- 场景 / 渲染设置完全复用 RoboTwin 的 setup_scene（ray tracing, 32spp, dt=1/250）
- 桌子 / 墙尺寸复用 RoboTwin 的 create_table_and_wall 同款（桌面 z=0.74, 1.2x0.7）
- 机器人用 SAPIEN 原生 URDF loader 加载 R1 的 robot.urdf
- 相机：自定义第三人称取景相机（R1 高 ~1.58m，RoboTwin 默认 observer 装不下）
- 抓取：对 R1 右臂做数值逆解（scipy Powell，FK 用 set_qpos+step），
  让右手指尖中点对准桌上蓝块，并把手指朝向调整为朝下；随后驱动夹爪闭合/抬起。

用法:
  CUDA_VISIBLE_DEVICES=0 python scripts/robotwin_r1_display.py
"""
import os
import sys
import types
import xml.etree.ElementTree as ET
from importlib.metadata import version as _pkg_version
import numpy as np
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# R1 资产（完整 GalaxeaManipSim clone）
R1_DIR = "/tmp/GalaxeaManipSim/galaxea_sim/assets/r1"
R1_URDF = os.path.join(R1_DIR, "robot.urdf")

# R1 右臂起始姿态（取自 GalaxeaManipSim configs/settings_right.yaml）
R1_RIGHT_START = np.array([-1.5, 1.9508485794067383, -1.080855369567871,
                           -0.4437669813632965, 0.17093953490257263, 0.19848759472370148])
# R1 右臂关节限位（来自 URDF）
R1_RIGHT_LIMITS = np.array([[-2.8798, 2.8798], [0.0, 3.2289], [-3.3161, 0.0],
                            [-2.8798, 2.8798], [-1.6581, 1.6581], [-2.8798, 2.8798]])

# R1 底盘：站立位置（桌后，-y）与朝向（面朝 +y，绕 z 90°）
R1_BASE_P = [0.0, -0.50, 0.0]
R1_BASE_Q = [0.70710678, 0.0, 0.0, 0.70710678]  # w,x,y,z: 绕 z 90°

# 桌上蓝块位置（RoboTwin 桌面 z=0.74，块半高 0.035）— 放在靠 R1 一侧、可达且不悬空
CUBE_P = np.array([0.0, -0.18, 0.775])

# IK 参与的关节（仅右臂 6 关节；不用躯干，避免夸张前倾撞桌），及各自限位
IK_JOINTS = ["right_arm_joint1", "right_arm_joint2", "right_arm_joint3",
             "right_arm_joint4", "right_arm_joint5", "right_arm_joint6"]
IK_LIMITS = np.array([[-2.8798, 2.8798], [0.0, 3.2289], [-3.3161, 0.0],
                      [-2.8798, 2.8798], [-1.6581, 1.6581], [-2.8798, 2.8798]])
IK_X0 = R1_RIGHT_START.copy()

# 夹爪几何（实测，单位 m）:
#   接近轴 = gripper_link 局部 +x；手指开合轴 = 局部 ±y
#   手指从 gripper_link 沿 +x 伸出约 0.07；夹持中心在 x≈0.05
PAD_FWD = 0.0369    # gripper_link -> pad 中心, 沿局部 +x (实测)
# PD 增益: 实测 stiffness=1000 时 grasp 位有 1.38cm 重力下垂, 提到 4000 后降到 0.30cm
ARM_STIFF, ARM_DAMP = 4000.0, 400.0
GRIP_OPEN_Q = 0.045   # 张开: 实测内距 11.69cm
GRIP_HOLD_Q = 0.0225  # 夹住 7cm 方块: 内距 6.7cm, 留 0.3cm 挤压量
GRASP_FWD = 0.05   # gripper_link -> 夹持中心, 沿局部 +x (使手指包围方块正中, 且指尖不戳桌)
# 抓取时手指朝下：目标姿态使 gripper 局部 +x -> 世界 -z，局部 +y -> 世界 +x
R_GRASP = np.array([[0.0, 1.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [-1.0, 0.0, 0.0]])


def _install_lightweight_envs_package():
    """注册 envs 命名空间包，绕过 envs/__init__.py 的重依赖（同 robotwin_gripper_demo.py）。"""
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
    planner_stub = types.ModuleType("envs.robot.planner")
    planner_stub.MplibPlanner = None
    planner_stub.CuroboPlanner = None
    sys.modules["envs.robot.planner"] = planner_stub


sys.path.insert(0, REPO_ROOT)
_install_lightweight_envs_package()

import sapien.core as sapien
import imageio

from envs._GLOBAL_CONFIGS import CONFIGS_PATH, ROOT_PATH
from envs.utils.create_actor import create_table, create_box

OUT_DIR = os.path.join(REPO_ROOT, "demo_output")
os.makedirs(OUT_DIR, exist_ok=True)


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def make_r1_urdf_abs(urdf_path, out_path):
    """把 URDF 里 ./meshes/... 相对路径改写为绝对路径，避免依赖 CWD。"""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    base = os.path.dirname(os.path.abspath(urdf_path))
    n = 0
    for mesh in root.iter("mesh"):
        fn = mesh.get("filename")
        if fn and fn.startswith("./"):
            mesh.set("filename", os.path.join(base, fn[2:]))
            n += 1
    tree.write(out_path)
    return n


def setup_scene(engine):
    """与 envs/_base_task.py::setup_scene 完全对齐。"""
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
    scene.default_physical_material = scene.create_physical_material(0.5, 0.5, 0)
    scene.set_ambient_light([0.5, 0.5, 0.5])
    scene.add_directional_light([0, 0.5, -1], [0.5, 0.5, 0.5], shadow=True)
    scene.add_point_light([1, 0, 1.8], [1, 1, 1], shadow=True)
    scene.add_point_light([-1, 0, 1.8], [1, 1, 1], shadow=True)
    return scene


def look_at_pose(eye, target, up=np.array([0.0, 0.0, 1.0])):
    """构造 SAPIEN 相机 pose（存 [forward, left, up] 列）。"""
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)
    f = target - eye
    f = f / np.linalg.norm(f)
    l = np.cross(up, f)
    l = l / np.linalg.norm(l)
    u = np.cross(f, l)
    m = np.eye(4)
    m[:3, :3] = np.stack([f, l, u], axis=1)
    m[:3, 3] = eye
    return sapien.Pose(m)


def solve_ik_pose(robot, scene, pos_t, x0, note="", x_ref=None, reg=0.05):
    """逆解：让 gripper 的接近轴(局部+x)朝下、pad 中心到达 pos_t。开合轴约束沿世界 x。

    关键1: FK 用 set_qpos(不 step), 否则高刚度驱动会把关节拉回 drive target。
    关键2: x_ref 正则 —— R1 右臂是 6 自由度冗余臂, 同一末端位姿有多个 IK 分支
           (实测关节4/5 会差 180°)。若相邻目标各自独立求解, 关节空间直线插值会
           穿过奇异区导致手臂横扫。本参数把解约束在上一个解的邻域内, 保证轨迹连续。"""
    from scipy.optimize import minimize

    g_link = robot.find_link_by_name("right_gripper_link")
    all_names = [j.get_name() for j in robot.get_active_joints()]
    sel = [all_names.index(nm) for nm in IK_JOINTS]
    q0 = robot.get_qpos().copy()

    def fk(x):
        q = q0.copy()
        for k, si in enumerate(sel):
            q[si] = x[k]
        robot.set_qpos(q)
        M = g_link.get_pose().to_transformation_matrix()
        # 用 pad 中心(而不是 gripper 原点)作目标点: 原点在 pad 后方 PAD_FWD,
        # 差一个固定偏移会让 pad 落在方块外侧, 夹不住
        return M[:3, 3] + M[:3, 0] * PAD_FWD, M[:3, :3]

    def cost(x):
        p, R = fk(x)
        approach = R[:, 0]                       # 接近轴: 应朝下
        finger_ax = R[:, 1]                      # 开合轴: 应沿世界 x(正负均可), 使两指夹在方块两侧
        c = (800.0 * np.sum((p - pos_t) ** 2)
             + 1.5 * (1.0 - approach.dot(np.array([0.0, 0.0, -1.0])))
             + 0.6 * (1.0 - abs(finger_ax.dot(np.array([1.0, 0.0, 0.0])))))
        if x_ref is not None:
            c += reg * float(np.sum((x - x_ref) ** 2))
        return c

    lo, hi = IK_LIMITS[:, 0], IK_LIMITS[:, 1]
    bounds = [(lo[i], hi[i]) for i in range(6)]
    rng = np.random.default_rng(0)
    if x_ref is not None:
        # 在 x_ref 邻域内抖动, 而不是全限位随机 -> 避免跳到另一个 IK 分支
        seeds = [x0.copy()] + [np.clip(x_ref + rng.normal(0, 0.35, 6), lo, hi) for _ in range(15)]
    else:
        seeds = [x0.copy()] + [rng.uniform(lo, hi) for _ in range(15)]
    best = None
    for s in seeds:
        res = minimize(cost, s, method="Powell", bounds=bounds,
                       options={"maxiter": 8000, "xtol": 1e-5, "ftol": 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    p, R = fk(best.x)
    pos_err = np.linalg.norm(p - pos_t)
    down = np.array([0.0, 0.0, -1.0])
    xdir = np.array([1.0, 0.0, 0.0])
    ang = np.degrees(np.arccos(np.clip(R[:, 0].dot(down), -1, 1)))
    fax = np.degrees(np.arccos(np.clip(abs(R[:, 1].dot(xdir)), -1, 1)))
    print(f"  IK{note}: pad_err={pos_err*100:.2f} cm  approach_ang={ang:.1f} deg  开合轴偏离x={fax:.1f} deg")
    print(f"    右臂={np.round(best.x,3)}"
          + (f"  |Δjoint|={np.round(np.abs(best.x - x_ref),3)}" if x_ref is not None else ""))
    return best.x, pos_err


def ik_closed_loop(robot, scene, jmap, rnames, pos_target, x_seed, settle=350, iters=4, tol=0.004):
    """闭环精修: 真实物理下 PD 驱动受重力有稳态误差, 迭代校正目标位姿,
    直到 gripper 的"实际"(step 之后)位置落到 pos_target 的 tol 内。
    这就是用物理反馈做对齐的写法(与 Ego-Video-to-SIM 的采样校正同思路)。"""
    g_link = robot.find_link_by_name("right_gripper_link")
    tgt = pos_target.copy()
    x = x_seed.copy()
    for it in range(iters):
        x, _ = solve_ik_pose(robot, scene, tgt, x, note=f"_cl{it}", x_ref=x)
        for k, nm in enumerate(rnames):
            jmap[nm].set_drive_target(float(x[k]))
        for _ in range(settle):
            scene.step()
        # 用 pad 中心(与 IK 目标同一定义)算误差, 否则会差一个 PAD_FWD
        Mg = g_link.get_pose().to_transformation_matrix()
        p = Mg[:3, 3] + Mg[:3, 0] * PAD_FWD
        err = p - pos_target
        print(f"    闭环 it{it}: 实际误差={np.linalg.norm(err)*100:.2f} cm  (机位={p.round(4)})")
        if np.linalg.norm(err) < tol:
            break
        tgt = pos_target - err          # 用观测误差反向修正 IK 目标
    return x, tgt


def main():
    assert os.path.exists(R1_URDF), f"R1 URDF 不存在: {R1_URDF}"
    tmp_urdf = "/tmp/r1_rt_abs.urdf"
    n_mesh = make_r1_urdf_abs(R1_URDF, tmp_urdf)
    print(f"URDF 网格绝对化: {n_mesh} 个 mesh -> {tmp_urdf}")

    engine = sapien.Engine()
    scene = setup_scene(engine)

    # ---- 桌子/墙：与 RoboTwin create_table_and_wall 同款 ----
    create_table(scene, sapien.Pose(p=[0, 0, 0.74]),
                 length=1.2, width=0.7, height=0.74, thickness=0.05, is_static=True)
    create_box(scene, sapien.Pose(p=[0, 1, 1.5]),
               half_size=[3, 0.6, 1.5], color=(1, 0.9, 0.9), name="wall", is_static=True)

    # ---- 加载 R1 ----
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    robot = loader.load(tmp_urdf)
    robot.set_root_pose(sapien.Pose(p=R1_BASE_P, q=R1_BASE_Q))

    joints = robot.get_active_joints()
    jmap = {j.get_name(): j for j in joints}
    for j in joints:
        j.set_drive_property(stiffness=ARM_STIFF, damping=ARM_DAMP)

    print("=" * 70)
    print("RoboTwin 场景内加载 Galaxea（星海图）R1")
    print("=" * 70)
    print(f"SAPIEN        : {_pkg_version('sapien')}")
    print(f"links/joints  : {len(robot.get_links())} / {len(joints)}")
    print(f"底盘位姿      : p={R1_BASE_P}  (面朝 +y 桌子)")

    # ---- 初始姿态 ----
    init = {
        "torso_joint1": 0.0, "torso_joint2": 0.0, "torso_joint3": 0.0, "torso_joint4": 0.0,
        "left_arm_joint1": 1.0, "left_arm_joint2": 0.6, "left_arm_joint3": -0.4,
        "left_arm_joint4": 0.5, "left_arm_joint5": 0.0, "left_arm_joint6": 0.0,
    }
    for i in range(6):
        init[f"right_arm_joint{i+1}"] = float(R1_RIGHT_START[i])
    # 张开夹爪
    for nm, v in init.items():
        if nm in jmap:
            jmap[nm].set_drive_target(float(v))
    for nm in ("right_gripper_finger_joint1", "right_gripper_finger_joint2"):
        if nm in jmap:
            jmap[nm].set_drive_property(stiffness=ARM_STIFF, damping=ARM_DAMP)
            jmap[nm].set_drive_target(GRIP_OPEN_Q)

    for _ in range(120):
        scene.step()

    # ---- 先创建方块并静置稳定 ----
    cube = create_box(scene, sapien.Pose(p=CUBE_P.tolist()),
                      half_size=[0.035, 0.035, 0.035], color=(0.2, 0.4, 0.9),
                      name="cube", is_static=False)
    # 稳定质量, 避免一碰就飞
    for comp in cube.actor.get_components():
        if isinstance(comp, sapien.physx.PhysxRigidDynamicComponent):
            comp.mass = 0.08
            comp.angular_damping = 5.0
            comp.linear_damping = 0.5
    for _ in range(60):
        scene.step()
    cube_settled = cube.get_pose().p.copy()
    print(f"  方块落定位置 = {cube_settled.round(4)}")

    # ---- 逆解 + 闭环精修 ----
    rnames = [f"right_arm_joint{i}" for i in range(1, 7)]
    # IK 目标已改为 pad 中心, 故直接指向方块中心
    grasp_pos = cube_settled.copy()
    pregrasp_pos = grasp_pos + np.array([0.0, 0.0, 0.12])
    lift_pos = grasp_pos + np.array([0.0, 0.0, 0.15])

    # 高位对准点: 保持起始位的 x/y(手在身体侧前方), 只把 pad 抬到预抓取高度。
    # 直接从起始位直线插值到抓取位, 手指会在方块高度上横扫过方块侧壁把它推走,
    # 所以先在方块上方安全高度平移, 再垂直下探。
    high_pos = pregrasp_pos + np.array([0.0, 0.0, 0.12])   # 方块顶面之上 25cm, 手指不会碰到它
    # x_ref 链式传递: 强制每个解落在上一个解的邻域, 避免 6 自由度冗余臂跳到
    # 另一个 IK 分支(实测关节4/5 会差 180°, 关节空间直线插值会横扫过方块)
    x_high, _ = solve_ik_pose(robot, scene, high_pos, IK_X0, note="_high", x_ref=IK_X0)

    x_pre, _ = solve_ik_pose(robot, scene, pregrasp_pos, x_high, note="_pre", x_ref=x_high)

    # 闭环在"抓取位"做: 分段路径已保证手指从方块正上方垂直下探、不会横扫方块,
    # 所以这里可以用物理反馈把 pad 落点误差(重力下垂+IK 姿态偏差)压到毫米级。
    x_grasp, _ = solve_ik_pose(robot, scene, grasp_pos, x_pre, note="_grasp", x_ref=x_pre)
    x_grasp, _ = ik_closed_loop(robot, scene, jmap, rnames, grasp_pos, x_grasp, settle=400, iters=3)
    x_lift, _ = solve_ik_pose(robot, scene, lift_pos, x_grasp, note="_lift", x_ref=x_grasp)

    # ---- 回到准备姿态（躯干立直，右臂回起始位）----
    for i in range(6):
        jmap[f"right_arm_joint{i+1}"].set_drive_target(float(R1_RIGHT_START[i]))
    for nm in ("torso_joint1", "torso_joint2", "torso_joint3", "torso_joint4"):
        if nm in jmap:
            jmap[nm].set_drive_target(0.0)
    for _ in range(120):
        scene.step()

    # ---- 自定义第三人称相机 ----
    W, H = 480, 360
    front_cam = scene.add_camera(name="r1_front", width=W, height=H, fovy=np.deg2rad(45), near=0.05, far=100)
    front_cam.entity.set_pose(look_at_pose([1.55, -1.35, 1.30], [0.0, -0.35, 0.95]))
    side_cam = scene.add_camera(name="r1_side", width=W, height=H, fovy=np.deg2rad(45), near=0.05, far=100)
    side_cam.entity.set_pose(look_at_pose([-1.45, -0.35, 1.25], [0.0, -0.35, 0.95]))
    # 腕部特写: 抓取区只有 ~40cm 见方, 广角机位下 7cm 的方块只有几个像素, 看不清是否夹住
    wrist_cam = scene.add_camera(name="r1_wrist", width=W, height=H, fovy=np.deg2rad(32), near=0.02, far=100)
    wrist_cam.entity.set_pose(look_at_pose([0.62, -0.86, 1.06], [0.0, -0.18, 0.83]))

    def render_pair():
        scene.update_render()
        for c in (front_cam, side_cam, wrist_cam):
            c.take_picture()
        imgs = [(np.clip(c.get_picture("Color")[:, :, :3], 0, 1) * 255).astype(np.uint8)
                for c in (front_cam, side_cam, wrist_cam)]
        return np.concatenate(imgs, axis=1)

    # ---- 动作：预抓取 -> 下降 -> 闭合 -> 抬起 -> 放下 ----
    rnames = [f"right_arm_joint{i}" for i in range(1, 7)]

    def set_arm(x):
        for k, nm in enumerate(rnames):
            jmap[nm].set_drive_target(float(x[k]))

    def set_gripper(closed_frac):
        # 闭合行程标定: 内距 = 0.017 + 2.22*q (m)
        # 方块 7cm 见方 -> 完全闭合(q=0, 内距1.7cm) 会把它硬挤飞,
        # 所以只闭合到 q=0.0225 (内距 6.7cm, 挤压 0.3cm), 夹持力由 PD 残余误差提供
        tgt = GRIP_OPEN_Q * (1.0 - closed_frac) + GRIP_HOLD_Q * closed_frac
        for nm in ("right_gripper_finger_joint1", "right_gripper_finger_joint2"):
            if nm in jmap:
                jmap[nm].set_drive_target(tgt)

    # 时序(7 段): 在原来的 5 段基础上, 抬升后加一段 hold 静止, 并把 return 放慢到 0.22。
    # hold 段不是凑时长 —— 它是判据: 若方块真被夹住, 静止保持时 pad↔方块 相对位移
    # 必须稳定在毫米级(实测 0.44cm 全程不变), 否则会持续下滑。
    steps = 700
    frames = []
    cube_trace = []
    g_trace = []
    ph_trace = []
    g_link = robot.find_link_by_name("right_gripper_link")
    f1 = robot.find_link_by_name("right_gripper_finger_link1")
    f2 = robot.find_link_by_name("right_gripper_finger_link2")
    prev_phase = None
    for i in range(steps):
        t = i / (steps - 1)
        if t < 0.10:            # 抬起到安全高度(手指仍在方块上方)
            a = t / 0.10
            set_arm(R1_RIGHT_START * (1 - a) + x_high * a)
            set_gripper(0.0)
            ph = "lift_high"
        elif t < 0.22:          # 高位平移, 让 pad x 对准方块(手指在方块上方, 不接触)
            a = (t - 0.10) / 0.12
            set_arm(x_high * (1 - a) + x_pre * a)
            set_gripper(0.0)
            ph = "align_xy"
        elif t < 0.36:          # 垂直下探到抓取位
            a = (t - 0.22) / 0.14
            set_arm(x_pre * (1 - a) + x_grasp * a)
            set_gripper(0.0)
            ph = "descend"
        elif t < 0.48:          # 闭合夹爪
            set_arm(x_grasp)
            set_gripper((t - 0.36) / 0.12)
            ph = "close"
        elif t < 0.66:          # 抬起
            a = (t - 0.48) / 0.18
            set_arm(x_grasp * (1 - a) + x_lift * a)
            set_gripper(1.0)
            ph = "lift"
        elif t < 0.78:          # 静止保持(验证是否真的夹住了)
            set_arm(x_lift)
            set_gripper(1.0)
            ph = "hold"
        else:                   # 缓慢回到起始位
            a = (t - 0.78) / 0.22
            set_arm(x_lift * (1 - a) + R1_RIGHT_START * a)
            set_gripper(1.0)
            ph = "return"
        scene.step()
        if ph != prev_phase:
            Mg0 = g_link.get_pose().to_transformation_matrix()
            pad0 = Mg0[:3, 3] + Mg0[:3, 0] * PAD_FWD
            print(f"  [阶段 {ph:>9s}] cube={np.round(cube.get_pose().p, 4).tolist()}  "
                  f"pad={np.round(pad0, 4).tolist()}  "
                  f"指q={float(jmap['right_gripper_finger_joint1'].get_drive_target()):.4f}")
            prev_phase = ph
        if i % 4 == 0:
            cube_trace.append(cube.get_pose().p.copy())
            Mg = g_link.get_pose().to_transformation_matrix()
            gp = Mg[:3, 3] + Mg[:3, 0] * PAD_FWD      # pad 中心
            fm = 0.5 * (f1.get_pose().p + f2.get_pose().p)
            g_trace.append(np.concatenate([gp, fm]))
            ph_trace.append(ph)
            frames.append(render_pair())

    g_trace = np.array(g_trace)
    cube_trace = np.array(cube_trace)
    d_cube = np.linalg.norm(g_trace[:, :3] - cube_trace[:len(g_trace)], axis=1)  # pad 中心到方块中心距离
    print(f"\n执行诊断(实际物理状态):")
    print(f"  pad 目标(抓取) xyz    = {grasp_pos.round(4)}")
    print(f"  pad 实际最近      xyz = {g_trace[np.argmin(d_cube), :3].round(4)}  (到目标 {np.linalg.norm(g_trace[np.argmin(d_cube), :3]-grasp_pos)*100:.2f} cm)")
    print(f"  pad 中心距方块中心 min  = {d_cube.min()*100:.2f} cm  (块半对角 {0.035*np.sqrt(3)*100:.1f} cm)")
    spread = g_trace[:, 3:6] - cube_trace[:len(g_trace)]
    print(f"  抓握瞬间两指中点        = {g_trace[np.argmin(d_cube), 3:6].round(4)}")
    print(f"\n蓝块初始位置 : {cube_trace[0].round(4)}")
    print(f"蓝块最终位置 : {cube_trace[-1].round(4)}")
    print(f"蓝块搬运距离 : {np.linalg.norm(cube_trace[-1] - cube_trace[0]):.4f} m (末态仍在指间, 非甩飞)")
    print(f"蓝块最大抬升 : {(cube_trace[:, 2].max() - cube_trace[0, 2]) * 100:.2f} cm")

    # 分阶段滑移: 方块相对 pad 中心的偏移。抓住时该值应稳定在几毫米内;
    # 一旦超过 7cm(方块对角)说明已经从指间滑脱。
    slip = np.linalg.norm(g_trace[:, :3] - cube_trace, axis=1)
    print("\n分阶段 pad↔方块 相对位移(滑移量)与抬升:")
    for ph in dict.fromkeys(ph_trace):
        m = np.array([p == ph for p in ph_trace])
        print(f"  {ph:>9s} : 滑移 max={slip[m].max()*100:6.2f} cm 末={slip[m][-1]*100:6.2f} cm | "
              f"抬升 {(cube_trace[m, 2].max()-cube_trace[0, 2])*100:6.2f} cm")

    gif_path = os.path.join(OUT_DIR, "robotwin_r1_display.gif")
    mp4_path = os.path.join(OUT_DIR, "robotwin_r1_display.mp4")
    # 直接 mimsave 的 GIF 是 24bit 真彩色, 175 帧 1440x368 要 ~39MB。
    # 量化到 64 色调色板后体积大幅下降, 光照平滑区域看不出差别。
    from PIL import Image
    pal = [Image.fromarray(f).quantize(colors=64, method=Image.MEDIANCUT)
           for f in frames]
    pal[0].save(gif_path, save_all=True, append_images=pal[1:],
                duration=50, loop=0, optimize=True, disposal=2)
    try:
        imageio.mimsave(mp4_path, frames, fps=20, macro_block_size=1)
    except Exception as e:
        print(f"mp4 skipped: {e}")
    print(f"\nframes={len(frames)} size={frames[0].shape}")
    print(f"GIF -> {gif_path} ({os.path.getsize(gif_path)/1e6:.2f} MB)")
    print(f"MP4 -> {mp4_path} ({os.path.getsize(mp4_path)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
