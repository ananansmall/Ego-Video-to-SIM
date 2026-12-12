#!/usr/bin/env python3
"""VLM 先行判断"哪个物体被操作" —— 交互检测的语义层。

为什么需要 (与 src/pick_place_detector.py 的几何判据互补):
  几何判据靠点云位移/重叠率, 对两类情况会失效:
    1. 大静态物体被相机移动欺骗 (桌子被判成"在动") —— 已用质心门槛挡住,
       但门槛是魔法数字, 换个相机运动幅度就可能失效
    2. 小物体轨迹太短 (mask 只覆盖抓取后的帧), 位移统计不充分
  VLM 直接看画面回答"手拿起了什么", 是语义判断, 不依赖阈值。
  实测 test_vlm_pick_place.py: VLM 与几何判据在 bottle 上给出一致结论。

分工:
  VLM      → 哪个**类别**被操作, 大致在哪些帧 (语义, 粗)
  几何     → 哪个**实例**, 精确 pick/place 帧 (精确, 细)
  二者一致 → 采用; 只有一方有结论 → 用有结论的那方并记录来源

API 请求或响应解析失败会显式中断 Stage3.7；只有关闭 VLM 时才走纯几何路径。
"""
import json
import os
import re

PROMPT = """You are given {n} frames sampled in temporal order from a first-person video. Each frame has its frame index drawn in the top-left corner (0 to {n}).

Task: For EACH object that is picked up and put down by the hand in the video, report:
1. The object name (short English name)
2. pick_frame: the frame index (in the ORIGINAL video timeline, estimated by interpolating between the sampled frame indices) where the hand starts lifting the object off its resting surface
3. place_frame: the frame index where the object is put down onto a surface and released

Output ONLY a JSON array, no other text:
[
  {{"object": "bottle", "pick_frame": 40, "place_frame": 90}}
]

If no object is manipulated, output []"""

# 与 Stage1 一致: 这些词不是可操作物体, VLM 有时会顺手报出来
_IGNORE = {"hand", "hands", "arm", "arms", "human arm", "finger", "fingers",
           "body", "person", "people", "wall", "floor", "ceiling", "table",
           "desk", "counter", "countertop", "wall outlet", "socket", "door"}


DEFAULT_CKPT = "sensenova-6.8-flash"
# 兼容缓存名保留；实际只复用无权重的 SenseNova API client。
_VLM_CACHE = {}


def get_shared_vlm(checkpoint=None, device="cuda"):
    """Compatibility name returning the fixed SenseNova client and no processor."""
    from tools.sensenova_client import get_sensenova_client, validate_model
    ckpt = validate_model(checkpoint or os.environ.get("VLM_CHECKPOINT") or DEFAULT_CKPT)
    return get_sensenova_client(ckpt), None


def release_shared_vlm():
    """Compatibility no-op; API clients hold no local model weights."""
    return None

def _draw_index(img, idx, ratio_hint):
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 340, 46], fill=(0, 0, 0))
    d.text((10, 8), f"S{idx} orig~{int(idx * ratio_hint)}", fill=(0, 255, 0))
    return img


def _extract_json_array(text):
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    i = t.find("[")
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(t)):
        if t[j] == "[":
            depth += 1
        elif t[j] == "]":
            depth -= 1
            if depth == 0:
                try:
                    v = json.loads(t[i:j + 1])
                    return v if isinstance(v, list) else []
                except Exception:
                    return None
    return None


def vlm_detect_interactions(frame_paths, model_name=None, max_frames=12,
                            frame_ratio=1.0, device="cuda", verbose=True):
    """Use the fixed SenseNova backend for the existing manipulation prompt."""
    if not frame_paths:
        return []
    if len(frame_paths) > max_frames:
        idx = [round(i * (len(frame_paths) - 1) / (max_frames - 1))
               for i in range(max_frames)]
        frame_paths = [frame_paths[i] for i in idx]

    from PIL import Image
    from src.vlm_logger import vlm_inference
    ckpt = model_name or os.environ.get("VLM_CHECKPOINT") or DEFAULT_CKPT
    model, processor = get_shared_vlm(ckpt, device=device)
    images = []
    for i, path in enumerate(frame_paths):
        im = Image.open(path).convert("RGB")
        images.append(_draw_index(im, i, frame_ratio))
    prompt = PROMPT.format(n=len(images))
    text = vlm_inference(images, model, processor, prompt, max_new_tokens=512,
                         caller="stage3_7_interactions")
    raw = _extract_json_array(text)
    if raw is None:
        raise ValueError("Stage3.7 SenseNova response did not match the existing JSON array schema")
    if verbose:
        print(f"   [VLM交互] 原始输出: {text.strip()[:200]}", flush=True)

    out = []
    for it in raw:
        if not isinstance(it, dict):
            raise ValueError("Stage3.7 SenseNova response contains a non-object item")
        name = str(it.get("object", "")).strip().lower()
        if not name or name in _IGNORE:
            continue
        try:
            pf = int(float(it.get("pick_frame", -1)))
            pl = int(float(it.get("place_frame", -1)))
        except Exception as exc:
            raise ValueError("Stage3.7 SenseNova response contains invalid frame indices") from exc
        if pf < 0 or pl < 0 or pl <= pf:
            raise ValueError("Stage3.7 SenseNova response contains an invalid pick/place interval")
        out.append({"object": name, "pick_frame": pf, "place_frame": pl})
    if verbose:
        print(f"   [VLM交互] 判定 {len(out)} 个被操作物体: "
              f"{[o['object'] for o in out]}", flush=True)
    return out

def match_vlm_to_instances(vlm_items, categories, synonym_map=None):
    """把 VLM 报的类别名匹配到 Stage1 检出的类别上。

    VLM 的自由文本名 (如 "earbud case"/"small black box") 和 Stage1 的类别名
    (如 "case"/"button") 往往不一致, 用子串 + 同义词表双向匹配。
    Returns:
        {vlm_object名: Stage1类别名 or None}
    """
    if synonym_map is None:
        try:
            from tools.generate_scene_json_stage1 import SYNONYM_MAP
            synonym_map = SYNONYM_MAP
        except Exception:
            synonym_map = {}

    def norm(s):
        return re.sub(r"[^a-z0-9 ]", "", str(s).lower()).strip()

    cats_norm = {c: norm(c) for c in categories}
    # 同义词展开: 类别 → 一组别名
    alias = {}
    for c in categories:
        al = {norm(c)}
        for k, v in (synonym_map or {}).items():
            if norm(k) == norm(c) or norm(v) == norm(c):
                al.add(norm(k)); al.add(norm(v))
        alias[c] = al

    res = {}
    for it in vlm_items:
        nm = norm(it["object"])
        best, best_score = None, 0
        for c in categories:
            for a in alias[c]:
                if not a:
                    continue
                if a == nm:
                    best, best_score = c, 100
                    break
                # 子串匹配: "earbud case" ⊂ "case" 或反之
                if a in nm or nm in a:
                    sc = min(len(a), len(nm)) / max(len(a), len(nm)) * 50
                    if sc > best_score:
                        best, best_score = c, sc
            if best_score == 100:
                break
        res[it["object"]] = best
    return res
