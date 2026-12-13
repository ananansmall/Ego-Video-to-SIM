import json
import os
import re

from tools.sensenova_client import DEFAULT_MODEL, get_sensenova_client, validate_model

_BOX_PROMPT = """In this image, find the {cls}.

Give its bounding box. Output JSON only, no markdown fence:
{{"boxes": [{{"type": "{cls}", "bbox": [x1, y1, x2, y2]}}]}}

bbox = integers 0-1000 normalized to image width/height (x1,y1 top-left; x2,y2 bottom-right).
If the {cls} is not visible, output {{"boxes": []}}."""


def _extract_json(text):
    """从可能带 markdown fence / 前后废话的输出里抠出 JSON。"""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    i = t.find("{")
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(t)):
        if t[j] == "{":
            depth += 1
        elif t[j] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[i:j + 1])
                except Exception:
                    return None
    return None




class VLMBoxProvider:
    """给 segment_and_track 用的 box_provider。

    Args:
        image_path: 要问的那一帧图片路径
        scene_dir: 缓存落盘位置 (可选)
        model: 固定 SenseNova 模型 ID
        timeout: 单次调用超时秒数
        enabled: 总开关; False 时 __call__ 直接返回 []
    """

    def __init__(self, image_path, scene_dir=None, model=DEFAULT_MODEL,
                 timeout=300, enabled=True, verbose=True, extra_images=None):
        self.image_path = image_path
        # 小物体兜底: 单帧 (常是广角特写) 里 3cm 物体只有 ~20px, VLM 框不出。
        # extra_images = 备用帧路径列表 (如视频中段的帧, 物体更大), 首帧查不到
        # 时逐帧重试 —— 实测 wx-final: earbud case 在帧 0 查到 0 个框 → 整个
        # box 兜底链断掉, 耳机盒实例直接消失。
        self.extra_images = list(extra_images or [])
        self.scene_dir = scene_dir
        self.model = validate_model(model)
        self.timeout = timeout
        self.enabled = enabled
        self.verbose = verbose
        self._cache = {}
        self._tmpdir = None
        self.stats = {"called": 0, "hit": 0, "fail": 0}
        if scene_dir:
            self._cache_path = os.path.join(scene_dir, "vlm_box_cache_sensenova_6_8.json")
            if os.path.isfile(self._cache_path):
                try:
                    self._cache = json.load(open(self._cache_path, encoding="utf-8"))
                except Exception:
                    self._cache = {}
        else:
            self._cache_path = None

    def _prepared_image(self):
        """返回 (cwd, image_path)。

        实测踩过的坑 (2026-10-19): 把图拷到 /tmp 下的临时目录再以该目录为 cwd,
        opencode 会报
            permission requested: external_directory (/tmp/*); auto-rejecting
        并静默返回空 —— 表现为"取到 0 个框", 但 stats 里 fail=0, 极难排查。

        可行做法是 Stage 5.5 在用的那套: cwd = 项目根目录, 图片路径用项目内路径。
        因此这里不再拷贝, 直接用原路径 + 项目根作 cwd。
        """
        if self._tmpdir is None:
            # 项目根目录: 向上找到含 models/ 与 tools/ 的那一层
            cur = os.path.abspath(self.image_path)
            for _ in range(8):
                cur = os.path.dirname(cur)
                if os.path.isdir(os.path.join(cur, "tools")) and \
                        os.path.isdir(os.path.join(cur, "src")):
                    self._tmpdir = cur
                    break
            else:
                self._tmpdir = os.path.dirname(os.path.abspath(self.image_path))
        rel = os.path.relpath(os.path.abspath(self.image_path), self._tmpdir)
        return self._tmpdir, rel

    def __call__(self, category):
        """返回归一化 0~1 的框列表 [(x1,y1,x2,y2), ...]; 任何失败都返回 []。"""
        if not self.enabled:
            return []
        if category in self._cache:
            self.stats["hit"] += 1
            return self._cache[category]
        self.stats["called"] += 1
        try:
            # ── 多帧重试 ──
            # 单帧 (常是广角特写) 里 3cm 物体只有 ~20px, VLM 框不出来 →
            # box 兜底整条链断掉 (实测 wx-final: earbud case 全部播种 0 覆盖)。
            # 逐帧重试: 备用帧里物体更大/更清晰, 任一帧查到即用。
            imgs = [self.image_path] + self.extra_images
            boxes = []
            for k, img_path in enumerate(imgs):
                prompt = _BOX_PROMPT.format(cls=category)
                client = get_sensenova_client(self.model)
                from src.vlm_logger import vlm_inference
                out = vlm_inference(img_path, client, None, prompt,
                                    max_new_tokens=512,
                                    caller="stage2_5_box_provider")
                d = _extract_json(out)
                if not isinstance(d, dict) or not isinstance(d.get("boxes"), list):
                    raise ValueError(f"SenseNova box response did not match existing JSON schema for {category}")
                if isinstance(d.get("boxes"), list):
                    for b in d["boxes"]:
                        bb = b.get("bbox")
                        if isinstance(bb, list) and len(bb) == 4:
                            try:
                                x1, y1, x2, y2 = [float(v) / 1000.0 for v in bb]
                            except Exception:
                                continue
                            if x2 > x1 and y2 > y1:
                                boxes.append((x1, y1, x2, y2))
                if self.verbose:
                    print(f"    [boxProvider] {category}: 帧 {os.path.basename(img_path)} "
                          f"→ {len(boxes)} 个框", flush=True)
                if boxes:
                    break
            self._cache[category] = boxes
            self._save()
            if self.verbose:
                print(f"    [boxProvider] {category}: 取到 {len(boxes)} 个框", flush=True)
            return boxes
        except Exception as e:
            self.stats["fail"] += 1
            if self.verbose:
                print(f"    [boxProvider] {category}: 失败 "
                      f"({type(e).__name__}: {str(e)[:60]})", flush=True)
            raise RuntimeError(f"SenseNova box request failed for {category}: {e}") from e

    def _save(self):
        if not self._cache_path:
            return
        try:
            json.dump(self._cache, open(self._cache_path, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
        except Exception:
            pass
