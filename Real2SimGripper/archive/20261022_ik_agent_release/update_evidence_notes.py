"""Append provenance corrections without replacing historical records."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def append_once(path, marker, addition):
    text = path.read_text()
    if marker not in text:
        path.write_text(text.rstrip() + '\n\n' + addition.strip() + '\n')

append_once(ROOT/'docs/05_示范真值与创新点.md', '历史碰撞缓存的混杂（2026-10-22）', '''
## 历史碰撞缓存的混杂（2026-10-22）

只读核对发现同一鸭子输入 MD5 的历史 COACD 缓存 threshold=0.20 有 3 个凸包，
当前默认 threshold=0.05 有 8 个，原样文件及 SHA256 已归档到本轮结果目录。
SAPIEN 会把 threshold 传给 COACD，所以“阈值普遍无效”需要撤回。历史生成时的
软件版本未知，这不是同版本阈值扫描；也没有据此声称碰撞资产单独造成 GT 差异。
历史 0.077 与当前 4 seeds 的 0.149 同时改变了物理输入，不能当成单因素比较。
本轮固定当前 8 凸包资产的 16/8/4 seeds 对照，才是可比的当前结果。

同模型、同起点、每组 5 次物理评测的 prompt 实验已完成：显示/隐藏显式 GT 最终
都选中 base=[0.14,-0.37]、place_t=0.6，GT=0.338387，完整指标相同。显示 GT 组
第 2 次就找到该点，隐藏组第 5 次找到。支持更早选择有效方向，未证明最终保真度
优势。单起点的一次确定性模型运行不能估计稳定胜率；两组 score 都含 GT。
''')

append_once(ROOT/'llm-agent-project-learnings.md', 'Historical collision provenance (2026-10-22)', '''
## Historical collision provenance (2026-10-22)

Do not treat historical GT=0.077 versus current four-seed GT=0.149 as a seed-only
comparison. The archived same-input COACD meshes have 3 versus 8 convex components
and headers threshold=0.20 versus 0.05. SAPIEN forwards threshold to COACD; a past
equal-hull observation does not prove the parameter is universally ignored.
Generation-time dependency versions are unknown, so this is provenance evidence,
not a controlled causal threshold scan. Keep actual collision options, task/GT
context, solver/adapter code and effective IK budget in cache identity.

The explicit-GT trial found the same final candidate in both arms (GT=0.338387),
at evaluation 2 with GT versus 5 without. Preserve this negative final-advantage
result. Saved responses also show stale full parameter dictionaries resetting the
base and a misread place_t direction; these are observed model actions, not an
excuse to retune the experiment after seeing its outcome.
''')
print('Updated historical provenance and project learning notes')
