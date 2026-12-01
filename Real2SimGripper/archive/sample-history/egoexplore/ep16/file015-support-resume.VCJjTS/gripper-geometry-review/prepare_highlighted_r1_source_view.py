"""Use the existing source renderer with separate hues for the two real finger meshes."""
from pathlib import Path
import sys

source, out = map(Path, sys.argv[1:])
program = source.read_text()
hook = "            panel[visible_arm] = .24 * panel[visible_arm] + .76 * render[visible_arm]"
replacement = '''
            for part, tint in (
                ("right_gripper_link", [113, 133, 230]),
                ("right_gripper_finger_link1", [255, 170, 66]),
                ("right_gripper_finger_link2", [75, 225, 210]),
                ("right_arm_link6", [130, 153, 210]),
            ):
                link_id = robot.find_link_by_name(part).entity.per_scene_id
                visible = seg == link_id
                panel[visible] = np.clip(.25*render[visible] + .75*np.asarray(tint), 0, 255).astype(np.uint8)
                contours, _ = cv2.findContours(visible.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(panel, contours, -1, tuple(tint), 1)
'''
if program.count(hook) != 1:
    raise ValueError("Source renderer blending hook differs")
program = program.replace(hook, replacement.rstrip())
compile(program, str(out), "exec")
out.write_text(program)
