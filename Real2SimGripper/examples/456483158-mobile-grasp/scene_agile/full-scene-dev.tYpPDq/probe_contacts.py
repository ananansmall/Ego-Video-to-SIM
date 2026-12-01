from pathlib import Path
import sys

root = Path(sys.argv.pop(1))
src = root/'replay_paired_scene.py'
code = src.read_text().replace('furniture[i] += hit', '''
            furniture[i] += hit
            if hit:
                for contact in scene.get_contacts():
                    a, b = (body.get_entity().get_name() for body in contact.bodies)
                    if (a in supports and b in robot_links) or (b in supports and a in robot_links):
                        for point in contact.points:
                            if np.linalg.norm(point.impulse)>1e-6:
                                print("HIT", i, sub, a, b, np.round(point.position, 5), np.round(point.normal,4), point.separation, flush=True)
''')
exec(compile(code, str(src), 'exec'), {'__file__': str(src), '__name__': '__main__'})
