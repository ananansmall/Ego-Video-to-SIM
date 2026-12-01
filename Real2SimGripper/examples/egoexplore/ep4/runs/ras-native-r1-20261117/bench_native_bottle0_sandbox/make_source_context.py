from pathlib import Path
import imageio.v2 as imageio

source = Path('/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4')
package = Path(__file__).resolve().parent
output = package / 'source_context_F531-840_2x.mp4'
temporary = package / 'source_context_F531-840_2x.tmp.mp4'
fps = 29.97002997002997 / 2
reader = imageio.get_reader(str(source))
writer = imageio.get_writer(str(temporary), fps=fps, macro_block_size=8, quality=8)
count = 0
try:
    for index, frame in enumerate(reader):
        if 531 <= index <= 840:
            writer.append_data(frame)
            count += 1
        if index > 840:
            break
finally:
    reader.close()
    writer.close()
check = imageio.get_reader(str(temporary))
try:
    meta = check.get_meta_data()
    decoded = check.count_frames()
finally:
    check.close()
if count != 310 or decoded != 310 or abs(float(meta['fps']) - fps) > 0.01:
    raise RuntimeError(f'bad source-context output: wrote={count}, decoded={decoded}, fps={meta["fps"]}')
temporary.replace(output)
print(f'{output} frames={decoded} fps={meta["fps"]:.2f}')
