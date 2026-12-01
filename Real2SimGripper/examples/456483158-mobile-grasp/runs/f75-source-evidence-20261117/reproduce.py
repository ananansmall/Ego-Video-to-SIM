from pathlib import Path
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / 'examples' / '456483158.mp4'
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(SRC))
fps = cap.get(cv2.CAP_PROP_FPS)
assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 300 and abs(fps - 30) < 1e-6
frames = {}
for index in range(40, 111):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = cap.read()
    assert ok, f'Could not decode source frame F{index:03d}'
    frames[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
cap.release()
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 24)

def labeled_tile(index, width=360):
    image = Image.fromarray(frames[index])
    height = round(image.height * width / image.width)
    image = image.resize((width, height))
    tile = Image.new('RGB', (width, height + 38), 'white')
    tile.paste(image, (0, 38))
    ImageDraw.Draw(tile).text((8, 5), f'Source F{index:03d} (t={index/30:.3f}s)', font=font, fill='black')
    return tile

def crop_tile(index, box, size=None, nearest=False, tile_width=None):
    image = Image.fromarray(frames[index]).crop(box)
    if size:
        resample = Image.NEAREST if nearest else Image.BICUBIC
        image = image.resize(size, resample)
    width = tile_width or image.width
    tile = Image.new('RGB', (width, image.height + 38), 'white')
    tile.paste(image, (0, 38))
    ImageDraw.Draw(tile).text((8, 5), f'Source F{index:03d} (t={index/30:.3f}s)', font=font, fill='black')
    return tile

def save_sheet(indices, columns, filename, make_tile):
    tiles = [make_tile(i) for i in indices]
    tw, th = tiles[0].size
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new('RGB', (columns * tw, rows * th), (205, 205, 205))
    for j, tile in enumerate(tiles):
        sheet.paste(tile, ((j % columns) * tw, (j // columns) * th))
    sheet.save(OUT / filename, quality=92 if filename.endswith('.jpg') else None)

save_sheet(range(40, 111, 5), 3, 'timeline_F040-F110_step5.jpg', lambda i: labeled_tile(i))
save_sheet(range(65, 91), 3, 'frames_F065-F090_all.png', lambda i: labeled_tile(i))
save_sheet(range(40, 68), 4, 'approach_roi_F040-067_all.png', lambda i: crop_tile(i, (50,470,470,940), tile_width=420))
save_sheet(range(58, 67), 3, 'first-contact_micro_F058-066.png', lambda i: crop_tile(i, (120,540,340,760), (660,660), True, 660))
save_sheet(range(64, 79), 3, 'contact_micro_F064-078.png', lambda i: crop_tile(i, (120,540,340,820), (550,700), True, 550))
roi_ids = [65,70,72,74,75,76,77,78,79,80,81,82,83,85,90]
save_sheet(roi_ids, 3, 'grasp_roi_F065-090_selected.png', lambda i: crop_tile(i, (50,470,470,940), (630,705), False, 630))
save_sheet(range(70, 91), 3, 'lift_shadow_roi_F070-090_all.png', lambda i: crop_tile(i, (90,500,470,1060), tile_width=380))
departure_ids = [70,73,74,75,76,77,78,79,80,81,82,84,86,88,90]
save_sheet(departure_ids, 3, 'table_departure_detail_F070-090_selected.png', lambda i: crop_tile(i, (125,560,385,940), (650,950), False, 650))
for i in roi_ids:
    Image.fromarray(frames[i]).save(OUT / f'source_F{i:03d}.png')

writer = cv2.VideoWriter(str(OUT / 'source_clip_F040-F110_labeled.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (720,1280))
assert writer.isOpened()
for i in range(40,111):
    bgr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
    label = f'Source F{i:03d}  t={i/30:.3f}s'
    cv2.putText(bgr, label, (12,34), cv2.FONT_HERSHEY_SIMPLEX, .8, (0,0,0), 4, cv2.LINE_AA)
    cv2.putText(bgr, label, (12,34), cv2.FONT_HERSHEY_SIMPLEX, .8, (255,255,255), 2, cv2.LINE_AA)
    writer.write(bgr)
writer.release()
print(f'Wrote evidence from {SRC}; frames F040–F110 inclusive at {fps:g} fps into {OUT}')
