"""Minimal 3DGS trainer for RAS static background using existing gsplat 1.5.3.

This is a thin training harness on top of the library rasterizer + DefaultStrategy
(+ 0.8 L1 / 0.2 D-SSIM loss, standard Adam lr groups). No custom CUDA code.
Every fourth frame never enter training, initialization, or selection.
"""
import argparse, json, math, os, random, sys, time, hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def prepare(room, out):
    """Use only training frames for initialization and supervision."""
    import cv2
    from tools.agent1_export import save_static_background
    import pickle, shutil
    from tools.stage5_a03 import unpack_support_masks
    raw = room.parent / 'ras_map'
    with (room / 'all_instances.pkl').open('rb') as file:
        saved = pickle.load(file)
    align = json.loads((room / 'coordinate_alignment.json').read_text())
    fingerprint = saved.get('stage2_transform_fingerprint')
    if not fingerprint or align.get('transform_fingerprint') != fingerprint:
        raise ValueError('Stage 2 world frame mismatch')
    actors = unpack_support_masks(saved['support_masks_v1'])
    room_masks = unpack_support_masks(saved['room_masks_v1'])
    source = json.loads((raw / 'source.json').read_text())
    with np.load(raw / 'ras_raw.npz') as data:
        frames = data['source_frames'].tolist()
        if frames != source['source_frames'] or frames != list(saved['support_source_frames']):
            raise ValueError('Frame mapping mismatch')
        xyz = data['points'] @ np.asarray(align['R']).T + np.asarray(align['t']).reshape(3)
        conf, rgb = data['confidence'], data['rgb']
    n,h,w,_ = xyz.shape
    if n < 4 or n != len(frames):
        raise ValueError('Insufficient frames')
    val = list(range(3,n,4))
    train = sorted(set(range(n))-set(val))
    masks = np.zeros((n,h,w),np.uint8)
    fg = np.zeros_like(masks)
    def add(dst, groups):
        for group in groups:
            for x in group:
                i = int(x['frame_id'])
                mask = np.asarray(x['mask']).squeeze()
                if mask.shape != (h,w) or not 0 <= i < n:
                    raise ValueError('Mask grid mismatch')
                dst[i] |= (mask > 0).astype(np.uint8)
    for key in ['wall','floor']:
        add(masks,room_masks.get(key,[]))
    for groups in actors.values():
        add(fg,groups)
    for i in range(n):
        masks[i][cv2.dilate(fg[i],np.ones((13,13),np.uint8)) > 0] = 0
    train = [i for i in train if masks[i].sum() >= 64]
    if len(train) < 2:
        raise ValueError('Not enough masked room observations')
    inp = out/'inputs'
    inp.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(room/'coordinate_alignment.json',inp/'coordinate_alignment.json')
    cloud = save_static_background(inp,dict(world_points=xyz,world_points_conf=conf,colors=rgb),
        [],[dict(frame_id=i,mask=masks[i]) for i in train],{})
    if cloud is None:
        raise ValueError('No stable room voxels')
    np.savez_compressed(inp/'bg_masks.npz',mask=masks)
    meta = dict(train_indices=train,holdout_indices=val,image_size=[w,h],
                K=np.loadtxt(room/'intrinsic.txt').reshape(3,3).tolist(),source_frames=frames,
                source_sha256=source['video_sha256'],alignment_sha256=sha_file(room/'coordinate_alignment.json'))
    (inp/'inputs.json').write_text(json.dumps(meta,indent=2))


@torch.no_grad()
def render_views(params):
    from gsplat import rasterization
    info=json.loads((INP/'inputs.json').read_text())
    w,h=info['image_size']
    K=torch.tensor(info['K'],device='cuda',dtype=torch.float32)[None]
    params={k:t.cuda() for k,t in params.items()}
    colors=torch.cat([params['sh0'],params['shN']],dim=1)
    target=OUT/'views'
    target.mkdir(exist_ok=True)
    cameras={}
    for i in range(len(info['source_frames'])):
        file=ROOM/'extrinsics'/f'{i}.txt'
        E=np.loadtxt(file)
        if E.shape==(3,4):
            E=np.vstack([E,[0,0,0,1]])
        image,alpha,_=rasterization(means=params['means'],quats=params['quats'],
            scales=params['scales'].exp(),opacities=params['opacities'].sigmoid(),colors=colors,
            viewmats=torch.tensor(E,device='cuda',dtype=torch.float32)[None],Ks=K,width=w,height=h,
            sh_degree=3,packed=True,near_plane=.01,far_plane=100.)
        # gsplat RGB already includes opacity. Store premultiplied color.
        rgba=torch.cat([image[0],alpha[0]],dim=-1).clamp(0,1)
        Image.fromarray((rgba*255).round().byte().cpu().numpy()).save(target/f'{i}.png')
        cameras[str(i)]=sha_file(file)
    info.update(camera_sha256=cameras,intrinsic_sha256=sha_file(ROOM/'intrinsic.txt'))
    (target/'manifest.json').write_text(json.dumps(info,indent=2))

def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_inputs(masks_file='bg_masks.npz', cloud_file='view/static_background.npz'):
    info = json.loads((INP / 'inputs.json').read_text())
    T = info['train_indices']
    H, W = info['image_size'][1], info['image_size'][0]
    K = np.array(info['K'], np.float64)
    imgs, masks, viewmats = [], [], []
    for i in T:
        im = np.asarray(Image.open(ROOM / 'color' / f'{i}.jpg').convert('RGB')).astype(np.float32) / 255.0
        assert im.shape == (H, W, 3), im.shape
        imgs.append(im.transpose(2, 0, 1))
        E = np.loadtxt(ROOM / 'extrinsics' / f'{i}.txt').astype(np.float64)
        if E.shape == (3, 4):
            E = np.vstack([E, [0, 0, 0, 1]])
        viewmats.append(E)
    mz = np.load(INP / masks_file)
    masks = mz['mask'][T].astype(np.float32)
    cloud = np.load(INP / cloud_file)
    return dict(info=info, T=T, H=H, W=W, K=K, imgs=np.stack(imgs), masks=masks,
                viewmats=np.stack(viewmats), xyz=cloud['xyz'].astype(np.float64),
                rgb=cloud['rgb'].astype(np.float32) / 255.0, pitch=float(cloud['pitch']))


def ssim_loss(pred, gt):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    win_size, sigma = 11, 1.5
    coords = torch.arange(win_size, device=pred.device, dtype=pred.dtype) - win_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    win = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)  # (3,1,11,11)
    pad = win_size // 2
    mu1 = F.conv2d(pred, win, padding=pad, groups=3)
    mu2 = F.conv2d(gt, win, padding=pad, groups=3)
    s1 = F.conv2d(pred * pred, win, padding=pad, groups=3) - mu1 ** 2
    s2 = F.conv2d(gt * gt, win, padding=pad, groups=3) - mu2 ** 2
    s12 = F.conv2d(pred * gt, win, padding=pad, groups=3) - mu1 * mu2
    ssim = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))
    return 1.0 - ssim.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=6000)
    ap.add_argument('--tag', default='full')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--masks-file', default='bg_masks.npz')
    ap.add_argument('--cloud-file', default='view/static_background.npz')
    global ROOM, OUT, INP
    ap.add_argument('--ras-dir',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    ROOM, OUT = args.ras_dir.resolve(), args.out.resolve()
    INP = OUT / 'inputs'
    if (OUT/'checkpoints'/f'{args.tag}.pt').exists():
        raise FileExistsError('Existing checkpoint: reuse its views or choose a fresh output')
    prepare(ROOM, OUT)

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dev = torch.device('cuda:0')
    from gsplat import rasterization, DefaultStrategy, export_splats
    t0 = time.time()
    script = Path(__file__).resolve()
    ck_dir = OUT / 'checkpoints'; log_dir = OUT / 'logs'
    if args.tag == 'smoke':
        ck_dir = OUT / 'tmp_smoke' / 'checkpoints'; log_dir = OUT / 'tmp_smoke' / 'logs'
    ck_dir.mkdir(parents=True, exist_ok=True); log_dir.mkdir(parents=True, exist_ok=True)

    d = load_inputs(args.masks_file, args.cloud_file)
    H, W = d['H'], d['W']
    xyz = torch.tensor(d['xyz'], dtype=torch.float32, device=dev)
    rgb0 = torch.tensor(d['rgb'], dtype=torch.float32, device=dev)
    N0 = xyz.shape[0]
    pitch = d['pitch']

    # initial scales from nearest neighbours among init points
    from scipy.spatial import cKDTree
    tree = cKDTree(d['xyz'])
    dist, _ = tree.query(d['xyz'], k=2)
    nn_dist = np.maximum(dist[:, 1], pitch * 0.5)
    init_scale = np.clip(nn_dist, pitch * 0.5, pitch * 2.0)
    print(f'init gaussians {N0} pitch {pitch:.6f} nn median {np.median(nn_dist):.6f} scene_extent {np.linalg.norm(np.ptp(d["xyz"], axis=0)):.3f}')

    means = nn.Parameter(xyz.clone())
    scales = nn.Parameter(torch.log(torch.tensor(init_scale, dtype=torch.float32, device=dev)[:, None].repeat(1, 3)))
    quats = nn.Parameter(torch.zeros((N0, 4), dtype=torch.float32, device=dev)); quats.data[:, 0] = 1.0
    opacities = nn.Parameter(torch.logit(torch.full((N0,), 0.1, dtype=torch.float32, device=dev)))
    sh0 = nn.Parameter(((rgb0 - 0.5) / 0.28209479177387814)[:, None, :].contiguous())
    shN = nn.Parameter(torch.zeros((N0, 15, 3), dtype=torch.float32, device=dev))
    params = {'means': means, 'scales': scales, 'quats': quats, 'opacities': opacities, 'sh0': sh0, 'shN': shN}

    scene_scale = float(np.linalg.norm(np.ptp(d['xyz'], axis=0)))
    lrs = {'means': 1.6e-4 * scene_scale, 'scales': 5e-3, 'quats': 1e-3,
           'opacities': 5e-2, 'sh0': 2.5e-3, 'shN': 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15, betas=(0.9, 0.999)) for k, lr in lrs.items()}
    for k in lrs:
        optimizers[k].param_groups[0]['lr_init'] = lrs[k]
    strategy = DefaultStrategy(verbose=False, prune_opa=0.005, grow_grad2d=0.0002,
                               grow_scale3d=0.01, grow_scale2d=0.05, prune_scale3d=0.1,
                               prune_scale2d=0.15, refine_start_iter=min(300, max(1, args.iters // 10)),
                               refine_stop_iter=int(args.iters * 0.9), reset_every=max(300, args.iters // 4),
                               refine_every=100, pause_refine_after_reset=0, absgrad=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    imgs = torch.tensor(d['imgs'], dtype=torch.float32, device=dev)   # (12,3,H,W)
    masks = torch.tensor(d['masks'], dtype=torch.float32, device=dev)  # (12,H,W)
    viewmats = torch.tensor(d['viewmats'], dtype=torch.float32, device=dev)  # (12,4,4)
    Ks = torch.tensor(np.repeat(d['K'][None], len(d['T']), axis=0), dtype=torch.float32, device=dev)
    cfg = dict(iters=args.iters, seed=args.seed, tag=args.tag, train_indices=d['T'], masks_file=args.masks_file, cloud_file=args.cloud_file,
               lrs=lrs, scene_scale=scene_scale, init='VGGT wall/floor, 13x13 foreground exclusion',
               sh_degree=3, rasterize_mode='classic', loss='0.8*L1 + 0.2*(1-SSIM), masked to bg mask',
               strategy=dict(refine_start_iter=strategy.refine_start_iter, refine_stop_iter=strategy.refine_stop_iter,
                             reset_every=strategy.reset_every, refine_every=strategy.refine_every,
                             grow_grad2d=strategy.grow_grad2d, prune_opa=strategy.prune_opa),
               versions=dict(torch=torch.__version__, gsplat=__import__('gsplat').__version__, cuda=torch.version.cuda,
                             numpy=np.__version__),
               gpu=torch.cuda.get_device_name(0),
               script_sha256=sha_file(script),
               inputs_sha256=sha_file(INP / 'inputs.json'),
               train_images_sha256={str(i): sha_file(ROOM / 'color' / f'{i}.jpg') for i in d['T']})
    rng = np.random.default_rng(args.seed)
    logp = log_dir / f'train_{args.tag}.jsonl'
    summary_p = log_dir / f'train_{args.tag}_summary.json'
    logf = open(logp, 'w')
    torch.cuda.reset_peak_memory_stats(dev)
    ttrain = time.time()
    running = None
    last_log = time.time()
    for step in range(args.iters):
        k = int(rng.integers(0, len(d['T'])))
        gt = imgs[k:k + 1]; m = masks[k:k + 1, None]
        colors = torch.cat([params['sh0'], params['shN']], dim=1)
        render, alpha, info = rasterization(
            means=params['means'], quats=params['quats'], scales=torch.exp(params['scales']),
            opacities=torch.sigmoid(params['opacities']), colors=colors,
            viewmats=viewmats[k:k + 1], Ks=Ks[k:k + 1], width=W, height=H,
            sh_degree=3, packed=True, near_plane=0.01, far_plane=100.0,
            rasterize_mode='classic', absgrad=False)
        pred = render[..., :3].permute(0, 3, 1, 2)  # (1,3,H,W)
        l1 = (torch.abs(pred - gt) * m).sum() / (3.0 * m.sum().clamp_min(1.0))
        ssiml = ssim_loss(pred * m, gt * m)
        loss = 0.8 * l1 + 0.2 * ssiml
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        # lr exp decay to 1% at end
        decay = 0.01 ** (step / max(1, args.iters - 1))
        for key, opt in optimizers.items():
            for g in opt.param_groups:
                g['lr'] = lrs[key] * decay
            opt.step(); opt.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, step, info, packed=True)
        val = float(loss.detach())
        running = val if running is None else 0.98 * running + 0.02 * val
        if step % 50 == 0 or step == args.iters - 1:
            row = dict(step=step, loss=round(val, 5), ema=round(running, 5), l1=round(float(l1), 5),
                       ssim_loss=round(float(ssiml), 5), n_gauss=int(params['means'].shape[0]),
                       elapsed=round(time.time() - ttrain, 2))
            logf.write(json.dumps(row) + '\n'); logf.flush()
            if step % 250 == 0 or step == args.iters - 1:
                print(json.dumps(row), flush=True)

    train_secs = time.time() - ttrain
    with torch.no_grad():
        final_params = {k: v.detach().clone() for k, v in params.items()}
    torch.save({'params': {k: v.cpu() for k, v in final_params.items()},
                'cfg': cfg, 'step': args.iters - 1,
                'strategy_state': {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in state.items()}},
               ck_dir / f'{args.tag}.pt')
    ply_path = ck_dir / f'{args.tag}.ply'
    try:
        export_splats(means=final_params['means'], scales=torch.exp(final_params['scales']),
                      quats=final_params['quats'], opacities=torch.sigmoid(final_params['opacities']),
                      sh0=final_params['sh0'], shN=final_params['shN'], format='ply', save_to=str(ply_path))
    except Exception as e:
        print('export_splats err', type(e).__name__, e)
    peak_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024 ** 2)
    summary = dict(cfg=cfg, train_seconds=round(train_secs, 2), total_seconds=round(time.time() - t0, 2),
                   final_step=args.iters - 1, final_gaussians=int(final_params['means'].shape[0]),
                   init_gaussians=int(N0), peak_vram_mb=round(peak_mb, 1),
                   checkpoint=str(ck_dir / f'{args.tag}.pt'), checkpoint_bytes=(ck_dir / f'{args.tag}.pt').stat().st_size,
                   checkpoint_sha256=sha_file(ck_dir / f'{args.tag}.pt'),
                   ply=str(ply_path) if ply_path.exists() else None,
                   ply_sha256=sha_file(ply_path) if ply_path.exists() else None,
                   ply_bytes=ply_path.stat().st_size if ply_path.exists() else None,
                   cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), host=os.uname().nodename)
    summary_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logf.close()
    print(json.dumps(summary, indent=2))
    render_views(final_params)


if __name__ == '__main__':
    main()
