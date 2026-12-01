import torch, numpy as np
ef = torch.load('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee4_rotary/inference_output.pt',
                map_location='cpu', weights_only=True, mmap=True)
fs = np.asarray(ef['source_frame_indices'])
print('frames range', int(fs.min()), int(fs.max()), 'n', len(fs))
def arr(k):
    a = ef[k]
    if torch.is_tensor(a) and a.dtype == torch.bfloat16:
        a = a.float()
    elif torch.is_tensor(a):
        a = a.numpy()
    return np.asarray(a)
for k in ['hand_joint_xyz_metric_full', 'hand_metric_valid_full', 'hand_missing_fill_full',
          'hand_projection_K_full', 'hand_projection_K_valid_full', 'joint_contact_logits']:
    a = arr(k)
    print(k, a.shape, a.dtype)
m = (fs >= 531) & (fs <= 840)
print('num frames within 531..840:', int(m.sum()))
i0 = np.flatnonzero(fs == 531)
print('valid at F531 (slots):', arr('hand_metric_valid_full')[i0].tolist() if i0.size else 'F531 absent')
print('fill at F531 (slots):', arr('hand_missing_fill_full')[i0].tolist() if i0.size else 'absent')
mv = arr('hand_metric_valid_full')
mf = arr('hand_missing_fill_full')
print('total frames', len(fs))
for s in range(mv.shape[1]):
    print('slot %d: valid all=%d  valid within531-840=%d  filled_valid all=%d  filled_valid within=%d' % (
        s, int(mv[:, s].sum()), int(mv[m, s].sum()),
        int((mv[:, s] & mf[:, s]).sum()), int((mv[m, s] & mf[m, s]).sum())))
print('hand_projection_K shape', arr('hand_projection_K_full').shape)
# frame indices within 531-840 per slot where valid
for s in range(mv.shape[1]):
    idx = np.flatnonzero(m & mv[:, s])
    print('slot %d valid frames in 531-840: first=%d last=%d n=%d sample=%s' % (
        s, int(fs[idx[0]]) if idx.size else -1, int(fs[idx[-1]]) if idx.size else -1,
        len(idx), fs[idx[:30]].tolist() if idx.size else []))
c = arr('joint_contact_logits')
print('contact_logits shape', c.shape)
for s in range(c.shape[1]):
    idx = np.flatnonzero(m & mv[:, s])
    if idx.size:
        print('slot %d contact_logits max=%.4f mean=%.4f at 531-840' % (
            s, float(c[idx, s].max()), float(c[idx, s].mean())))
# wrist uv continuity: wrists j0 at slot 1 within region
wj = arr('hand_joint_xyz_metric_full')
for s in range(2):
    idx = np.flatnonzero(m & mv[:, s])
    d = wj[idx[1:], s, 0] - wj[idx[:-1], s, 0]
    print('slot %d wrist step within region: p50=%.1f max=%.1f mm' % (
        s, float(np.median(np.linalg.norm(d, axis=1)) * 1000), float(np.max(np.linalg.norm(d, axis=1)) * 1000)))

