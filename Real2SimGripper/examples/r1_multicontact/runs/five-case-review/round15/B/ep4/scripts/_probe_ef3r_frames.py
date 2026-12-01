import torch, numpy as np
ef = torch.load('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee4_rotary/inference_output.pt',
                map_location='cpu', weights_only=True, mmap=True)
fs = np.asarray(ef['source_frame_indices'])
m = (fs >= 531) & (fs <= 840)
def arr(k):
    a = ef[k]
    if torch.is_tensor(a) and a.dtype == torch.bfloat16:
        a = a.float()
    elif torch.is_tensor(a):
        a = a.numpy()
    return np.asarray(a)
wj = arr('hand_joint_xyz_metric_full')  # (N,2,21,3) camera metric
mv = arr('hand_metric_valid_full')
mf = arr('hand_missing_fill_full')
cc = arr('camera_pose_metric_full')  # (N,4,4) w2c? check
K = arr('hand_projection_K_full')
print('camera_pose_metric_full shape', cc.shape)
# For each slot, compute wrist & fingertips in CAMERA (already) and project to pixels via K to see where in frame
for f in (545, 560, 580, 621, 777, 825, 531):
    i = np.flatnonzero(fs == f)
    if not i.size:
        continue
    i = i[0]
    # world position of wrist j0 per slot (camera metric = EF3R cam frame y-up)
    print('--- F%d ---' % f)
    for s in range(2):
        j = wj[i, s]  # (21,3) camera metric
        # project j0/j4/j8 via K
        pix = j @ K[i].T
        uv = pix[..., :2] / pix[..., 2:] + 0.5
        hw = np.asarray(ef['image_size_hw'])[::-1]
        print('  slot%d v=%s fill=%s wrist_cam=%s wrist_uv=(%.0f,%.0f) idx4_uv=(%.0f,%.0f) idx8_uv=(%.0f,%.0f)' % (
            s, mv[i, s], mf[i, s], np.round(j[0], 3).tolist(),
            uv[0,0], uv[0,1], uv[4,0], uv[4,1], uv[8,0], uv[8,1]))
