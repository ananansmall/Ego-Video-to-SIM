"""JPEG and HDF5 serialization used by the R1 episode exporters."""
import os

import cv2
import h5py
import numpy as np


def encode_jpg(rgb):
    """RGB uint8 -> JPEG 编码的 uint8 字节数组 (hdf5 vlen uint8 存储)。"""
    ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Could not encode the camera frame as JPEG")
    return buf.reshape(-1)


def write_hdf5(path, data, vision, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        for key, arr in data.items():
            f.create_dataset(key, data=arr)
        for cam, v in vision.items():
            g = f.create_group(f"vision/{cam}")
            dt = h5py.vlen_dtype(np.dtype("uint8"))
            colors = g.create_dataset("colors", shape=(len(v["colors"]),), dtype=dt)
            for i, frame in enumerate(v["colors"]):
                colors[i] = frame
            g.create_dataset("intrinsic_matrix", data=np.asarray(v["intrinsic"], dtype=np.float32))
            g.create_dataset("extrinsics_matrix", data=np.asarray(v["extrinsic"], dtype=np.float32))
            g.create_dataset("shape", data=np.array(v["shape"], dtype=np.int32))
        ai = f.create_group("additional_info")
        ai.create_dataset("frequency", data=np.int32(meta["frequency"]))
        ai.create_dataset("instructions", data=meta["instruction"])
        f.create_dataset("data_format_version", data="robotwin-r1-v1.0")
        f.attrs["source"] = meta["source"]
        f.attrs["robot"] = "Galaxea_R1"
