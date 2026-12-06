"""Sample the mounted camera's object silhouette against right-arm visual meshes."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


class RightArmVisibility:
    def __init__(self, urdf, model, object_mesh, intrinsic, image_size):
        self.object_mesh = object_mesh
        self.intrinsic = intrinsic
        self.inverse_intrinsic = np.linalg.inv(intrinsic)
        self.image_size = image_size
        self.links = []
        for link in ET.parse(urdf).findall("link"):
            name = link.get("name")
            if not name.startswith(("right_arm_", "right_gripper_", "right_realsense")):
                continue
            for visual in link.findall("visual"):
                mesh = visual.find("geometry/mesh")
                if mesh is None:
                    raise ValueError(f"Expected a visual mesh on {name}")
                path = Path(urdf).parent / mesh.attrib["filename"]
                surface = trimesh.load(path, force="mesh", process=False)
                surface.vertices *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
                origin = visual.find("origin")
                local = np.eye(4)
                if origin is not None:
                    local[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                    local[:3, :3] = Rotation.from_euler(
                        "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
                self.links.append((name, model.getFrameId(name), local, surface))
        if not self.links:
            raise ValueError("No right-arm visuals in the selected URDF")

    @staticmethod
    def depths(mesh, transform, camera_center, directions):
        rotation = transform[:3, :3]
        origin = (camera_center - transform[:3, 3]) @ rotation
        hits, ids, _ = mesh.ray.intersects_location(
            np.broadcast_to(origin, directions.shape), directions @ rotation, multiple_hits=False)
        depth = np.full(len(directions), np.inf)
        depth[ids] = np.linalg.norm(hits - origin, axis=1)
        return depth

    def score(self, camera, object_pose, robot_root, robot_fk):
        cam, rot = camera[:3, 3], camera[:3, :3]
        world = self.object_mesh.vertices @ object_pose[:3, :3].T + object_pose[:3, 3]
        xyz = (world - cam) @ rot
        if np.any(xyz[:, 2] <= 0.):
            return {"object_rays": 0, "visible_rays": 0, "occluded_fraction": None, "blocked_by": {}}
        uv = (xyz @ self.intrinsic.T)[:, :2] / xyz[:, 2, None]
        lo, hi = np.maximum(uv.min(0), 0), np.minimum(uv.max(0), self.image_size - 1)
        if np.any(hi <= lo):
            return {"object_rays": 0, "visible_rays": 0, "occluded_fraction": None, "blocked_by": {}}
        # Sample a regular grid within the projected object box. Only rays
        # that hit the object mesh are counted in the visibility denominator.
        x, y = np.meshgrid(*(a + (b - a) * (np.arange(12) + .5) / 12 for a, b in zip(lo, hi)))
        rays = np.c_[x.ravel(), y.ravel(), np.ones(x.size)] @ self.inverse_intrinsic.T @ rot.T
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        obj = self.depths(self.object_mesh, object_pose, cam, rays)
        hits = np.isfinite(obj)
        rays, depth = rays[hits], obj[hits]
        if not len(rays):
            return {"object_rays": 0, "visible_rays": 0, "occluded_fraction": None, "blocked_by": {}}
        nearest, owner = depth.copy(), np.full(len(depth), -1, int)
        for i, (_, link, local, mesh) in enumerate(self.links):
            transform = robot_root @ robot_fk.oMf[link].homogeneous @ local
            d = self.depths(mesh, transform, cam, rays)
            hidden = d < nearest - 1e-5
            nearest[hidden], owner[hidden] = d[hidden], i
        counts = {}
        for i in np.unique(owner[owner >= 0]):
            name = self.links[i][0]
            counts[name] = counts.get(name, 0) + int(np.count_nonzero(owner == i))
        occluded = int(np.count_nonzero(owner >= 0))
        return {"object_rays": len(depth), "visible_rays": len(depth) - occluded,
                "occluded_fraction": occluded / len(depth), "blocked_by": counts}
