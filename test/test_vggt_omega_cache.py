"""Offline unit tests for the VGGT-Omega prediction cache."""
import multiprocessing as mp
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from src.vggt_omega_cache import VGGTOmegaPredictionCache, build_identity


def _concurrent_worker(cache_dir, identity, counter, barrier, result_queue):
    cache = VGGTOmegaPredictionCache(cache_dir)
    barrier.wait(timeout=10)

    def compute():
        with counter.get_lock():
            counter.value += 1
            value = counter.value
        time.sleep(0.25)
        return {"pcd_vertices": np.full((2, 3), value, dtype=np.float32)}

    predictions, cache_hit = cache.get_or_compute(identity, compute)
    result_queue.put((cache_hit, predictions["pcd_vertices"].tolist()))


class VGGTOmegaPredictionCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = self.root / "clip.mp4"
        self.video.write_bytes(b"video-v1")
        self.weights = self.root / "omega.bin"
        self.weights.write_bytes(b"weights-v1")
        self.cache = VGGTOmegaPredictionCache(self.root / "cache")
        self.identity = build_identity(
            self.video,
            model_version="omega-test-1",
            weights_path=self.weights,
            sampling={"max_frames": 12, "stride": 3},
            resolution={"image_resolution": 512, "width": 512, "height": 288},
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_round_trip_and_miss_hit(self):
        calls = []

        def compute():
            calls.append(True)
            return {
                "pcd_vertices": np.arange(12, dtype=np.float32).reshape(4, 3),
                "pcd_colors": np.full((4, 3), 0.5, dtype=np.float16),
                "metadata": {"frame_ids": [1, 4, 7], "tag": "raw"},
            }

        first, first_hit = self.cache.get_or_compute(self.identity, compute)
        second, second_hit = self.cache.get_or_compute(self.identity, compute)
        self.assertFalse(first_hit)
        self.assertTrue(second_hit)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(first["pcd_vertices"], second["pcd_vertices"])
        np.testing.assert_array_equal(first["pcd_colors"], second["pcd_colors"])
        self.assertEqual(second["metadata"], {"frame_ids": [1, 4, 7], "tag": "raw"})

    def test_weight_memo_invalidates_on_same_size_rewrite(self):
        from src.vggt_omega_cache import weight_identity
        from unittest.mock import patch
        before = weight_identity(self.weights, self.root)
        with patch("src.vggt_omega_cache._hash_file", side_effect=AssertionError):
            self.assertEqual(before, weight_identity(self.weights, self.root))
        self.weights.write_bytes(b"weights-v2")
        self.assertNotEqual(before, weight_identity(self.weights, self.root))

    def test_video_weights_model_sampling_and_resolution_invalidate(self):
        variants = []
        self.video.write_bytes(b"video-v2")
        variants.append(build_identity(
            self.video, model_version="omega-test-1", weights_path=self.weights,
            sampling={"max_frames": 12, "stride": 3},
            resolution={"image_resolution": 512, "width": 512, "height": 288},
        ))
        self.video.write_bytes(b"video-v1")
        self.weights.write_bytes(b"weights-v2")
        variants.append(build_identity(
            self.video, model_version="omega-test-1", weights_path=self.weights,
            sampling={"max_frames": 12, "stride": 3},
            resolution={"image_resolution": 512, "width": 512, "height": 288},
        ))
        self.weights.write_bytes(b"weights-v1")
        variants.append(build_identity(
            self.video, model_version="omega-test-2", weights_path=self.weights,
            sampling={"max_frames": 12, "stride": 3},
            resolution={"image_resolution": 512, "width": 512, "height": 288},
        ))
        variants.append(build_identity(
            self.video, model_version="omega-test-1", weights_path=self.weights,
            sampling={"max_frames": 13, "stride": 3},
            resolution={"image_resolution": 512, "width": 512, "height": 288},
        ))
        variants.append(build_identity(
            self.video, model_version="omega-test-1", weights_path=self.weights,
            sampling={"max_frames": 12, "stride": 3},
            resolution={"image_resolution": 518, "width": 512, "height": 288},
        ))
        self.cache.store(self.identity, {"x": np.array([1], dtype=np.int32)})
        for identity in variants:
            self.assertIsNone(self.cache.load(identity))

    def test_corrupt_entry_is_a_cache_miss(self):
        path = self.cache.store(self.identity, {"x": np.array([1], dtype=np.int32)})
        path.write_bytes(b"not-an-npz")
        self.assertIsNone(self.cache.load(self.identity))

    def test_pickle_objects_are_rejected(self):
        with self.assertRaises(TypeError):
            self.cache.store(self.identity, {"bad": np.array([object()], dtype=object)})

    def test_two_processes_compute_once_and_read_same_result(self):
        try:
            context = mp.get_context("fork")
        except ValueError:
            self.skipTest("fork-based process-shared lock test requires POSIX")
        counter = context.Value("i", 0)
        barrier = context.Barrier(2)
        results = context.Queue()
        processes = [
            context.Process(
                target=_concurrent_worker,
                args=(str(self.cache.cache_dir), self.identity, counter, barrier, results),
            )
            for _ in range(2)
        ]
        for process in processes:
            process.start()
        output = [results.get(timeout=15), results.get(timeout=15)]
        for process in processes:
            process.join(timeout=15)
            self.assertEqual(process.exitcode, 0)
        self.assertEqual(counter.value, 1)
        self.assertEqual(sorted(hit for hit, _ in output), [False, True])
        self.assertEqual(output[0][1], output[1][1])


if __name__ == "__main__":
    unittest.main()
