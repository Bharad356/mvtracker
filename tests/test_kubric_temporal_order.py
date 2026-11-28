import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from mvtracker.datasets.kubric_multiview_dataset import KubricMultiViewDataset
from mvtracker.datasets.utils import collate_fn


class KubricTemporalOrderTest(unittest.TestCase):
    height, width = 4, 6
    scene_length = 7
    crop_frames = [1, 2, 3, 4]  # The original crop for this fixture and seed 77.

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.data_root = self.root / "kubric-multiview" / "train"
        self.scene = self.data_root / "0"

        frames = torch.arange(self.scene_length, dtype=torch.float32)
        world_tracks = torch.zeros((self.scene_length, 4, 3))
        world_tracks[:, :, 0] = frames[:, None] * torch.tensor([0.0, 0.0, 0.2, 0.3])
        world_tracks[:, :, 1] = torch.arange(1, 5)  # Stable IDs across track permutations.
        world_tracks[:, :, 2] = 2.0
        visible = torch.ones((self.scene_length, 4), dtype=torch.bool)
        visible[[1, 6], 1] = False
        visible[4, 2] = False
        visible[0, 3] = False

        self.views = []
        for view in range(3):
            (self.scene / f"view_{view}").mkdir(parents=True)
            rgba = (20 * view + frames)[:, None, None, None].expand(-1, self.height, self.width, 4)
            intrs = torch.diag(torch.tensor([1 + view / 8, 1 + view / 8, 1.0]))
            extrs = torch.eye(4)[:3].repeat(self.scene_length, 1, 1)
            extrs[:, 0, 3] = view / 10
            extrs[:, 2, 3] = view + frames / 10
            camera_tracks = world_tracks + extrs[:, None, :, 3]
            pixel_h = camera_tracks @ intrs.T
            depth = camera_tracks[:, 0, 2, None, None, None].expand(-1, self.height, self.width, 1)
            self.views.append({
                "rgba": rgba,
                "depth": depth,
                "intrinsics": intrs,
                "extrinsics": extrs,
                "tracks_2d": pixel_h[..., :2] / pixel_h[..., 2:],
                "occlusion": ~visible,
            })
        self.world_tracks = world_tracks
        raw = {
            "tracks_3d": world_tracks,
            "tracks_segmentation_ids": torch.arange(4),
            "tracked_objects": {},
            "camera_positions": torch.zeros((3, 3)),
            "lookat_positions": torch.zeros((3, 3)),
            "views": self.views,
        }
        raw_reader = patch.object(KubricMultiViewDataset, "getitem_raw_datapoint", return_value=raw)
        raw_reader.start()
        self.addCleanup(raw_reader.stop)

        duster_root = self.scene / "duster-views-01"
        duster_root.mkdir()
        depth_shape = (2, self.height, self.width)
        for frame in range(self.scene_length):
            feature_values = np.array([100 + frame, 120 + frame], dtype=np.float32)
            np.savez(
                duster_root / f"3d_model__{frame:05d}__scene.npz",
                feats=np.broadcast_to(feature_values[:, None, None], (2, 6, 1)),
                depths=np.ones(depth_shape, dtype=np.float32),
                confs=np.ones(depth_shape),
                cleaned_mask=np.ones(depth_shape, dtype=bool),
            )

    def make_dataset(self, seq_len=4, **kwargs):
        return KubricMultiViewDataset(
            data_root=self.data_root, seq_len=seq_len, views_to_return=[0, 1], novel_views=[2],
            num_views=-1, traj_per_sample=4, ratio_dynamic=0.5, ratio_very_dynamic=0.0, seed=77, **kwargs,
        )

    def assert_sample(self, item, frame_order):
        sample, gotit = item
        self.assertTrue(gotit)
        self.assertEqual(sample.seq_name, "0")
        frames = torch.tensor(frame_order)
        n_frames = len(frames)
        track_ids = sample.trajectory_3d[0, :, 1].long() - 1
        torch.testing.assert_close(track_ids.sort().values, torch.arange(4))
        torch.testing.assert_close(sample.trajectory_3d, self.world_tracks[frames][:, track_ids])
        torch.testing.assert_close(sample.valid, torch.ones((n_frames, 4)))
        torch.testing.assert_close(sample.segmentation, torch.ones_like(sample.videodepth))

        for view, raw in enumerate(self.views[:2]):
            torch.testing.assert_close(sample.video[view], raw["rgba"][frames, ..., :3].permute(0, 3, 1, 2))
            torch.testing.assert_close(sample.videodepth[view], raw["depth"][frames].permute(0, 3, 1, 2))
            torch.testing.assert_close(sample.intrs[view], raw["intrinsics"].expand(n_frames, -1, -1))
            torch.testing.assert_close(sample.extrs[view], raw["extrinsics"][frames])
            torch.testing.assert_close(sample.visibility[view], ~raw["occlusion"][frames][:, track_ids])
            torch.testing.assert_close(sample.trajectory[view, ..., :2], raw["tracks_2d"][frames][:, track_ids])
            expected_z = raw["depth"][frames, 0, 0].expand(-1, 4)
            torch.testing.assert_close(sample.trajectory[view, ..., 2], expected_z)
            feature_values = (100 + 20 * view + frames).float()[:, None, None, None]
            torch.testing.assert_close(sample.feats[view], feature_values.expand(-1, 1, 2, 3))

        novel = self.views[2]
        torch.testing.assert_close(sample.novel_video[0], novel["rgba"][frames, ..., :3].permute(0, 3, 1, 2))
        torch.testing.assert_close(sample.novel_intrs[0], novel["intrinsics"].expand(n_frames, -1, -1))
        torch.testing.assert_close(sample.novel_extrs[0], novel["extrinsics"][frames])

        times = sample.query_points_3d[:, 0].long()
        visible = sample.visibility.any(0)
        points = torch.arange(4)
        torch.testing.assert_close(sample.query_points_3d[:, 0], times.float())
        self.assertTrue(((times >= 0) & (times < n_frames - 1)).all())
        self.assertTrue(visible[times, points].all())
        self.assertTrue((visible & (torch.arange(n_frames)[:, None] > times)).any(0).all())
        torch.testing.assert_close(sample.query_points_3d[:, 1:], sample.trajectory_3d[times, points])
        torch.testing.assert_close(times[1:], visible[:, 1:].int().argmax(0))

    def test_default_and_explicit_forward(self):
        rng_state = torch.random.get_rng_state()
        default = self.make_dataset()[0]
        forward = self.make_dataset(temporal_order="forward")[0]
        torch.testing.assert_close(torch.random.get_rng_state(), rng_state)
        self.assert_sample(default, self.crop_frames)
        self.assert_sample(forward, self.crop_frames)
        torch.testing.assert_close(default[0].query_points_3d, forward[0].query_points_3d)
        torch.testing.assert_close(default[0].trajectory_3d, forward[0].trajectory_3d)

    def test_reverse_full_scene_and_cropped_window(self):
        rng_state = torch.random.get_rng_state()
        full = self.make_dataset(seq_len=self.scene_length, temporal_order="reverse")[0]
        cropped = self.make_dataset(temporal_order="reverse")[0]
        torch.testing.assert_close(torch.random.get_rng_state(), rng_state)
        self.assert_sample(full, list(reversed(range(self.scene_length))))
        self.assert_sample(cropped, self.crop_frames[::-1])

    def test_both_on_repeated_visits_and_collation(self):
        dataset = self.make_dataset(temporal_order="both")
        expected_rng = torch.Generator().manual_seed(0)
        samples_by_direction = {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            for _ in range(8):
                direction = torch.randint(2, (), generator=expected_rng).item()
                item = dataset[0]
                self.assert_sample(item, self.crop_frames[::-1] if direction else self.crop_frames)
                samples_by_direction[direction] = item
        self.assertEqual(set(samples_by_direction), {0, 1})
        batch, gotit = collate_fn([samples_by_direction[0], samples_by_direction[1]])
        self.assertEqual(gotit, [True, True])
        self.assertEqual(batch.video.shape, (2, 2, 4, 3, self.height, self.width))
        self.assertEqual(batch.query_points_3d.shape, (2, 4, 4))

    def test_both_reads_separate_forward_and_reverse_caches(self):
        forward = self.make_dataset(use_cached_tracks=True)[0]
        self.assert_sample(forward, self.crop_frames)
        cache = self.scene / "cache"
        legacy_name = "cachedtracks--seed77-dynamic0.5-verydynamic-0.0-views0_1-n4-numviews-1-t4--v1.npz"
        self.assertEqual({p.name for p in cache.iterdir()}, {legacy_name})
        mixed = self.make_dataset(temporal_order="both", use_cached_tracks=True)
        with patch.object(torch, "randint", return_value=torch.tensor(1)):
            reverse = mixed[0]
        self.assert_sample(reverse, self.crop_frames[::-1])
        self.assertEqual(len(list(cache.iterdir())), 2)

        with patch.object(torch, "randperm", side_effect=AssertionError("Expected a cache hit")):
            for direction, expected in enumerate((forward, reverse)):
                draw = torch.tensor(direction)
                with self.subTest(direction=direction), patch.object(torch, "randint", return_value=draw):
                    cached = mixed[0]
                    self.assert_sample(cached, self.crop_frames[::-1] if direction else self.crop_frames)
                    torch.testing.assert_close(cached[0].query_points_3d, expected[0].query_points_3d)
            fixed_reverse = self.make_dataset(temporal_order="reverse", use_cached_tracks=True)[0]
            self.assert_sample(fixed_reverse, self.crop_frames[::-1])
            torch.testing.assert_close(fixed_reverse[0].query_points_3d, reverse[0].query_points_3d)

    def test_factory_config_override_and_evaluation_defaults(self):
        config_dir = Path(__file__).resolve().parents[1] / "configs"
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            cfg = compose(config_name="train", overrides=[
                "datasets.train.temporal_order=both",
                "datasets.train.name=kubric-multiview-v3-views01-training",
                "augmentations.variable_num_views=false",
            ])
        cfg.datasets.root = str(self.root)
        train_name = cfg.datasets.train.name
        fabric = SimpleNamespace(world_size=1)
        training = KubricMultiViewDataset.from_name(train_name, self.root, cfg, fabric)
        self.assertEqual(training.temporal_order, "both")
        for name in ("kubric-multiview-v3-views01", "kubric-multiview-v3-views01-overfit-on-training"):
            evaluation = KubricMultiViewDataset.from_name(name, self.root, cfg, subset="train")
            self.assertEqual(evaluation.temporal_order, "forward")
        with open_dict(cfg.datasets.train):
            del cfg.datasets.train["temporal_order"]
        legacy = KubricMultiViewDataset.from_name(train_name, self.root, cfg, fabric)
        self.assertEqual(legacy.temporal_order, "forward")
        with self.assertRaisesRegex(ValueError, "Invalid temporal_order"):
            self.make_dataset(temporal_order="invalid")
