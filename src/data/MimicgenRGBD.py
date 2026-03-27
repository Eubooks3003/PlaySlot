"""
Dataset class for loading RGBD data from Mimicgen preprocessed memmap files.
Combines RGB (uint8) and depth (float32) into 4-channel RGBD tensors.
"""

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from lib.logger import print_


class MimicgenRGBD(Dataset):
    """
    Loads all tasks from the Mimicgen preprocessed_rgb directory.
    Each task has an RGB memmap (N, H, W, 3) uint8 and a depth memmap (N, H, W) float32.
    Demos are split into train/val/test (80/10/10) per task.

    Args:
    -----
    split: str
        One of 'train', 'val', 'valid', 'test', 'eval'
    datapath: str
        Path to the preprocessed_rgb directory containing .npy files and metadata.json
    num_frames: int
        Number of frames per sequence
    img_size: list/tuple
        Target (H, W) for resizing. If matching raw data size, no resize is done.
    random_start: bool
        If True, randomly sample the start frame within each demo during training.
    dataset_name: str
        Name identifier (unused, accepted for compatibility)
    """

    def __init__(self, split, datapath, num_frames=8, img_size=(84, 84),
                 random_start=True, dataset_name="MimicgenRGBD", **kwargs):
        if split in ("val", "valid"):
            split = "val"
        elif split in ("test", "eval"):
            split = "test"
        self.split = split
        self.datapath = datapath
        self.num_frames = num_frames
        self.img_size = tuple(img_size)
        self.random_start = random_start and (split == "train")
        self.needs_resize = (self.img_size != (84, 84))

        # load metadata
        meta_path = os.path.join(datapath, "metadata.json")
        with open(meta_path) as f:
            self.metadata = json.load(f)
        self.raw_h, self.raw_w = self.metadata["image_shape"][:2]

        # load all task memmaps and build demo index
        self._load_tasks()

        print_(f"MimicgenRGBD dataset ({split}):")
        print_(f"  --> datapath: {self.datapath}")
        print_(f"  --> tasks: {len(self.metadata['tasks'])}")
        print_(f"  --> total demos: {len(self.demos)}")
        print_(f"  --> num_frames: {self.num_frames}")
        print_(f"  --> img_size: {self.img_size}")
        print_(f"  --> random_start: {self.random_start}")
        print_(f"  --> sequences: {len(self)}")

    def _load_tasks(self):
        """Load memmaps for all tasks and build a flat list of (task_key, demo_boundary) tuples."""
        self.rgb_memmaps = {}
        self.depth_memmaps = {}
        self.demos = []

        for task_name, task_info in self.metadata["tasks"].items():
            total_frames = task_info["total_frames"]

            # load RGB memmap: (total_frames, H, W, 3) uint8
            rgb_path = os.path.join(self.datapath, task_info["memmap_file"])
            self.rgb_memmaps[task_name] = np.memmap(
                rgb_path, dtype=np.uint8, mode="r"
            ).reshape(total_frames, self.raw_h, self.raw_w, 3)

            # load depth memmap: (total_frames, H, W) float32
            depth_path = os.path.join(self.datapath, f"{task_name}_depth.npy")
            self.depth_memmaps[task_name] = np.memmap(
                depth_path, dtype=np.float32, mode="r"
            ).reshape(total_frames, self.raw_h, self.raw_w)

            # split demos 80/10/10
            boundaries = task_info["demo_boundaries"]
            n = len(boundaries)
            n_train = int(0.8 * n)
            n_val = int(0.1 * n)
            if self.split == "train":
                selected = boundaries[:n_train]
            elif self.split == "val":
                selected = boundaries[n_train:n_train + n_val]
            else:  # test
                selected = boundaries[n_train + n_val:]

            for bd in selected:
                start, count = bd["start"], bd["count"]
                if count >= self.num_frames:
                    self.demos.append((task_name, start, count))

    def __len__(self):
        if self.random_start:
            # each demo can produce (count - num_frames + 1) sequences
            return sum(d[2] - self.num_frames + 1 for d in self.demos)
        else:
            return len(self.demos)

    def __getitem__(self, index):
        if self.random_start:
            # map flat index to (demo, offset)
            task_name, frame_start, offset = self._resolve_random_index(index)
        else:
            task_name, demo_start, demo_count = self.demos[index]
            frame_start = demo_start
            offset = 0

        rgb_mm = self.rgb_memmaps[task_name]
        depth_mm = self.depth_memmaps[task_name]

        start = frame_start + offset
        end = start + self.num_frames

        # load RGB: (T, H, W, 3) uint8 -> float [0, 1]
        rgb = torch.from_numpy(rgb_mm[start:end].copy()).float() / 255.0
        # load depth: (T, H, W) float32 -> normalize to [0, 1]
        depth_raw = torch.from_numpy(depth_mm[start:end].copy()).float()
        depth_min = depth_raw.amin(dim=(1, 2), keepdim=True)
        depth_max = depth_raw.amax(dim=(1, 2), keepdim=True)
        depth_range = (depth_max - depth_min).clamp(min=1e-6)
        depth = (depth_raw - depth_min) / depth_range  # (T, H, W) in [0, 1]

        # combine to RGBD: (T, 4, H, W)
        rgb = rgb.permute(0, 3, 1, 2)           # (T, 3, H, W)
        depth = depth.unsqueeze(1)                # (T, 1, H, W)
        rgbd = torch.cat([rgb, depth], dim=1)     # (T, 4, H, W)

        # resize if needed
        if self.needs_resize:
            rgbd = torch.nn.functional.interpolate(
                rgbd, size=self.img_size, mode="bilinear", align_corners=False
            )

        all_reps = {
            "videos": rgbd,
            "actions": torch.tensor([]),
            "masks": torch.tensor([]),
        }
        return rgbd, rgbd, all_reps

    def _resolve_random_index(self, index):
        """Convert a flat index into (task_name, demo_start, offset_within_demo)."""
        for task_name, demo_start, demo_count in self.demos:
            n_seqs = demo_count - self.num_frames + 1
            if index < n_seqs:
                return task_name, demo_start, index
            index -= n_seqs
        raise IndexError(f"Index {index} out of range")
