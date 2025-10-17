# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""
In this file, we define 3 types of datasets:
1. LeRobotSingleDataset: a single dataset for a given embodiment tag
2. LeRobotMixtureDataset: a mixture of datasets for a given list of embodiment tags
3. CachedLeRobotSingleDataset: a single dataset for a given embodiment tag,
                                with caching for the video frames

See `scripts/load_dataset.py` for examples on how to use these datasets.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from torch.utils.data import Dataset
from tqdm import tqdm

from gr00t.utils.video import get_all_frames, get_frames_by_timestamps

from .embodiment_tags import EmbodimentTag
from .schema import (
    DatasetMetadata,
    DatasetStatisticalValues,
    LeRobotModalityMetadata,
    LeRobotStateActionMetadata,
    StateActionMetadata,
)
from .transform import ComposedModalityTransform

LE_ROBOT_MODALITY_FILENAME = "meta/modality.json"
LE_ROBOT_EPISODE_FILENAME = "meta/episodes.jsonl"
LE_ROBOT_TASKS_FILENAME = "meta/tasks.jsonl"
LE_ROBOT_INFO_FILENAME = "meta/info.json"
LE_ROBOT_STATS_FILENAME = "meta/stats.json"
LE_ROBOT_DATA_FILENAME = "data/*/*.parquet"


def calculate_dataset_statistics(parquet_paths: list[Path]) -> dict:
    """Calculate the dataset statistics of all columns for a list of parquet files."""
    all_low_dim_data_list = []
    for parquet_path in tqdm(
        sorted(list(parquet_paths)),
        desc="Collecting all parquet files...",
    ):
        parquet_data = pd.read_parquet(parquet_path)
        all_low_dim_data_list.append(parquet_data)
    all_low_dim_data = pd.concat(all_low_dim_data_list, axis=0)
    
    dataset_statistics = {}
    for le_modality in all_low_dim_data.columns:
        print(f"Computing statistics for {le_modality}...")
        if isinstance(all_low_dim_data[le_modality].iloc[0], str):
            print(f"Skipping {le_modality} because it is a string")
            continue

        np_data = np.vstack(
            [np.asarray(x, dtype=np.float32) for x in all_low_dim_data[le_modality]]
        )
        dataset_statistics[le_modality] = {
            "mean": np.mean(np_data, axis=0).tolist(),
            "std": np.std(np_data, axis=0).tolist(),
            "min": np.min(np_data, axis=0).tolist(),
            "max": np.max(np_data, axis=0).tolist(),
            "q01": np.quantile(np_data, 0.01, axis=0).tolist(),
            "q99": np.quantile(np_data, 0.99, axis=0).tolist(),
        }
    return dataset_statistics


class ModalityConfig(BaseModel):
    """Configuration for a modality."""
    delta_indices: list[int]
    """Delta indices to sample relative to the current index."""
    modality_keys: list[str]
    """The keys to load for the modality in the dataset."""


class LeRobotSingleDataset(Dataset):
    """Base dataset class for LeRobot that supports sharding."""

    def __init__(
        self,
        dataset_path: Path | str,
        modality_configs: dict[str, ModalityConfig],
        embodiment_tag: str | EmbodimentTag,
        video_backend: str = "torchcodec",
        video_backend_kwargs: dict | None = None,
        transforms: ComposedModalityTransform | None = None,
    ):
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Dataset path {dataset_path} does not exist")

        self.modality_configs = modality_configs
        self.video_backend = video_backend
        self.video_backend_kwargs = video_backend_kwargs if video_backend_kwargs is not None else {}
        self.transforms = transforms if transforms is not None else ComposedModalityTransform(transforms=[])

        self._dataset_path = Path(dataset_path)
        self._dataset_name = self._dataset_path.name
        self.tag = embodiment_tag.value if isinstance(embodiment_tag, EmbodimentTag) else embodiment_tag

        self._metadata = self._get_metadata(EmbodimentTag(self.tag))
        self._trajectory_ids, self._trajectory_lengths = self._get_trajectories()
        self._all_steps = self._get_all_steps()
        self._modality_keys = self._get_modality_keys()
        self._delta_indices = self._get_delta_indices()
        self._max_delta_index = self._get_max_delta_index()

        # Handle task progress if present
        if "action.task_progress" in self._modality_keys["action"]:
            print("action.task_progress is in the action modality, task progress will be label")
            self._modality_keys["action"].append("action.task_progress")
            self._metadata.modalities.action["task_progress"] = StateActionMetadata(
                absolute=True, rotation_type=None, shape=(1,), continuous=True
            )
            self._metadata.statistics.action["task_progress"] = DatasetStatisticalValues(
                max=[1.0], min=[0.0], mean=[0.5], std=[0.2887], q01=[0.01], q99=[0.99]
            )

        self.set_transforms_metadata(self.metadata)
        self.set_epoch(0)

        print(f"Initialized dataset {self.dataset_name} with {embodiment_tag}")

        # LeRobot-specific config
        self._lerobot_modality_meta = self._get_lerobot_modality_meta()
        self._lerobot_info_meta = self._get_lerobot_info_meta()
        self._data_path_pattern = self._get_data_path_pattern()
        self._video_path_pattern = self._get_video_path_pattern()
        self._chunk_size = self._get_chunk_size()
        self._tasks = self._get_tasks()
        self.curr_traj_data = None
        self.curr_traj_id = None

        self._check_integrity()

    @property
    def dataset_path(self) -> Path:
        return self._dataset_path

    @property
    def metadata(self) -> DatasetMetadata:
        return self._metadata

    @property
    def trajectory_ids(self) -> np.ndarray:
        return self._trajectory_ids

    @property
    def trajectory_lengths(self) -> np.ndarray:
        return self._trajectory_lengths

    @property
    def all_steps(self) -> list[tuple[int, int]]:
        return self._all_steps

    @property
    def modality_keys(self) -> dict:
        return self._modality_keys

    @property
    def delta_indices(self) -> dict[str, np.ndarray]:
        return self._delta_indices

    def _get_max_delta_index(self) -> int:
        max_delta_index = 0
        for delta_index in self.delta_indices.values():
            max_delta_index = max(max_delta_index, delta_index.max())
        return max_delta_index

    @property
    def max_delta_index(self) -> int:
        return self._max_delta_index

    @property
    def dataset_name(self) -> str:
        return self._dataset_name

    @property
    def lerobot_modality_meta(self) -> LeRobotModalityMetadata:
        return self._lerobot_modality_meta

    @property
    def lerobot_info_meta(self) -> dict:
        return self._lerobot_info_meta

    @property
    def data_path_pattern(self) -> str:
        return self._data_path_pattern

    @property
    def video_path_pattern(self) -> str:
        return self._video_path_pattern

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def tasks(self) -> pd.DataFrame:
        return self._tasks

    def _get_metadata(self, embodiment_tag: EmbodimentTag) -> DatasetMetadata:
        # Load modality metadata
        modality_meta_path = self.dataset_path / LE_ROBOT_MODALITY_FILENAME
        assert (
            modality_meta_path.exists()
        ), f"Please provide {LE_ROBOT_MODALITY_FILENAME} in {self.dataset_path}"

        simplified_modality_meta: dict[str, dict] = {}
        with open(modality_meta_path, "r") as f:
            le_modality_meta = LeRobotModalityMetadata.model_validate(json.load(f))
        
        # Process state/action modalities
        for modality in ["state", "action"]:
            simplified_modality_meta[modality] = {}
            le_state_action_meta: dict[str, LeRobotStateActionMetadata] = getattr(le_modality_meta, modality)
            for subkey in le_state_action_meta:
                state_action_dtype = np.dtype(le_state_action_meta[subkey].dtype)
                continuous = np.issubdtype(state_action_dtype, np.floating)
                simplified_modality_meta[modality][subkey] = {
                    "absolute": le_state_action_meta[subkey].absolute,
                    "rotation_type": le_state_action_meta[subkey].rotation_type,
                    "shape": [le_state_action_meta[subkey].end - le_state_action_meta[subkey].start],
                    "continuous": continuous,
                }

        # Process video modalities
        le_info_path = self.dataset_path / LE_ROBOT_INFO_FILENAME
        assert le_info_path.exists(), f"Please provide {LE_ROBOT_INFO_FILENAME} in {self.dataset_path}"
        with open(le_info_path, "r") as f:
            le_info = json.load(f)
        simplified_modality_meta["video"] = {}
        for new_key in le_modality_meta.video:
            original_key = le_modality_meta.video[new_key].original_key or new_key
            le_video_meta = le_info["features"][original_key]
            height = le_video_meta["shape"][le_video_meta["names"].index("height")]
            width = le_video_meta["shape"][le_video_meta["names"].index("width")]
            try:
                channels = le_video_meta["shape"][le_video_meta["names"].index("channel")]
                fps = le_video_meta["video_info"]["video.fps"]
            except (ValueError, KeyError):
                channels = le_video_meta["info"]["video.channels"]
                fps = le_video_meta["info"]["video.fps"]
            simplified_modality_meta["video"][new_key] = {
                "resolution": [width, height],
                "channels": channels,
                "fps": fps,
            }

        # Load or compute statistics
        stats_path = self.dataset_path / LE_ROBOT_STATS_FILENAME
        try:
            with open(stats_path, "r") as f:
                le_statistics = json.load(f)
            for stat in le_statistics.values():
                DatasetStatisticalValues.model_validate(stat)
        except (FileNotFoundError, ValidationError) as e:
            print(f"Failed to load statistics: {e}")
            print(f"Calculating statistics for {self.dataset_name}")
            parquet_files = list(self.dataset_path.glob(LE_ROBOT_DATA_FILENAME))
            le_statistics = calculate_dataset_statistics(parquet_files)
            with open(stats_path, "w") as f:
                json.dump(le_statistics, f, indent=4)
        
        # Organize statistics
        dataset_statistics = {}
        for our_modality in ["state", "action"]:
            dataset_statistics[our_modality] = {}
            for subkey in simplified_modality_meta[our_modality]:
                dataset_statistics[our_modality][subkey] = {}
                state_action_meta = le_modality_meta.get_key_meta(f"{our_modality}.{subkey}")
                assert isinstance(state_action_meta, LeRobotStateActionMetadata)
                le_modality = state_action_meta.original_key
                for stat_name in le_statistics[le_modality]:
                    indices = np.arange(state_action_meta.start, state_action_meta.end)
                    stat = np.array(le_statistics[le_modality][stat_name])
                    dataset_statistics[our_modality][subkey][stat_name] = stat[indices].tolist()

        return DatasetMetadata(
            statistics=dataset_statistics,
            modalities=simplified_modality_meta,
            embodiment_tag=embodiment_tag,
        )

    def _get_trajectories(self) -> tuple[np.ndarray, np.ndarray]:
        episode_path = self.dataset_path / LE_ROBOT_EPISODE_FILENAME
        with open(episode_path, "r") as f:
            episode_metadata = [json.loads(line) for line in f]
        trajectory_ids = []
        trajectory_lengths = []
        for episode in episode_metadata:
            trajectory_ids.append(episode["episode_index"])
            trajectory_lengths.append(episode["length"])
        return np.array(trajectory_ids), np.array(trajectory_lengths)

    def _get_all_steps(self) -> list[tuple[int, int]]:
        all_steps: list[tuple[int, int]] = []
        for trajectory_id, trajectory_length in zip(self.trajectory_ids, self.trajectory_lengths):
            for base_index in range(trajectory_length):
                all_steps.append((trajectory_id, base_index))
        return all_steps

    def _get_modality_keys(self) -> dict:
        modality_keys = defaultdict(list)
        for modality, config in self.modality_configs.items():
            modality_keys[modality] = config.modality_keys
        return modality_keys

    def _get_delta_indices(self) -> dict[str, np.ndarray]:
        delta_indices: dict[str, np.ndarray] = {}
        for config in self.modality_configs.values():
            for key in config.modality_keys:
                delta_indices[key] = np.array(config.delta_indices)
        return delta_indices

    def _get_lerobot_modality_meta(self) -> LeRobotModalityMetadata:
        modality_meta_path = self.dataset_path / LE_ROBOT_MODALITY_FILENAME
        assert modality_meta_path.exists(), f"Missing {LE_ROBOT_MODALITY_FILENAME}"
        with open(modality_meta_path, "r") as f:
            return LeRobotModalityMetadata.model_validate(json.load(f))

    def _get_lerobot_info_meta(self) -> dict:
        info_meta_path = self.dataset_path / LE_ROBOT_INFO_FILENAME
        with open(info_meta_path, "r") as f:
            return json.load(f)

    def _get_data_path_pattern(self) -> str:
        return self.lerobot_info_meta["data_path"]

    def _get_video_path_pattern(self) -> str:
        return self.lerobot_info_meta["video_path"]

    def _get_chunk_size(self) -> int:
        return self.lerobot_info_meta["chunks_size"]

    def _get_tasks(self) -> pd.DataFrame:
        tasks_path = self.dataset_path / LE_ROBOT_TASKS_FILENAME
        with open(tasks_path, "r") as f:
            tasks = [json.loads(line) for line in f]
        return pd.DataFrame(tasks).set_index("task_index")

    def _check_integrity(self):
        ERROR_MSG_HEADER = f"Error in dataset {self.dataset_name}:\n"
        for modality_config in self.modality_configs.values():
            for key in modality_config.modality_keys:
                if key in ["lapa_action", "dream_actions", "action.task_progress"]:
                    continue
                try:
                    self.lerobot_modality_meta.get_key_meta(key)
                except Exception as e:
                    raise ValueError(f"{ERROR_MSG_HEADER}Key {key} not found in modality metadata:\n{e}")

    def set_transforms_metadata(self, metadata: DatasetMetadata):
        self.transforms.set_metadata(metadata)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.all_steps)

    def __str__(self) -> str:
        return f"{self.dataset_name} ({len(self)} steps)"

    def __getitem__(self, index: int) -> dict:
        trajectory_id, base_index = self.all_steps[index]
        return self.transforms(self.get_step_data(trajectory_id, base_index))

    def get_step_data(self, trajectory_id: int, base_index: int) -> dict:
        data = {}
        self.curr_traj_data = self.get_trajectory_data(trajectory_id)
        for modality in self.modality_keys:
            for key in self.modality_keys[modality]:
                data[key] = self.get_data_by_modality(trajectory_id, modality, key, base_index)
        return data

    def get_trajectory_data(self, trajectory_id: int) -> pd.DataFrame:
        # Use cached data if available
        if self.curr_traj_id == trajectory_id and self.curr_traj_data is not None:
            return self.curr_traj_data

        # Load episode metadata to get chunk/file index
        episode_path = self.dataset_path / LE_ROBOT_EPISODE_FILENAME
        with open(episode_path, "r") as f:
            episode_metadata = [json.loads(line) for line in f]
        
        # Find target episode
        target_episode = None
        for episode in episode_metadata:
            if episode["episode_index"] == trajectory_id:
                target_episode = episode
                break
        if target_episode is None:
            raise ValueError(f"Episode {trajectory_id} not found")

        # Extract indices
        try:
            chunk_index = target_episode["chunk_index"]
            file_index = target_episode["file_index"]
        except KeyError as e:
            raise KeyError(f"Episode missing field {e} (check episodes.jsonl)")

        # Format data path
        parquet_path = self.dataset_path / self.data_path_pattern.format(
            chunk_index=chunk_index,
            file_index=file_index
        )
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

        # Cache and return
        self.curr_traj_id = trajectory_id
        self.curr_traj_data = pd.read_parquet(parquet_path)
        return self.curr_traj_data

    def get_trajectory_index(self, trajectory_id: int) -> int:
        trajectory_indices = np.where(self.trajectory_ids == trajectory_id)[0]
        if len(trajectory_indices) != 1:
            raise ValueError(f"Trajectory {trajectory_id} not found (found {trajectory_indices})")
        return trajectory_indices[0]

    def get_episode_chunk(self, ep_index: int) -> int:
        return ep_index // self.chunk_size

    def retrieve_data_and_pad(
        self,
        array: np.ndarray,
        step_indices: np.ndarray,
        max_length: int,
        padding_strategy: str = "first_last",
    ) -> np.ndarray:
        # Calculate padding positions
        front_pad = step_indices < 0
        end_pad = step_indices >= max_length
        pad_pos = np.logical_or(front_pad, end_pad)
        
        # Get valid data
        raw_data = array[step_indices[~pad_pos]]
        assert isinstance(raw_data, np.ndarray), f"Expected np.ndarray, got {type(raw_data)}"
        
        # Define output shape
        if raw_data.ndim == 1:
            out_shape = (len(step_indices),)
        else:
            out_shape = (len(step_indices), *array.shape[1:])
        
        # Pad data
        output = np.zeros(out_shape)
        output[~pad_pos] = raw_data
        if pad_pos.any():
            if padding_strategy == "first_last":
                output[front_pad] = array[0]
                output[end_pad] = array[-1]
            elif padding_strategy == "zero":
                output[pad_pos] = 0
            else:
                raise ValueError(f"Invalid padding: {padding_strategy}")
        return output

    def get_video_path(self, trajectory_id: int, key: str) -> Path:
        # Load episode metadata to get chunk/file index
        episode_path = self.dataset_path / LE_ROBOT_EPISODE_FILENAME
        with open(episode_path, "r") as f:
            episode_metadata = [json.loads(line) for line in f]
        
        # Find target episode
        target_episode = None
        for episode in episode_metadata:
            if episode["episode_index"] == trajectory_id:
                target_episode = episode
                break
        if target_episode is None:
            raise ValueError(f"Episode {trajectory_id} not found")

        # Extract required indices (fix KeyError: 'file_index')
        try:
            chunk_index = target_episode["chunk_index"]
            file_index = target_episode["file_index"]
        except KeyError as e:
            raise KeyError(f"Episode missing field {e} (check episodes.jsonl)")

        # Get video original key
        original_key = self.lerobot_modality_meta.video[key].original_key or key

        # Format video path (pass both chunk_index and file_index)
        video_filename = self.video_path_pattern.format(
            chunk_index=chunk_index,
            file_index=file_index,
            episode_index=trajectory_id,
            video_key=original_key
        )
        return self.dataset_path / video_filename

    def get_video(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        # Calculate step indices
        step_indices = self.delta_indices[key] + base_index
        traj_idx = self.get_trajectory_index(trajectory_id)
        max_len = self.trajectory_lengths[traj_idx]
        
        # Clamp indices to valid range
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, max_len - 1)
        assert key.startswith("video."), f"Video key must start with 'video.': {key}"
        subkey = key.replace("video.", "")

        # Get video path and timestamps
        video_path = self.get_video_path(trajectory_id, subkey)
        assert self.curr_traj_data is not None, f"No data for {trajectory_id}"
        assert "timestamp" in self.curr_traj_data.columns, f"No timestamp for {trajectory_id}"
        timestamp = self.curr_traj_data["timestamp"].to_numpy()
        video_timestamp = timestamp[step_indices]

        # Load frames by timestamps
        return get_frames_by_timestamps(
            video_path.as_posix(),
            video_timestamp,
            video_backend=self.video_backend,
            video_backend_kwargs=self.video_backend_kwargs,
        )

    def get_state_or_action(
        self,
        trajectory_id: int,
        modality: str,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        # Calculate step indices
        step_indices = self.delta_indices[key] + base_index
        traj_idx = self.get_trajectory_index(trajectory_id)
        max_len = self.trajectory_lengths[traj_idx]

        # Handle task progress
        if key == "action.task_progress":
            frame_idx_arr = self.curr_traj_data["frame_index"].to_numpy()
            frame_idx = self.retrieve_data_and_pad(
                frame_idx_arr, step_indices, max_len, "first_last"
            )
            return (frame_idx / max_len).reshape(-1, 1)

        # Validate key format
        assert key.startswith(f"{modality}."), f"Key {key} must start with {modality}."
        subkey = key.replace(f"{modality}.", "")

        # Get data array
        le_cfg = getattr(self.lerobot_modality_meta, modality)
        le_key = le_cfg[subkey].original_key or subkey
        assert self.curr_traj_data is not None, f"No data for {trajectory_id}"
        assert le_key in self.curr_traj_data.columns, f"{le_key} not in {trajectory_id}"
        
        data_arr = np.stack(self.curr_traj_data[le_key])
        if data_arr.ndim == 1:
            data_arr = data_arr.reshape(-1, 1)
        assert data_arr.ndim == 2, f"Expected 2D array, got {data_arr.shape}"

        # Slice to correct dimensions
        indices = np.arange(le_cfg[subkey].start, le_cfg[subkey].end)
        data_arr = data_arr[:, indices]

        # Pad and return
        cfg = getattr(self.metadata.modalities, modality)[subkey]
        return self.retrieve_data_and_pad(
            data_arr, step_indices, max_len, "first_last" if cfg.absolute else "zero"
        )

    def get_language(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> list[str]:
        assert self.curr_traj_data is not None, f"No data for {trajectory_id}"
        step_indices = self.delta_indices[key] + base_index
        traj_idx = self.get_trajectory_index(trajectory_id)
        max_len = self.trajectory_lengths[traj_idx]
        
        # Clamp indices
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, max_len - 1)

        # Extract task indices
        assert key.startswith("annotation."), f"Language key must start with 'annotation.': {key}"
        subkey = key.replace("annotation.", "")
        anno_meta = self.lerobot_modality_meta.annotation
        assert anno_meta and subkey in anno_meta, f"{subkey} not in annotation metadata"
        
        orig_key = anno_meta[subkey].original_key or key
        task_indices = [self.curr_traj_data[orig_key][i].item() for i in step_indices]
        return self.tasks.loc[task_indices]["task"].tolist()

    def get_data_by_modality(
        self,
        trajectory_id: int,
        modality: str,
        key: str,
        base_index: int,
    ):
        if modality == "video":
            return self.get_video(trajectory_id, key, base_index)
        elif modality in ["state", "action"]:
            return self.get_state_or_action(trajectory_id, modality, key, base_index)
        elif modality == "language":
            return self.get_language(trajectory_id, key, base_index)
        else:
            raise ValueError(f"Invalid modality: {modality}")


class CachedLeRobotSingleDataset(LeRobotSingleDataset):
    def __init__(self, img_resize: tuple[int, int] | None = None, *args, **kwargs):
        # Initialize resize config
        if img_resize is not None and not isinstance(img_resize, tuple):
            img_resize = tuple(img_resize)
            assert len(img_resize) == 2, f"Resize must be (w, h): {img_resize}"
        self.img_resize = img_resize

        # Initialize parent class
        super().__init__(*args, **kwargs)

        # Cache video frames
        self.cached_frames: dict[str, np.ndarray] = {}
        for key in self.modality_keys["video"]:
            subkey = key.replace("video.", "")
            all_frames = []
            for traj_id, traj_len in tqdm(
                zip(self.trajectory_ids, self.trajectory_lengths),
                total=len(self.trajectory_ids),
                desc=f"Caching {subkey} frames"
            ):
                video_path = self.get_video_path(traj_id, subkey)
                frames = get_all_frames(
                    video_path.as_posix(),
                    video_backend=self.video_backend,
                    video_backend_kwargs=self.video_backend_kwargs,
                    resize_size=self.img_resize,
                )
                assert frames.ndim == 4, f"Expected 4D frames, got {frames.shape}"
                assert frames.shape[3] == 3, f"Expected 3 channels, got {frames.shape[3]}"
                all_frames.append(frames)
            self.cached_frames[subkey] = np.concatenate(all_frames, axis=0)
            print(f"Cached {subkey}: {self.cached_frames[subkey].shape}")
        
        # Calculate frame start indices
        self.start_indices = np.cumsum(self.trajectory_lengths) - self.trajectory_lengths

    def get_video(self, trajectory_id: int, key: str, base_index: int) -> np.ndarray:
        # Calculate step indices
        step_indices = self.delta_indices[key] + base_index
        traj_idx = self.get_trajectory_index(trajectory_id)
        max_len = self.trajectory_lengths[traj_idx]
        
        # Clamp indices
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, max_len - 1)
        
        # Get cached frames
        assert key.startswith("video."), f"Video key must start with 'video.': {key}"
        subkey = key.replace("video.", "")
        abs_indices = self.start_indices[traj_idx] + step_indices
        return self.cached_frames[subkey][abs_indices]

    def set_transforms_metadata(self, metadata: DatasetMetadata):
        # Update video resolution if resized
        if self.img_resize is not None:
            for key in metadata.modalities.video:
                if key in self.modality_keys["video"]:
                    metadata.modalities.video[key].resolution = self.img_resize
        super().set_transforms_metadata(metadata)


def safe_hash(input_tuple):
    """Generate a 128-bit hash for reproducible seeding."""
    tuple_str = repr(input_tuple).encode("utf-8")
    sha256 = hashlib.sha256()
    sha256.update(tuple_str)
    return int(sha256.hexdigest(), 16) & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF


class MixtureSpecElement(BaseModel):
    dataset_path: list[Path] | Path
    """Path to the dataset (single or multiple)."""
    dataset_weight: float
    """Weight of the dataset in the mixture."""
    distribute_weights: bool = False
    """Whether to split weight across multiple paths."""


class LeRobotMixtureDataset(Dataset):
    """Mixture of multiple LeRobot datasets with weighted sampling."""

    def __init__(
        self,
        data_mixture: Sequence[tuple[LeRobotSingleDataset, float]],
        mode: str,
        balance_dataset_weights: bool = True,
        balance_trajectory_weights: bool = True,
        seed: int = 42,
        metadata_config: dict = {"percentile_mixing_method": "min_max"},
    ):
        # Unpack mixture into datasets and weights
        self.datasets: list[LeRobotSingleDataset] = []
        self.dataset_weights: list[float] = []
        for dataset, weight in data_mixture:
            self.datasets.append(dataset)
            self.dataset_weights.append(weight)
        
        # Config
        self.mode = mode
        self.balance_dataset_weights = balance_dataset_weights
        self.balance_trajectory_weights = balance_trajectory_weights
        self.seed = seed
        self.metadata_config = metadata_config

        # Calculate dataset lengths and sampling weights
        self.dataset_lengths = np.array([len(ds) for ds in self.datasets])
        self.dataset_sampling_weights = np.array(self.dataset_weights)
        if self.balance_dataset_weights:
            self.dataset_sampling_weights *= self.dataset_lengths
        self.dataset_sampling_weights /= self.dataset_sampling_weights.sum()

        # Calculate trajectory sampling weights
        self.trajectory_sampling_weights: list[np.ndarray] = []
        for ds in self.datasets:
            weights = np.ones(len(ds.trajectory_lengths))
            if self.balance_trajectory_weights:
                weights *= ds.trajectory_lengths
            weights /= weights.sum()
            self.trajectory_sampling_weights.append(weights)

        # Validate primary dataset (at least one weight=1.0)
        self.primary_indices = np.array(self.dataset_weights) == 1.0
        if not np.any(self.primary_indices):
            raise ValueError("At least one dataset must have weight=1.0 (primary dataset)")

        # Initialize epoch and metadata
        self.set_epoch(0)
        self.update_metadata(metadata_config)

    @property
    def tag(self) -> str:
        return EmbodimentTag.NEW_EMBODIMENT.value

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def sample_step(self, index: int) -> tuple[LeRobotSingleDataset, int, int]:
        # Generate reproducible seed
        seed = index if self.mode != "train" else safe_hash((self.epoch, index, self.seed))
        rng = np.random.default_rng(seed)

        # Sample dataset
        ds_idx = rng.choice(len(self.datasets), p=self.dataset_sampling_weights)
        ds = self.datasets[ds_idx]

        # Sample trajectory
        traj_idx = rng.choice(len(ds.trajectory_ids), p=self.trajectory_sampling_weights[ds_idx])
        traj_id = ds.trajectory_ids[traj_idx]

        # Sample step
        step = rng.choice(ds.trajectory_lengths[traj_idx])
        return ds, traj_id, step

    def __getitem__(self, index: int) -> dict:
        ds, traj_id, step = self.sample_step(index)
        return ds.transforms(ds.get_step_data(traj_id, step))

    def __len__(self) -> int:
        # Length based on primary dataset
        return int((self.dataset_lengths / self.dataset_sampling_weights)[self.primary_indices].max())

    def __str__(self) -> str:
        desc = [{"Dataset": str(ds), "Weight": float(w)} for ds, w in zip(self.datasets, self.dataset_sampling_weights)]
        return json.dumps({"Mixture Dataset": desc}, indent=2)

    @staticmethod
    def compute_overall_statistics(
        per_task_stats: list[dict[str, dict[str, list[float] | np.ndarray]]],
        weights: list[float] | np.ndarray,
        percentile_method: str = "weighted_average",
    ) -> dict[str, dict[str, list[float]]]:
        """Compute weighted statistics across datasets."""
        weights = np.array(weights) / np.sum(weights)
        overall = {}
        modalities = per_task_stats[0].keys()

        for mod in modalities:
            dims = len(per_task_stats[0][mod]["mean"])
            weighted_mean = np.zeros(dims)
            weighted_sq = np.zeros(dims)
            min_list, max_list, q01_list, q99_list = [], [], [], []

            for stats, w in zip(per_task_stats, weights):
                mean = np.array(stats[mod]["mean"])
                std = np.array(stats[mod]["std"])
                weighted_mean += w * mean
                weighted_sq += w * (std**2 + mean**2)
                min_list.append(stats[mod]["min"])
                max_list.append(stats[mod]["max"])
                q01_list.append(stats[mod]["q01"])
                q99_list.append(stats[mod]["q99"])

            # Compute stats
            var = weighted_sq - weighted_mean**2
            overall[mod] = {
                "mean": weighted_mean.tolist(),
                "std": np.sqrt(var).tolist(),
                "min": np.min(min_list, axis=0).tolist(),
                "max": np.max(max_list, axis=0).tolist(),
            }

            # Compute percentiles
            q01_arr = np.array(q01_list)
            q99_arr = np.array(q99_list)
            if percentile_method == "weighted_average":
                overall[mod]["q01"] = np.average(q01_arr, axis=0, weights=weights).tolist()
                overall[mod]["q99"] = np.average(q99_arr, axis=0, weights=weights).tolist()
            elif percentile_method == "min_max":
                overall[mod]["q01"] = np.min(q01_arr, axis=0).tolist()
                overall[mod]["q99"] = np.max(q99_arr, axis=0).tolist()
            else:
                raise ValueError(f"Invalid percentile method: {percentile_method}")

        return overall

    @staticmethod
    def merge_metadata(
        metadatas: list[DatasetMetadata],
        weights: list[float],
        percentile_method: str,
    ) -> DatasetMetadata:
        """Merge metadata from multiple datasets."""
        # Validate embodiment tags
        tags = [m.embodiment_tag for m in metadatas]
        assert all(t == tags[0] for t in tags), "All datasets must have the same embodiment tag"

        # Convert to dicts
        meta_dicts = [m.model_dump(mode="json") for m in metadatas]

        # Merge statistics
        state_stats = [m["statistics"]["state"] for m in meta_dicts]
        action_stats = [m["statistics"]["action"] for m in meta_dicts]
        merged_stats = {
            "state": LeRobotMixtureDataset.compute_overall_statistics(state_stats, weights, percentile_method),
            "action": LeRobotMixtureDataset.compute_overall_statistics(action_stats, weights, percentile_method),
        }

        # Merge modalities (ensure consistency)
        mod_configs = defaultdict(set)
        for m in meta_dicts:
            for mod, cfg in m["modalities"].items():
                mod_configs[mod].add(json.dumps(cfg))
        merged_mods = {}
        for mod, cfgs in mod_configs.items():
            assert len(cfgs) == 1, f"Conflicting configs for {mod}: {cfgs}"
            merged_mods[mod] = json.loads(cfgs.pop())

        # Return merged metadata
        return DatasetMetadata(
            statistics=merged_stats,
            modalities=merged_mods,
            embodiment_tag=tags[0],
        )

    def update_metadata(self, metadata_config: dict):
        """Update merged metadata for transforms."""
        self.merged_metadata = {}
        # Group by embodiment tag
        tag_groups = defaultdict(list)
        for ds in self.datasets:
            tag_groups[ds.tag].append(ds)
        
        # Merge per tag
        for tag, ds_list in tag_groups.items():
            metas = [ds.metadata for ds in ds_list]
            weights = [self.dataset_sampling_weights[self.datasets.index(ds)] for ds in ds_list]
            self.merged_metadata[tag] = self.merge_metadata(
                metas, weights, metadata_config["percentile_mixing_method"]
            )
        
        # Update dataset transforms
        for ds in self.datasets:
            ds.set_transforms_metadata(self.merged_metadata[ds.tag])
