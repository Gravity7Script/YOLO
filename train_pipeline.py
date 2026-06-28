import os
import sys
import gc
import hashlib
import tempfile
import pathlib
import yaml
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

# --- IMPORT COMPLIANT FRONTEND MODULES FROM YOUR BENCHMARK PIPELINE ---
from pipeline import EventDataLoader, NumPyRepresentationGenerator, YOLOBenchmarkPipeline


class EventTrainingDataset(Dataset):
    """
    On-disk memory-mapped Dataset caching voxel representations into raw binary files.
    Fully fork-safe, memory-safe, and highly optimized for quick startup times.

    Expected bbox.npy annotation format (Metavision standard):
        Column 0: t          — timestamp in microseconds
        Column 1: x          — top-left X coordinate (pixels)
        Column 2: y          — top-left Y coordinate (pixels)
        Column 3: w          — bounding box width (pixels)
        Column 4: h          — bounding box height (pixels)
        Column 5: class_id   — integer class label
        Column 6: object_id  — instance tracking ID
        Column 7: confidence — detection confidence score

    Internally prepends a derived frame_idx column (t // delta_t) so the rest
    of the pipeline can group and look up annotations by frame number.
    Final internal layout: [frame_idx, t, x, y, w, h, class_id, object_id, confidence]
    """
    def __init__(self, raw_path, bbox_npy_path, num_bins=5, delta_t=30000, mode="train",
                 split_ratio=0.8, prebuilt_annotation_index=None):
        self.raw_path = raw_path
        self.delta_t = delta_t
        self.num_bins = num_bins
        self.mode = mode

        # Automated cache invalidation: changing num_bins or delta_t produces a new cache
        config_hash = hashlib.md5(f"bins{num_bins}_dt{delta_t}".encode()).hexdigest()[:8]
        self.cache_path = raw_path + f".voxel_cache_{config_hash}.bin"
        self.shape_path = self.cache_path + ".shape.npy"
        self.map_path   = self.cache_path + ".frame_map.npy"

        # Extract sensor resolution safely — open and immediately close the stream
        init_stream = EventDataLoader(input_path=raw_path, delta_t=delta_t)
        self.height, self.width = init_stream.height, init_stream.width
        self.generator = NumPyRepresentationGenerator(self.height, self.width)
        del init_stream
        gc.collect()  # Release underlying C++ OpenEB file handles immediately

        # -------------------------------------------------------------------
        # 1. Build or reuse annotation index
        # -------------------------------------------------------------------
        if prebuilt_annotation_index is not None:
            # Shared by reference from train_dataset — do NOT mutate this dict
            self.annotation_index = prebuilt_annotation_index
            total_annotated_frames = (
                int(max(self.annotation_index.keys()) + 1)
                if self.annotation_index else 0
            )
        else:
            if not os.path.exists(bbox_npy_path):
                raise FileNotFoundError(f"Annotation file not found: '{bbox_npy_path}'")

            print("Loading and indexing annotations...")
            raw_annotations = np.load(bbox_npy_path, allow_pickle=True)

            # --- Timestamp → frame index conversion ---
            # Metavision annotations store absolute microsecond timestamps in column 0.
            # Dividing by delta_t maps each annotation to the same time window used by
            # EventsIterator, so annotation frame 0 = events 0–29999 µs, etc.
            t_col = raw_annotations[:, 0].astype(np.uint32)
            frame_indices = (t_col // delta_t).astype(np.int32)

            # Prepend derived frame_idx as column 0
            # New layout: [frame_idx, t, x, y, w, h, class_id, object_id, confidence]
            raw_annotations = np.column_stack([frame_indices, raw_annotations])

            # Sanity check: print first few mappings so you can verify units are correct
            print("Timestamp → frame index sample (first 5 annotations):")
            for i in range(min(5, len(raw_annotations))):
                print(f"  t={raw_annotations[i, 1]:.0f}µs  →  frame {int(raw_annotations[i, 0])}")

            # O(N log N) vectorized group-by-frame using sort + split
            sorted_order = np.argsort(raw_annotations[:, 0])
            sorted_anns  = raw_annotations[sorted_order]
            keys, starts = np.unique(sorted_anns[:, 0].astype(np.int32), return_index=True)
            groups        = np.split(sorted_anns, starts[1:])

            self.annotation_index  = {int(k): g for k, g in zip(keys, groups)}
            total_annotated_frames = int(keys.max() + 1) if len(keys) > 0 else 0

        # NOTE: On Linux/HPC (fork-based workers), this dict is shared via copy-on-write.
        # Each spawn-based worker (macOS/Windows) gets its own copy — RAM scales with workers.

        # -------------------------------------------------------------------
        # 2. Build on-disk voxel cache if absent
        # -------------------------------------------------------------------
        cache_missing = (
            not os.path.exists(self.cache_path) or
            not os.path.exists(self.shape_path) or
            not os.path.exists(self.map_path)
        )
        if cache_missing:
            print(f"Cache [{config_hash}] not found. Running two-pass memory-safe builder...")

            # PASS 1: Count valid frames so we can allocate the exact memmap size
            # (Two passes are required because np.memmap needs the shape upfront.)
            # NOTE: Assumes deterministic file replay. Live camera input is not supported here.
            print("Pass 1/2: Counting valid annotated frames...")
            frame_count  = 0
            count_stream = EventDataLoader(input_path=raw_path, delta_t=delta_t)
            try:
                for frame_idx, event_slice in enumerate(count_stream):
                    if frame_idx >= total_annotated_frames:
                        break
                    if len(event_slice) > 0 and int(frame_idx) in self.annotation_index:
                        frame_count += 1
            finally:
                del count_stream
                gc.collect()

            shape = (frame_count, self.num_bins, self.height, self.width)
            np.save(self.shape_path, np.array(shape))

            # Allocate the full binary file on disk at once (no RAM used)
            mmap_array    = np.memmap(self.cache_path, dtype='float32', mode='w+', shape=shape)
            frame_index_map = []

            # PASS 2: Compute voxels and write directly to disk slot by slot
            print(f"Pass 2/2: Writing {frame_count} voxel frames to disk...")
            write_stream = EventDataLoader(input_path=raw_path, delta_t=delta_t)
            write_idx    = 0
            try:
                for frame_idx, event_slice in enumerate(write_stream):
                    if frame_idx >= total_annotated_frames:
                        break
                    if len(event_slice) == 0 or int(frame_idx) not in self.annotation_index:
                        continue

                    mmap_array[write_idx] = self.generator.to_voxel_grid(
                        event_slice, num_bins=self.num_bins
                    )
                    # Track which original frame_idx this cache slot maps to
                    frame_index_map.append(frame_idx)
                    write_idx += 1
            finally:
                del write_stream
                gc.collect()

            mmap_array.flush()
            del mmap_array

            # Save the frame→cache mapping so __getitem__ can look up annotations correctly
            np.save(self.map_path, np.array(frame_index_map, dtype=np.int32))
            print("Cache build complete.")

        # -------------------------------------------------------------------
        # 3. Load metadata and define train / val index split
        # -------------------------------------------------------------------
        saved_shape_raw  = np.load(self.shape_path)

        # Store shape as plain Python ints on the instance so lazy memmap workers
        # don't need a filesystem read — _saved_shape survives process fork cleanly
        self._saved_shape      = tuple(int(x) for x in saved_shape_raw)
        total_cached_frames    = self._saved_shape[0]
        self.frame_index_map   = np.load(self.map_path)

        split_idx = int(total_cached_frames * split_ratio)
        if self.mode == "train":
            self.indices = np.arange(0, split_idx)
        else:  # val
            self.indices = np.arange(split_idx, total_cached_frames)

        print(f"Dataset [{self.mode}] ready — {len(self.indices)} frames.")

    # -----------------------------------------------------------------------

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        """
        Returns one sample. Opens the memmap lazily per worker process for fork-safety.

        Internal annotation column layout after prepending frame_idx:
            0: frame_idx   (derived)
            1: t           (µs timestamp)
            2: x           (top-left, pixels)
            3: y           (top-left, pixels)
            4: w           (width, pixels)
            5: h           (height, pixels)
            6: class_id
            7: object_id
            8: confidence
        """
        # Lazy open: each DataLoader worker opens its own handle on first access.
        # On Linux this is a no-op after the first call (shared mmap via fork).
        # On macOS/Windows this re-opens the file correctly after spawn.
        if not hasattr(self, 'mmap_voxels'):
            self.mmap_voxels = np.memmap(
                self.cache_path, dtype='float32', mode='r', shape=self._saved_shape
            )

        # Map split-local index → cache slot → original recording frame number
        absolute_idx       = self.indices[idx]
        original_frame_idx = self.frame_index_map[absolute_idx]

        # Read voxel frame from disk via memory mapping
        voxel_grid = self.mmap_voxels[absolute_idx]

        # .copy() is mandatory: torch.from_numpy cannot wrap a read-only memmap slice
        img_tensor = torch.from_numpy(voxel_grid.copy()).float()

        # O(1) annotation lookup using pre-built index dict
        frame_bboxes = self.annotation_index.get(int(original_frame_idx), np.zeros((0, 9)))
        num_boxes    = len(frame_bboxes)

        labels_tensor = torch.zeros((num_boxes, 5), dtype=torch.float32)

        if num_boxes > 0:
            # Integrity check: class_id (col 6) must be a clean integer
            assert np.all(
                frame_bboxes[:, 6] == frame_bboxes[:, 6].astype(np.int32)
            ), f"Non-integer class_id detected in frame {int(original_frame_idx)}"

            # Extract pixel coordinates from Metavision format (top-left x,y + w,h)
            x_min = frame_bboxes[:, 2].astype(np.float32)   # top-left x
            y_min = frame_bboxes[:, 3].astype(np.float32)   # top-left y
            w_abs = frame_bboxes[:, 4].astype(np.float32)   # box width
            h_abs = frame_bboxes[:, 5].astype(np.float32)   # box height

            # Convert to YOLO normalised format: [class, x_center, y_center, w, h] in [0,1]
            labels_tensor[:, 0] = torch.from_numpy(frame_bboxes[:, 6].astype(np.float32))  # class_id
            labels_tensor[:, 1] = torch.from_numpy((x_min + w_abs / 2.0) / self.width)     # x_center
            labels_tensor[:, 2] = torch.from_numpy((y_min + h_abs / 2.0) / self.height)    # y_center
            labels_tensor[:, 3] = torch.from_numpy(w_abs / self.width)                      # norm width
            labels_tensor[:, 4] = torch.from_numpy(h_abs / self.height)                     # norm height

        return {
            "img":    img_tensor,
            "cls":    labels_tensor[:, 0],       # shape: (num_boxes,)
            "bboxes": labels_tensor[:, 1:5],     # shape: (num_boxes, 4)
            "h":      self.height,
            "w":      self.width,
        }


# ---------------------------------------------------------------------------
# COLLATE
# ---------------------------------------------------------------------------

def custom_yolo_collate(batch):
    """
    Packs variable-length per-image bounding boxes into a single flat tensor.

    Output 'targets' shape: (total_boxes_in_batch, 6)
    Columns: [batch_image_idx, class_id, x_center, y_center, w, h]
    """
    img_list     = []
    targets_list = []

    for i, sample in enumerate(batch):
        img_list.append(sample["img"])
        num_boxes = len(sample["cls"])

        if num_boxes > 0:
            batch_idx      = torch.full((num_boxes, 1), i, dtype=torch.float32)
            cls_ids        = sample["cls"].unsqueeze(1)
            bboxes         = sample["bboxes"]
            sample_targets = torch.cat([batch_idx, cls_ids, bboxes], dim=1)
            targets_list.append(sample_targets)

    batched_imgs    = torch.stack(img_list, dim=0)
    batched_targets = (
        torch.cat(targets_list, dim=0)
        if len(targets_list) > 0
        else torch.zeros((0, 6), dtype=torch.float32)
    )

    return {"img": batched_imgs, "targets": batched_targets}


# ---------------------------------------------------------------------------
# TRAINER
# ---------------------------------------------------------------------------

class EventYOLOTrainer(DetectionTrainer):
    """
    Subclassed Ultralytics DetectionTrainer.
    Overrides model loading, dataset building, and dataloader construction
    to inject our custom 5-channel patched model and memmap dataset.

    CRITICAL: custom_pipeline, custom_train_dataset, and custom_val_dataset
    must be assigned BEFORE super().__init__() because Ultralytics calls
    get_model() and build_dataset() inside its constructor immediately.
    """
    def __init__(self, custom_pipeline, custom_train_dataset, custom_val_dataset, overrides=None):
        self.custom_pipeline       = custom_pipeline
        self.custom_train_dataset  = custom_train_dataset
        self.custom_val_dataset    = custom_val_dataset
        super().__init__(overrides=overrides)

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Returns our pre-patched 5-channel nn.Module instead of loading from yaml."""
        return self.custom_pipeline.model.model

    def build_dataset(self, img_path, mode="train", batch=None):
        """Returns our memmap dataset instead of scanning a folder of images."""
        return self.custom_val_dataset if mode == "val" else self.custom_train_dataset

    def get_dataloader(self, dataset, batch_size=16, rank=0, mode="train"):
        """
        Constructs DataLoader with our custom collate function.
        Injects DistributedSampler automatically when DDP is active.
        """
        sampler = None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            sampler = DistributedSampler(dataset, shuffle=(mode == "train"))

        # pin_memory only benefits GPU training — skip on CPU to avoid warning
        pin_memory = (self.custom_pipeline.device.type != 'cpu')

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(mode == "train" and sampler is None),
            sampler=sampler,
            num_workers=self.args.workers,
            collate_fn=custom_yolo_collate,
            pin_memory=pin_memory,
        )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # --- Configuration ---
    RAW_FILE_PATH        = "train_recording.raw"
    BBOX_FILE_PATH       = "bbox.npy"
    NUM_CLASSES          = 2
    CHANNELS             = 5       # Must match num_bins in EventTrainingDataset
    MODEL_SIZE_VARIANT   = "yolo11n.yaml"
    GLOBAL_TARGET_EPOCHS = 50

    # 1. Load model and apply 5-channel layer surgery
    pipeline_wrapper = YOLOBenchmarkPipeline(
        model_variant=MODEL_SIZE_VARIANT, input_channels=CHANNELS
    )

    first_conv = next(
        m for m in pipeline_wrapper.model.model.modules()
        if isinstance(m, torch.nn.Conv2d)
    )
    print(f"First Conv2d input channels: {first_conv.in_channels}")
    if first_conv.in_channels != CHANNELS:
        raise RuntimeError("Layer surgery mismatch — check YOLOBenchmarkPipeline.")

    # 2. Build train and val datasets
    # val reuses train's annotation_index by reference (no second file read or sort)
    try:
        train_dataset = EventTrainingDataset(
            raw_path=RAW_FILE_PATH,
            bbox_npy_path=BBOX_FILE_PATH,
            num_bins=CHANNELS,
            mode="train",
        )
        val_dataset = EventTrainingDataset(
            raw_path=RAW_FILE_PATH,
            bbox_npy_path=BBOX_FILE_PATH,
            num_bins=CHANNELS,
            mode="val",
            prebuilt_annotation_index=train_dataset.annotation_index,
        )
    except Exception as e:
        print(f"Dataset build failed: {e}")
        sys.exit(1)

    # 3. Create placeholder yaml, configure training, run
    temp_yaml_path = None
    try:
        # Ultralytics requires a data yaml path even though our build_dataset override
        # intercepts before any files are actually read from it.
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            anchor = str(pathlib.Path(f.name).parent)
            yaml.dump({
                'path':  anchor,
                'train': anchor,
                'val':   anchor,
                'nc':    NUM_CLASSES,
                'names': {i: f"class_{i}" for i in range(NUM_CLASSES)},
            }, f)
            temp_yaml_path = f.name

        # Device selection — CPU safe, SLURM CUDA_VISIBLE_DEVICES aware
        if pipeline_wrapper.device.type == 'cpu':
            target_device_id = 'cpu'
        else:
            target_device_id = (
                pipeline_wrapper.device.index
                if pipeline_wrapper.device.index is not None
                else 0
                # device.index is None for torch.device('cuda') without explicit index.
                # SLURM remaps CUDA_VISIBLE_DEVICES so '0' always refers to the allocated GPU.
            )

        img_dimensions = [train_dataset.height, train_dataset.width]

        # Safe checkpoint resume:
        # We do NOT use resume=True because it causes Ultralytics to reload args.yaml from
        # the checkpoint, bypassing our get_model() override and wiping the 5-channel patch.
        # Instead we pass last.pt as the model source (weight init only) and calculate
        # remaining epochs manually to prevent epoch inflation on resubmission.
        checkpoint_target = pathlib.Path("Event_YOLOv11/Voxel_Run/weights/last.pt")
        if checkpoint_target.exists():
            # weights_only=False required: checkpoint contains optimizer state (non-tensor)
            ckpt_dict        = torch.load(checkpoint_target, map_location='cpu', weights_only=False)
            epochs_completed = ckpt_dict.get('epoch', -1) + 1  # Ultralytics uses 0-indexed epochs
            remaining_epochs = max(1, GLOBAL_TARGET_EPOCHS - epochs_completed)
            del ckpt_dict

            print(f"Checkpoint found. Completed: {epochs_completed} epochs. Remaining: {remaining_epochs}.")
            selected_model = str(checkpoint_target)
        else:
            print(f"No checkpoint found. Starting fresh — {GLOBAL_TARGET_EPOCHS} epochs.")
            selected_model   = MODEL_SIZE_VARIANT
            remaining_epochs = GLOBAL_TARGET_EPOCHS

        training_arguments = dict(
            model   = selected_model,
            data    = temp_yaml_path,
            epochs  = remaining_epochs,
            batch   = 16,
            imgsz   = img_dimensions,   # [H, W] — verify orientation with dry-run assert below
            workers = 4,
            device  = target_device_id,
            project = "Event_YOLOv11",
            name    = "Voxel_Run",
            plots   = True,
            resume  = False,  # MUST stay False — see checkpoint comment above
        )

        # 4. Dry-run: pull two real samples through the full dataloader stack
        # Safe because EventTrainingDataset is index-based (stateless), not a stream.
        print("\nRunning dry-run shape verification...")
        test_loader = DataLoader(train_dataset, batch_size=2, collate_fn=custom_yolo_collate)
        test_batch  = next(iter(test_loader))
        print(f"Dry-run output shape: {list(test_batch['img'].shape)}")
        # Expected: [2, CHANNELS, HEIGHT, WIDTH]

        assert test_batch['img'].shape[1] == CHANNELS, (
            f"Channel count mismatch: got {test_batch['img'].shape[1]}, expected {CHANNELS}."
        )
        assert test_batch['img'].shape[2] == train_dataset.height, (
            f"Height mismatch: tensor={test_batch['img'].shape[2]}, sensor={train_dataset.height}. "
            f"Swap img_dimensions to [width, height]."
        )
        assert test_batch['img'].shape[3] == train_dataset.width, (
            f"Width mismatch: tensor={test_batch['img'].shape[3]}, sensor={train_dataset.width}. "
            f"Swap img_dimensions to [width, height]."
        )
        print("Shape verification passed.")

        # 5. Initialise trainer
        print("\nInitialising EventYOLOTrainer...")
        trainer = EventYOLOTrainer(
            custom_pipeline      = pipeline_wrapper,
            custom_train_dataset = train_dataset,
            custom_val_dataset   = val_dataset,
            overrides            = training_arguments,
        )

        # Confirm the 5-channel patch survived Ultralytics' internal init sequence
        patched_conv = next(
            m for m in trainer.model.modules() if isinstance(m, torch.nn.Conv2d)
        )
        assert patched_conv.in_channels == CHANNELS, (
            f"Patch overwritten during trainer init! "
            f"Got {patched_conv.in_channels} channels, expected {CHANNELS}. "
            f"Override _setup_model in EventYOLOTrainer to re-apply the patch."
        )
        print(f"Patch confirmed: first Conv2d has {patched_conv.in_channels} input channels.")

        print("\nStarting training...")
        trainer.train()

    finally:
        # Always delete the temp yaml, even if training crashes
        if temp_yaml_path and os.path.exists(temp_yaml_path):
            os.remove(temp_yaml_path)