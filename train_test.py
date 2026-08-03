"""
Event-Camera YOLO Training Pipeline
====================================

Trains a YOLO model (via a custom Ultralytics DetectionTrainer subclass) on
voxelized event-camera data, using the same voxelization / channel-adaptation
logic as pipeline.py (EventDataLoader, PyTorchGPUVoxelGenerator,
YOLOBenchmarkPipeline) so that training and inference preprocessing stay in
lockstep.

Three invariants must match pipeline.py exactly, or the trained model will
see out-of-distribution input at inference time (see pipeline.py's module
docstring for the inference-side half of this contract):
  1. Every frame is padded into a FIXED 1280x1280 canvas (`pad_h`/`pad_w`
     below), corner-anchored (zero-pad bottom/right only) -- never derived
     from sensor resolution.
  2. No 0-255 / 0-1 image-style normalization is applied -- raw voxel
     values go to the model as-is (only NaN/Inf guarded).
  3. `NUM_CLASSES` / `CHANNELS` here must match `input_channels` and the
     Detect-head class count `pipeline.py` and any downstream inference
     code assume.

Two-pass caching design: on first use, each (raw event file, annotation
file) pair is voxelized once and cached to disk as a flat float32 binary
blob (`EventTrainingDataset._build_cache`), then re-read via direct
seek+read on every subsequent __getitem__ -- deliberately avoiding
`np.memmap`'s full virtual-memory mapping to keep per-worker RSS low on
memory-constrained HPC nodes with many DataLoader workers.
"""

import os
import sys
import gc
import csv
import hashlib
import tempfile
import pathlib
import yaml
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch.utils.data.distributed import DistributedSampler
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.autobackend import AutoBackend
import ultralytics.utils.checks  # noqa: F401 -- imported for its import-time side effects (env/version checks); not referenced directly

# Suppress GUI display errors in headless HPC / container environments
# (no X server, no display attached to compute nodes).
os.environ["MPLBACKEND"] = "Agg"
os.environ["DISPLAY"] = ""
os.environ["QT_QPA_PLATFORM"] = "offscreen"

# Reuse the exact same event-loading / voxelization / channel-adaptation
# logic that the inference pipeline uses, so training and inference can
# never silently drift apart.
from benchmark_pipeline import EventDataLoader, PyTorchGPUVoxelGenerator, YOLOBenchmarkPipeline

# Dynamic base-directory detection (works whether launched locally, in a
# Docker container, or as an HPC batch job with a different CWD).
BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw_data"
LABEL_DATA_DIR = BASE_DIR / "data" / "label_data"


# =========================================================================== #
# Dataset Definition
# =========================================================================== #
class EventTrainingDataset(Dataset):
    """Voxelizes one (raw event file, annotation file) pair once, caches the
    result to disk, and serves individual frames via direct file I/O.

    Deliberately avoids `np.memmap` for the *read* path: memmap keeps pages
    resident in the OS page cache / process address space as they're
    touched, which across many DataLoader workers each iterating a large
    dataset can quietly balloon RSS on shared HPC nodes. Plain seek+read
    reads exactly the bytes needed per sample and lets them be freed
    immediately.
    """

    def __init__(self, raw_path, bbox_npy_path, device,
                 num_bins=3, delta_t=33333, mode="train",
                 split_ratio=0.8, prebuilt_annotation_index=None, num_classes=3):
        self.raw_path = str(raw_path)
        self.bbox_npy_path = str(bbox_npy_path)
        self.delta_t = delta_t
        self.num_bins = num_bins
        self.mode = mode
        self.device = device
        self.num_classes = num_classes

        # Cache is keyed on (num_bins, delta_t) so changing either
        # voxelization parameter automatically invalidates stale caches
        # from a previous run rather than silently reusing mismatched data.
        config_hash = hashlib.md5(f"bins{num_bins}_dt{delta_t}".encode()).hexdigest()[:8]
        self.cache_path = self.raw_path + f".voxel_cache_{config_hash}.bin"
        self.shape_path = self.cache_path + ".shape.npy"
        self.map_path = self.cache_path + ".frame_map.npy"

        # Only used to read the sensor's native resolution; discarded
        # immediately rather than kept alive as a live stream handle.
        init_stream = EventDataLoader(input_path=self.raw_path, delta_t=delta_t)
        self.height, self.width = init_stream.height, init_stream.width
        del init_stream
        gc.collect()

        self.generator = PyTorchGPUVoxelGenerator(self.height, self.width, device)

        # Fixed training canvas size -- MUST match pipeline.py's PAD_HEIGHT /
        # PAD_WIDTH exactly. See module docstring.
        self.pad_h = 1280
        self.pad_w = 1280

        # Lazily-opened, per-(worker-)process file handle for the read path
        # in __getitem__ -- see _get_file_handle().
        self._fh = None

        # --------------------------------------------------------------- #
        # Map bounding-box annotations to voxel-frame indices.
        # --------------------------------------------------------------- #
        if prebuilt_annotation_index is not None:
            # Train/val split for the *same* raw file shares one annotation
            # index (built once by the "train" instance) to avoid parsing
            # the annotation file twice.
            self.annotation_index = prebuilt_annotation_index
            total_annotated_frames = (
                int(max(self.annotation_index.keys()) + 1)
                if self.annotation_index else 0
            )
        else:
            if not os.path.exists(self.bbox_npy_path):
                raise FileNotFoundError(f"Annotation file not found: '{self.bbox_npy_path}'")
            print(f"Indexing structured annotations for {Path(self.bbox_npy_path).name}...")

            structured_anns = np.load(self.bbox_npy_path, allow_pickle=True)
            t_col = structured_anns["t"].astype(np.int64)
            # Each annotation's timestamp maps to the voxel frame index whose
            # [frame_idx * delta_t, (frame_idx + 1) * delta_t) window contains it.
            frame_indices = (t_col // delta_t).astype(np.int32)

            raw_annotations = np.column_stack([
                frame_indices,
                structured_anns["t"].astype(np.float32),
                structured_anns["x"].astype(np.float32),
                structured_anns["y"].astype(np.float32),
                structured_anns["w"].astype(np.float32),
                structured_anns["h"].astype(np.float32),
                structured_anns["class_id"].astype(np.float32),
                structured_anns["track_id"].astype(np.float32),
                structured_anns["class_confidence"].astype(np.float32),
            ])

            # Group annotations by frame index via a single sort + split
            # (vectorized) rather than looping in Python per-annotation.
            order = np.argsort(raw_annotations[:, 0])
            sorted_anns = raw_annotations[order]
            keys, starts = np.unique(sorted_anns[:, 0].astype(np.int32), return_index=True)
            groups = np.split(sorted_anns, starts[1:])

            self.annotation_index = {int(k): g for k, g in zip(keys, groups)}
            total_annotated_frames = int(keys.max() + 1) if len(keys) > 0 else 0

        # --------------------------------------------------------------- #
        # Build the on-disk voxel cache if it doesn't already exist.
        # --------------------------------------------------------------- #
        cache_missing = (
            not os.path.exists(self.cache_path)
            or not os.path.exists(self.shape_path)
            or not os.path.exists(self.map_path)
        )
        if cache_missing:
            # Only rank 0 builds the cache in a multi-GPU/DDP job -- every
            # other rank waits at the barrier below rather than each
            # redundantly re-voxelizing (and racing to write) the same file.
            is_rank_zero = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
            if is_rank_zero:
                print(f"Cache [{config_hash}] not found — building...")
                self._build_cache(self.raw_path, delta_t, total_annotated_frames)

            if torch.distributed.is_initialized():
                torch.distributed.barrier()  # wait for rank 0 to finish before any rank reads the cache

        saved_shape = tuple(int(x) for x in np.load(self.shape_path))
        self._saved_shape = saved_shape
        total_cached_frames = saved_shape[0]
        self.frame_index_map = np.load(self.map_path)

        # Randomized (not contiguous) train/val split. A hard "first 80% /
        # last 20%" split ties validation to whatever happened to occur
        # late in the recording (a specific time-of-day segment, a
        # different traffic density, etc.) rather than a representative
        # cross-section of the whole sequence -- shuffling before splitting
        # avoids that bias.
        #
        # The seed MUST be fixed (not time-based) and identical between the
        # "train" and "val" EventTrainingDataset instances built for the
        # same raw file: they're constructed as two separate objects that
        # never communicate with each other, so if their permutations
        # differed even slightly, frames could leak into both splits (or
        # into neither). A fixed seed guarantees both independently compute
        # the exact same permutation and therefore a clean, disjoint split
        # -- this also matters for DDP, where every rank must derive the
        # identical split without any cross-rank coordination.
        split_idx = int(total_cached_frames * split_ratio)
        rng = np.random.default_rng(seed=42)
        shuffled_indices = rng.permutation(total_cached_frames)
        selected = shuffled_indices[:split_idx] if self.mode == "train" else shuffled_indices[split_idx:]

        # Sort the *selected* subset (this only changes the order frames are
        # stored/read in, not which frames were chosen) to keep __getitem__'s
        # disk reads roughly sequential rather than scattered across the
        # cache file -- the split itself is still a genuinely random
        # cross-section of the recording.
        self.indices = np.sort(selected)

        # Precompute the fixed per-frame byte size once so __getitem__ only
        # does a multiply + seek, not a shape recomputation, per sample.
        self.bytes_per_element = 4  # float32
        self.elements_per_frame = self.num_bins * self.pad_h * self.pad_w
        self.bytes_per_frame = self.elements_per_frame * self.bytes_per_element

        print(f"Dataset [{self.mode}] ready (Direct I/O) — {len(self.indices)} frames.")

    def _build_cache(self, raw_path, delta_t, total_annotated_frames):
        """Voxelize the raw event stream once and write it to a flat
        float32 binary cache on disk, alongside a shape file and a
        frame-index map (cached-frame-position -> original stream frame
        index, needed to look up annotations later).

        Requires two passes over the raw stream:
          Pass 1 (count): determine how many frames will actually be cached,
          so the on-disk array can be pre-sized. We can't get this from
          `annotation_index` alone -- annotated-but-motionless objects
          (e.g. a parked vehicle) can produce a labeled frame with *zero*
          events, which we still want to skip. Counting requires touching
          the real event data, not just the annotation index.
          Pass 2 (write): re-iterate, voxelize each qualifying frame, and
          write it into the now-correctly-sized memmap.
        """
        frame_count = 0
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

        shape = (frame_count, self.num_bins, self.pad_h, self.pad_w)
        np.save(self.shape_path, np.array(shape))

        # `np.memmap` is used here (write path only) deliberately: writing
        # sequentially to a memory-mapped file lets the OS flush pages to
        # disk incrementally rather than holding the whole cache in RAM,
        # which matters since a single cache can be multiple GB. This is
        # different from -- and not in tension with -- avoiding memmap on
        # the *read* path in __getitem__ (see class docstring).
        mmap_array = np.memmap(self.cache_path, dtype="float32", mode="w+", shape=shape)
        frame_index_map = []

        write_stream = EventDataLoader(input_path=raw_path, delta_t=delta_t)
        write_idx = 0
        try:
            for frame_idx, event_slice in enumerate(write_stream):
                if frame_idx >= total_annotated_frames:
                    break
                if len(event_slice) == 0 or int(frame_idx) not in self.annotation_index:
                    continue

                voxel_tensor, _ = self.generator.to_voxel_grid_gpu(event_slice, num_bins=self.num_bins)

                # Corner-anchored zero-pad to the fixed training canvas --
                # must match pipeline.py's pad_tensor_gpu exactly (bottom/
                # right padding only, image anchored top-left).
                h_nat, w_nat = voxel_tensor.shape[1], voxel_tensor.shape[2]
                if h_nat != self.pad_h or w_nat != self.pad_w:
                    voxel_tensor = torch.nn.functional.pad(
                        voxel_tensor, (0, self.pad_w - w_nat, 0, self.pad_h - h_nat)
                    )

                mmap_array[write_idx] = voxel_tensor.cpu().numpy()
                frame_index_map.append(frame_idx)
                write_idx += 1
        finally:
            del write_stream
            gc.collect()

        mmap_array.flush()
        del mmap_array  # release the memmap (and its OS-level mapping) before returning
        np.save(self.map_path, np.array(frame_index_map, dtype=np.int32))

    def _get_file_handle(self):
        """Lazily open (and keep open) this process's read handle to the
        voxel cache file.

        Opening a file is a real syscall with real latency, especially on
        HPC network filesystems (Lustre/NFS/etc.) -- re-opening it on every
        single __getitem__ call (as a `with open(...) as f:` block would)
        adds that cost to every one of the many millions of samples read
        over a full training run. Since DataLoader workers are separate
        processes and `persistent_workers=True` keeps them alive for the
        whole run, opening once per worker process and reusing the handle
        removes that overhead almost entirely.

        Must stay lazy (opened on first *use*, not in __init__): a real
        file handle isn't picklable, and Dataset instances are pickled to
        worker processes when the DataLoader spawns them. Opening lazily
        means `_fh` simply doesn't exist yet at pickle time.
        """
        if self._fh is None:
            self._fh = open(self.cache_path, "rb")
        return self._fh

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        absolute_idx = self.indices[idx]
        original_frame_idx = int(self.frame_index_map[absolute_idx])

        # Direct seek+read of exactly this frame's bytes from the cache.
        offset = absolute_idx * self.bytes_per_frame
        fh = self._get_file_handle()
        fh.seek(offset)
        raw_bytes = fh.read(self.bytes_per_frame)

        # .copy() is required: np.frombuffer returns a read-only view over
        # `raw_bytes`, and torch.from_numpy needs a writable/owned array.
        voxel_np = np.frombuffer(raw_bytes, dtype=np.float32).reshape(self.num_bins, self.pad_h, self.pad_w)
        img_tensor = torch.from_numpy(voxel_np.copy())

        frame_bboxes = self.annotation_index.get(original_frame_idx, np.zeros((0, 9)))

        if len(frame_bboxes) > 0:
            c_id = frame_bboxes[:, 6]
            bx = frame_bboxes[:, 2]
            by = frame_bboxes[:, 3]
            bw = frame_bboxes[:, 4]
            bh = frame_bboxes[:, 5]

            # Drop non-finite boxes, degenerate (near-zero) boxes, and any
            # class id outside the trained range (defensive against label
            # noise in the raw annotation files). Bound comes from
            # self.num_classes (set at construction), NOT a hardcoded
            # literal -- previously this was a bare `< 3`, silently
            # decoupled from NUM_CLASSES in __main__, so changing the
            # class count in one place wouldn't propagate here.
            valid_mask = (
                np.isfinite(bx) & np.isfinite(by) & np.isfinite(bw) & np.isfinite(bh)
                & (bw > 0.1) & (bh > 0.1) & (c_id >= 0) & (c_id < self.num_classes)
            )

            filtered_cls = c_id[valid_mask]
            filtered_bx = bx[valid_mask]
            filtered_by = by[valid_mask]
            filtered_bw = bw[valid_mask]
            filtered_bh = bh[valid_mask]

            num_boxes = len(filtered_cls)
        else:
            num_boxes = 0

        labels_tensor = torch.zeros((num_boxes, 5), dtype=torch.float32)
        if num_boxes > 0:
            # Annotations are in native pixel space; normalizing by
            # pad_w/pad_h (not native width/height) directly yields the
            # correct fraction-of-padded-canvas coordinates, since the
            # native image sits corner-anchored (top-left) inside the
            # zero-padded canvas -- no additional scaling is needed.
            x_center = (filtered_bx + filtered_bw / 2.0) / self.pad_w
            y_center = (filtered_by + filtered_bh / 2.0) / self.pad_h
            w_norm = filtered_bw / self.pad_w
            h_norm = filtered_bh / self.pad_h

            labels_tensor[:, 0] = torch.from_numpy(filtered_cls.astype(np.float32))
            labels_tensor[:, 1] = torch.from_numpy(np.clip(x_center, 0.0, 1.0))
            labels_tensor[:, 2] = torch.from_numpy(np.clip(y_center, 0.0, 1.0))
            labels_tensor[:, 3] = torch.from_numpy(np.clip(w_norm, 1e-4, 1.0))
            labels_tensor[:, 4] = torch.from_numpy(np.clip(h_norm, 1e-4, 1.0))

        # Ratio between the padded canvas and the sensor's native resolution
        # -- consumed by Ultralytics' own scale_boxes-based validation utils.
        r_h = self.pad_h / self.height
        r_w = self.pad_w / self.width

        return {
            "img": img_tensor.float(),
            "cls": labels_tensor[:, 0].float(),
            "bboxes": labels_tensor[:, 1:5].float(),
            "ori_shape": (self.height, self.width),
            "resized_shape": (self.pad_h, self.pad_w),
            "ratio_pad": (r_w, r_h, 0.0, 0.0),
            "im_file": f"frame_{idx}.bin",
        }

    def __del__(self):
        # Best-effort cleanup of the lazily-opened read handle. Not
        # load-bearing (the OS reclaims file descriptors on process exit
        # regardless), just tidy.
        fh = getattr(self, "_fh", None)
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass


# =========================================================================== #
# Collate Function
# =========================================================================== #
def event_collate(batch):
    """Collates a list of per-sample dicts (from EventTrainingDataset) into
    a single batch dict in the layout Ultralytics' detection loss expects.

    `batch_idx` flattens per-image box lists into one long tensor tagging
    each box with which image (row) in the stacked batch it belongs to --
    this is how Ultralytics' loss function knows which boxes to compare
    against which image's predictions once everything is concatenated.
    """
    batch = [b for b in batch if b is not None]
    if not batch:
        # Empty batch (e.g. every sample in this batch was filtered out
        # upstream) -- return correctly-shaped empty tensors so downstream
        # code doesn't need special-case handling for "no batch".
        return {
            "img": torch.zeros((0, 3, 1280, 1280), dtype=torch.float32),
            "batch_idx": torch.zeros((0,), dtype=torch.float32),
            "cls": torch.zeros((0, 1), dtype=torch.float32),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32),
            "ori_shape": [], "resized_shape": [], "ratio_pad": [], "im_file": [],
        }

    img_list = [sample["img"] for sample in batch]
    batch_idx_list = []
    cls_list = []
    bboxes_list = []
    ori_shape_list = [sample["ori_shape"] for sample in batch]
    resized_shape_list = [sample["resized_shape"] for sample in batch]
    ratio_pad_list = [sample["ratio_pad"] for sample in batch]
    im_file_list = [sample["im_file"] for sample in batch]

    for i, sample in enumerate(batch):
        if sample["cls"].numel() > 0:
            batch_idx_list.append(torch.full((sample["cls"].size(0),), i, dtype=torch.float32))
            cls_list.append(sample["cls"])
            bboxes_list.append(sample["bboxes"])

    return {
        "img": torch.stack(img_list, dim=0),
        "batch_idx": torch.cat(batch_idx_list, dim=0) if batch_idx_list else torch.zeros((0,), dtype=torch.float32),
        "cls": torch.cat(cls_list, dim=0).view(-1, 1) if cls_list else torch.zeros((0, 1), dtype=torch.float32),
        "bboxes": torch.cat(bboxes_list, dim=0) if bboxes_list else torch.zeros((0, 4), dtype=torch.float32),
        "ori_shape": ori_shape_list,
        "resized_shape": resized_shape_list,
        "ratio_pad": ratio_pad_list,
        "im_file": im_file_list,
    }


# =========================================================================== #
# Custom YOLO Trainer
# =========================================================================== #
class EventYOLOTrainer(DetectionTrainer):
    """Subclasses Ultralytics' DetectionTrainer to plug in the event-camera
    dataset/pipeline in place of Ultralytics' normal image-file dataset
    loading, while reusing its training loop, optimizer, scheduler, and
    loss machinery unchanged.
    """

    def __init__(self, pipeline, train_dataset, val_dataset, overrides=None):
        self.pipeline = pipeline
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        super().__init__(overrides=overrides)
        self.add_callback("on_train_batch_end", self.check_loss_sanity)
        self.add_callback("on_fit_epoch_end", self.track_best_checkpoint)

    def check_loss_sanity(self, trainer):
        """Hard-stop training immediately on NaN/Inf loss rather than
        burning further GPU-hours on a run that's already diverged --
        important on HPC where a silent NaN run can otherwise consume an
        entire scheduled job allocation for nothing.
        """
        if hasattr(trainer, "loss_items") and trainer.loss_items is not None:
            loss_vals = [float(x) for x in trainer.loss_items]
            if any(np.isnan(x) or np.isinf(x) for x in loss_vals):
                print("\n🚨 Loss anomaly detected (NaN or Inf). Terminating execution.")
                sys.exit(1)

    def track_best_checkpoint(self, trainer):
        """Annotates results.csv with three extra columns for post-run
        analysis, run after every epoch (results.csv is tiny -- a handful
        to a few hundred rows -- so re-reading/rewriting it every epoch is
        negligible next to an actual training step):

          - best_checkpoint: True on exactly the one epoch whose weights
            are CURRENTLY saved as best.pt, False everywhere else.
          - best_fitness_so_far: running max of fitness, so the
            convergence/plateau/overfitting curve (the exact kind of table
            built by hand earlier to diagnose an overfitting run) is
            visible directly in the CSV without recomputing it.
          - epoch_time_sec: per-epoch duration. Ultralytics' own "time"
            column is cumulative since training start, so spotting one
            anomalously slow epoch otherwise means manually diffing rows.

        In this Ultralytics version, fitness is exactly mAP50-95 (see
        ultralytics.utils.metrics.Metric.fitness, weights [0, 0, 0, 1]),
        and that value is already logged verbatim as the results.csv column
        `metrics/mAP50-95(B)` -- so "which epoch is best.pt" is re-derived
        directly from the CSV itself rather than tracked as separate
        in-memory state. That makes this correct across resumed runs for
        free: it's recomputed from whatever rows actually exist in the
        file (old session + new session combined), not from state that
        would otherwise need to be reconstructed after a resume.

        Ties are broken toward the EARLIEST epoch reaching the maximum,
        matching BaseTrainer.validate()'s strict `best_fitness < fitness`
        comparison -- best.pt is only overwritten on a strict improvement,
        so a later epoch that merely ties an earlier best does NOT become
        the new best.pt.
        """
        self._annotate_results_csv(trainer.csv)

    @staticmethod
    def _annotate_results_csv(csv_path):
        fitness_col = "metrics/mAP50-95(B)"

        if not csv_path.exists():
            return
        with open(csv_path, "r", newline="") as f:
            rows = list(csv.reader(f))
        if len(rows) < 2:
            return  # header only (or empty) -- nothing to annotate yet

        header, data_rows = rows[0], rows[1:]
        if fitness_col not in header:
            return  # different task/metric set (e.g. classification/segmentation); nothing reliable to key off

        fitness_idx = header.index(fitness_col)
        time_idx = header.index("time") if "time" in header else None

        # Add each extra column only if not already present (keeps this
        # idempotent across repeated calls and safe if a resumed run's
        # results.csv already has them from a previous session).
        extra_cols = ["best_checkpoint", "best_fitness_so_far", "epoch_time_sec"]
        col_idx = {}
        for name in extra_cols:
            if name in header:
                col_idx[name] = header.index(name)
            else:
                header.append(name)
                col_idx[name] = len(header) - 1

        # Pass 1: find the single best row across the WHOLE history (old +
        # new rows combined), strict `>` so an exact tie keeps the earlier
        # epoch -- matching BaseTrainer.validate()'s own tie-breaking.
        best_row_idx, best_value = None, float("-inf")
        for i, row in enumerate(data_rows):
            try:
                val = float(row[fitness_idx])
            except (ValueError, IndexError):
                continue
            if val > best_value:
                best_value = val
                best_row_idx = i

        # Pass 2: write all three columns per row.
        running_max = float("-inf")
        prev_cum_time = 0.0
        for i, row in enumerate(data_rows):
            while len(row) <= max(col_idx.values()):
                row.append("")

            try:
                val = float(row[fitness_idx])
                running_max = max(running_max, val)
                row[col_idx["best_fitness_so_far"]] = f"{running_max:.6g}"
            except (ValueError, IndexError):
                pass

            row[col_idx["best_checkpoint"]] = "True" if i == best_row_idx else "False"

            if time_idx is not None:
                try:
                    cum_time = float(row[time_idx])
                    row[col_idx["epoch_time_sec"]] = f"{cum_time - prev_cum_time:.3f}"
                    prev_cum_time = cum_time
                except (ValueError, IndexError):
                    pass

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(data_rows)

    def get_model(self, cfg=None, weights=None, verbose=True):
        # Return the already channel-adapted model built by
        # YOLOBenchmarkPipeline rather than letting Ultralytics construct a
        # fresh one from `cfg` -- this is what carries over the surgically
        # modified first-conv and Detect-head layers from __main__ below.
        model = self.pipeline.model.model
        if weights and isinstance(weights, str) and Path(weights).exists():
            print(f"\n[Trainer] Restoring checkpoint from {weights}...")
            ckpt = torch.load(weights, map_location="cpu", weights_only=False)
            ckpt_state = ckpt["model"].state_dict() if hasattr(ckpt.get("model", None), "state_dict") else ckpt
            model.load_state_dict(ckpt_state, strict=False)
        model.float()
        return model

    # Plotting is disabled entirely: Ultralytics' default training/val
    # plots assume real RGB images, which would either error or render
    # meaningless output against raw voxel tensors -- and plotting has a
    # real time cost we don't want to pay every epoch on HPC.
    def plot_training_labels(self):
        pass

    def plot_metrics(self):
        pass

    def plot_training_samples(self, batch, ni):
        pass

    def plot_val_samples(self, batch, ni):
        pass

    def get_validator(self):
        validator = super().get_validator()
        validator.plot_val_samples = lambda *args, **kwargs: None
        validator.plot_predictions = lambda *args, **kwargs: None

        model_ref = self.model

        def patched_val_preprocess(batch):
            # Cache device/dtype lookups on the validator instance so this
            # isn't recomputed (a generator walk over all parameters) on
            # every single validation batch.
            if not hasattr(validator, "_cached_device"):
                validator._cached_device = next(model_ref.parameters()).device
            device = validator._cached_device
            model_dtype = next(model_ref.parameters()).dtype

            # NOTE: deliberately NOT the same as Ultralytics' default image
            # preprocessing, which divides by 255 -- our voxel values are
            # not 0-255 image data. Only a NaN/Inf guard is applied, to
            # match exactly what pipeline.py's pad_tensor_gpu produces.
            batch["img"] = batch["img"].to(device, non_blocking=True).to(model_dtype)
            batch["img"] = torch.nan_to_num(batch["img"], nan=0.0, posinf=1.0, neginf=-1.0)

            for k in ["batch_idx", "cls", "bboxes"]:
                if k in batch:
                    batch[k] = batch[k].to(device)
            return batch

        validator.preprocess = patched_val_preprocess
        return validator

    def final_eval(self):
        # AutoBackend.warmup() defaults to a 3-channel dummy input; without
        # this patch, final evaluation would warm up the backend with the
        # wrong channel count for our N-channel voxel input. Patched only
        # for the duration of this call, then restored, so it can't affect
        # any other AutoBackend usage elsewhere in the process.
        print("\nIntercepting AutoBackend.warmup to force custom channel dummy tensor...")
        original_warmup = AutoBackend.warmup
        runtime_channels = next(
            m for m in self.pipeline.model.model.modules() if isinstance(m, torch.nn.Conv2d)
        ).in_channels

        def patched_warmup(backend_self, imgsz=(1, 3, 1280, 1280), *args, **kwargs):
            new_imgsz = list(imgsz)
            if len(new_imgsz) >= 2:
                new_imgsz[1] = runtime_channels
            return original_warmup(backend_self, imgsz=tuple(new_imgsz), *args, **kwargs)

        AutoBackend.warmup = patched_warmup
        try:
            eval_model = self.ema.ema if hasattr(self, "ema") and self.ema else self.model
            self.metrics = self.validator(model=eval_model)
        finally:
            AutoBackend.warmup = original_warmup  # always restore, even if validation raises
        return self.metrics

    def build_dataset(self, img_path, mode="train", batch=None):
        # Ultralytics normally builds a dataset from `img_path` here; we
        # ignore it entirely and hand back our pre-built event datasets,
        # since our data doesn't live as a directory of image files.
        return self.val_dataset if mode == "val" else self.train_dataset

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        dataset = self.build_dataset(dataset_path, mode=mode, batch=batch_size)

        sampler = None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            sampler = DistributedSampler(dataset, shuffle=(mode == "train"))

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(mode == "train" and sampler is None),
            sampler=sampler,
            num_workers=self.args.workers,
            collate_fn=event_collate,
            # pin_memory=False is deliberate, not an oversight: pinned
            # memory can't be swapped, and with multiple DataLoader workers
            # each holding pinned batches on a memory-constrained shared HPC
            # node, that non-swappable memory can itself become an OOM risk
            # -- consistent with this dataset's whole "avoid memmap RSS
            # bloat" design philosophy. If you have headroom and want the
            # (usually modest) faster host->GPU transfer, pin_memory=True
            # is worth trying, but treat it as a deliberate trade-off, not
            # a free win, on shared allocations.
            pin_memory=False,
            prefetch_factor=2 if self.args.workers > 0 else None,
            persistent_workers=True if self.args.workers > 0 else False,
            drop_last=(mode == "train"),
        )

    def preprocess_batch(self, batch):
        if not hasattr(self, "_cached_device"):
            self._cached_device = next(self.model.parameters()).device
        device = self._cached_device

        model_dtype = next(self.model.parameters()).dtype
        batch["img"] = batch["img"].to(device, non_blocking=True).to(model_dtype)
        batch["img"] = torch.nan_to_num(batch["img"], nan=0.0, posinf=1.0, neginf=-1.0)

        for k in ["batch_idx", "cls", "bboxes"]:
            if k in batch:
                batch[k] = batch[k].to(device)
        return batch


# =========================================================================== #
# Execution Block
# =========================================================================== #
if __name__ == "__main__":
    RAW_FILES = [
        RAW_DATA_DIR / "data_1.raw",
        RAW_DATA_DIR / "data_2.raw",
        RAW_DATA_DIR / "data_3.raw",
        RAW_DATA_DIR / "data_4.raw",
        RAW_DATA_DIR / "data_5.raw",
    ]
    BBOX_FILES = [
        LABEL_DATA_DIR / "label_1.npy",
        LABEL_DATA_DIR / "label_2.npy",
        LABEL_DATA_DIR / "label_3.npy",
        LABEL_DATA_DIR / "label_4.npy",
        LABEL_DATA_DIR / "label_5.npy",
    ]
    NUM_CLASSES = 3
    CHANNELS = 3
    MODEL_VARIANT = "yolo11s.pt"
    GLOBAL_TARGET_EPOCHS = 100
    NATIVE_DELTA_T = 33333

    # --- GPU guardrail: refuse to silently fall back to CPU training ---
    if not torch.cuda.is_available():
        raise RuntimeError(
            "🚨 CRITICAL ERROR: No GPU detected! CPU fallback is disabled to prevent "
            "accidentally running a multi-day training job at CPU speed."
        )

    # Filter out integrated/APU GPUs (e.g. a Ryzen CPU's built-in graphics)
    # so multi-GPU scaling only targets real discrete accelerators.
    real_gpus = []
    for i in range(torch.cuda.device_count()):
        dev_name = torch.cuda.get_device_name(i).lower()
        if "ryzen" not in dev_name and "processor" not in dev_name:
            real_gpus.append(i)

    if len(real_gpus) > 1:
        # HPC multi-GPU mode.
        #
        # IMPORTANT: Ultralytics' BaseTrainer.train() auto-spawns one
        # subprocess per GPU by generating a bootstrap script that calls
        # `EventYOLOTrainer(cfg=cfg, overrides=overrides)` -- this does NOT
        # match this trainer's __init__ signature (which requires pipeline/
        # train_dataset/val_dataset, and has no `cfg` param), and since
        # EventYOLOTrainer is defined in this __main__ script, the bootstrap
        # process can't even import it. That auto-spawn path WILL crash.
        #
        # The supported way to actually get multi-GPU DDP training here is
        # to pre-launch this script yourself with torchrun, e.g.:
        #     torchrun --nproc_per_node=4 train_test.py
        # torchrun sets LOCAL_RANK before this script even starts, and
        # Ultralytics' BaseTrainer.train() specifically skips its own
        # auto-spawn logic whenever LOCAL_RANK is already present in the
        # environment -- it goes straight to _do_train() using the trainer
        # instance this script already constructed correctly, once per rank.
        if "LOCAL_RANK" not in os.environ:
            raise RuntimeError(
                f"Detected {len(real_gpus)} GPUs, but this script was launched directly "
                f"(`python {Path(__file__).name}`) rather than via torchrun. Ultralytics' "
                f"built-in multi-GPU auto-launch is NOT compatible with this custom "
                f"trainer's constructor and will crash if you proceed this way.\n\n"
                f"Relaunch with:\n"
                f"    torchrun --nproc_per_node={len(real_gpus)} {Path(__file__).name}\n"
            )
        target_device = real_gpus
        gpu_count = len(real_gpus)
        print(f"HPC Multi-GPU Environment Detected! Dynamic scaling across GPUs: {target_device}")
    else:
        # Single discrete GPU (e.g. local workstation).
        target_device = 0
        gpu_count = 1
        print(f"Single GPU Environment Detected: {torch.cuda.get_device_name(0)}")

    # Build the pipeline (loads MODEL_VARIANT, adapts the first conv layer
    # to CHANNELS input channels -- see YOLOBenchmarkPipeline in pipeline.py).
    pipeline = YOLOBenchmarkPipeline(model_variant=MODEL_VARIANT, input_channels=CHANNELS)
    pipeline.model.args["pretrained"] = False

    # Sanity-check that the channel-adaptation surgery in
    # YOLOBenchmarkPipeline actually took effect before spending any time
    # building datasets or starting training.
    first_conv = next(m for m in pipeline.model.model.modules() if isinstance(m, torch.nn.Conv2d))
    if first_conv.in_channels != CHANNELS:
        raise RuntimeError("Input layer surgery verification failed.")

    # Locate the Detect head so its output can be resized to NUM_CLASSES
    # (the loaded checkpoint's head was built for whatever class count it
    # was originally trained with -- typically COCO's 80).
    detect_module = None
    for m in pipeline.model.model.modules():
        if type(m).__name__ == "Detect":
            detect_module = m
            break

    if detect_module is not None:
        print(f"\n[Surgical Fix] Found Detect head with nc={detect_module.nc}. Morphing layers to nc={NUM_CLASSES}...")
        detect_module.nc = NUM_CLASSES
        for i, seq in enumerate(detect_module.cv3):
            if isinstance(seq[-1], nn.Conv2d):
                in_features = seq[-1].in_channels
                new_conv = nn.Conv2d(in_features, NUM_CLASSES, kernel_size=1, stride=1, padding=0)
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="linear")
                # Bias initialized strongly negative (not zero) so the
                # freshly-reinitialized head starts by predicting low
                # confidence everywhere -- the standard RetinaNet-style
                # "prior probability" trick to avoid an initial flood of
                # false-positive gradients overwhelming early training.
                nn.init.constant_(new_conv.bias, -4.6)
                seq[-1] = new_conv
                print(f"  -> Reconstructed final branch layer cv3[{i}]: Conv2d({in_features} -> {NUM_CLASSES})")

    try:
        train_datasets = []
        val_datasets = []
        added_val_files = set()

        # Build a matched train/val EventTrainingDataset pair per raw file,
        # sharing one annotation-index parse per raw file (built once by
        # the "train" instance, reused by "val") rather than re-parsing the
        # same annotation .npy twice.
        for r_file, b_file in zip(RAW_FILES, BBOX_FILES):
            if not r_file.exists() or not b_file.exists():
                print(f"Skipping missing sequence target pairs: {r_file.name}")
                continue

            train_ds = EventTrainingDataset(
                raw_path=r_file,
                bbox_npy_path=b_file,
                device=pipeline.device,
                num_bins=CHANNELS,
                delta_t=NATIVE_DELTA_T,
                mode="train",
                num_classes=NUM_CLASSES,
            )
            train_datasets.append(train_ds)

            if r_file not in added_val_files:
                val_ds = EventTrainingDataset(
                    raw_path=r_file,
                    bbox_npy_path=b_file,
                    device=pipeline.device,
                    num_bins=CHANNELS,
                    delta_t=NATIVE_DELTA_T,
                    mode="val",
                    prebuilt_annotation_index=train_ds.annotation_index,
                    num_classes=NUM_CLASSES,
                )
                val_datasets.append(val_ds)
                added_val_files.add(r_file)

        train_dataset = ConcatDataset(train_datasets)
        val_dataset = ConcatDataset(val_datasets)

        print(f"\nTotal aggregated train frames: {len(train_dataset)}")
        print(f"Total aggregated val frames:   {len(val_dataset)}")
    except Exception as e:
        print(f"Dataset build failed: {e}")
        sys.exit(1)

    temp_yaml_path = None
    try:
        # Ultralytics' DetectionTrainer expects a YAML data config even
        # though we're supplying datasets directly via build_dataset() --
        # the paths inside are unused placeholders (any writable temp dir),
        # only `nc`/`names`/`ch` are actually consulted.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            anchor = str(pathlib.Path(f.name).parent)
            yaml.dump({
                "path": anchor,
                "train": anchor,
                "val": anchor,
                "nc": NUM_CLASSES,
                "names": ["Pedestrian", "Vehicle", "Micro-mobility"],
                "ch": CHANNELS,
            }, f)
            temp_yaml_path = f.name

        PROJECT_DIR = BASE_DIR / "runs" / "detect" / "Event_YOLO"
        checkpoint = PROJECT_DIR / "Run" / "weights" / "last.pt"

        if checkpoint.exists():
            selected_model = str(checkpoint)
            is_resuming = True
            print(f"Checkpoint found — resuming natively from {checkpoint}.")
        else:
            selected_model = MODEL_VARIANT
            is_resuming = False

        training_args = dict(
            model=selected_model,
            data=temp_yaml_path,
            epochs=GLOBAL_TARGET_EPOCHS,
            batch=10 * gpu_count,       # scales total batch size with GPU count
            imgsz=1280,
            rect=False,
            workers=4 * gpu_count,      # scales dataloader worker processes with GPU count
            device=target_device,
            project=str(PROJECT_DIR),
            name="Run",
            plots=False,
            resume=is_resuming,
            pretrained=False,
            amp=True,
            save=True,
            exist_ok=True,
            patience=15,
            # Image-domain augmentations disabled: mosaic/HSV jitter operate
            # on RGB pixel semantics that don't apply to voxel-grid
            # temporal-bin channels. See conversation notes on event-domain
            # alternatives (flip, event dropout, time-window jitter) if you
            # want augmentation without misapplying image-space transforms.
            mosaic=0.0,
            close_mosaic=0,
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.0,

            # Optimizer and LR schedule.
            optimizer="AdamW",
            lr0=0.0005,
            lrf=0.01,
            cos_lr=True,
            warmup_epochs=3.0,
            weight_decay=0.0005,
        )

        trainer = EventYOLOTrainer(
            pipeline=pipeline,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            overrides=training_args,
        )

        # Ultralytics' BaseTrainer.__init__ can silently normalize/override
        # some override values internally; re-applying them directly onto
        # trainer.args after construction guarantees what we asked for is
        # actually what gets used.
        for key, val in training_args.items():
            setattr(trainer.args, key, val)

        print("Starting training...")
        trainer.train()
    finally:
        if temp_yaml_path and os.path.exists(temp_yaml_path):
            os.remove(temp_yaml_path)