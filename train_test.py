import os
import sys
import gc
import hashlib
import tempfile
import pathlib
import yaml
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch.utils.data.distributed import DistributedSampler
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.autobackend import AutoBackend
import ultralytics.utils.checks

# Silence X11/Qt display errors in headless container
os.environ["MPLBACKEND"]      = "Agg"
os.environ["DISPLAY"]         = ""
os.environ["QT_QPA_PLATFORM"] = "offscreen"

# Reuse all classes from your benchmark pipeline
from pipeline import EventDataLoader, PyTorchGPUVoxelGenerator, YOLOBenchmarkPipeline

# Paths to data inside the container
RAW_DATA_DIR   = Path("/usr/src/app/data/raw_data")
LABEL_DATA_DIR = Path("/usr/src/app/data/label_data")


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------

class EventTrainingDataset(Dataset):
    """
    On-disk memory-mapped Dataset.
    """
    def __init__(self, raw_path, bbox_npy_path, device,
                 num_bins=5, delta_t=33333, mode="train",
                 split_ratio=0.8, prebuilt_annotation_index=None):
        # Convert Path objects to str immediately — pathlib.Path + string raises TypeError
        self.raw_path      = str(raw_path)
        self.bbox_npy_path = str(bbox_npy_path)
        self.delta_t   = delta_t
        self.num_bins  = num_bins
        self.mode      = mode
        self.device    = device

        # Cache file names — config hash prevents stale reads after parameter changes
        config_hash     = hashlib.md5(f"bins{num_bins}_dt{delta_t}".encode()).hexdigest()[:8]
        self.cache_path = self.raw_path + f".voxel_cache_{config_hash}.bin"
        self.shape_path = self.cache_path + ".shape.npy"
        self.map_path   = self.cache_path + ".frame_map.npy"

        # Pull sensor resolution, then immediately release the file handle
        init_stream = EventDataLoader(input_path=self.raw_path, delta_t=delta_t)
        self.height, self.width = init_stream.height, init_stream.width
        del init_stream
        gc.collect()

        # GPU voxel generator — reuses the same GPU-accelerated class from pipeline.py
        self.generator = PyTorchGPUVoxelGenerator(self.height, self.width, device)

        # Stride-32 padded dimensions for YOLO compatibility
        self.pad_h = ((self.height + 31) // 32) * 32
        self.pad_w = ((self.width  + 31) // 32) * 32

        # -------------------------------------------------------------------
        # Annotation indexing
        # -------------------------------------------------------------------
        if prebuilt_annotation_index is not None:
            self.annotation_index  = prebuilt_annotation_index
            total_annotated_frames = (
                int(max(self.annotation_index.keys()) + 1)
                if self.annotation_index else 0
            )
        else:
            if not os.path.exists(self.bbox_npy_path):
                raise FileNotFoundError(f"Annotation file not found: '{self.bbox_npy_path}'")
            print("Indexing structured annotations...")
            
            # Load the 1D structured numpy array
            structured_anns = np.load(self.bbox_npy_path, allow_pickle=True)

            # Extract the timestamp column by name to calculate frame indices
            t_col = structured_anns['t'].astype(np.uint32)
            frame_indices = (t_col // delta_t).astype(np.int32)

            # Re-map fields into a clean, uniform 2D float32 matrix
            raw_annotations = np.column_stack([
                frame_indices,
                structured_anns['t'].astype(np.float32),
                structured_anns['x'].astype(np.float32),
                structured_anns['y'].astype(np.float32),
                structured_anns['w'].astype(np.float32),
                structured_anns['h'].astype(np.float32),
                structured_anns['class_id'].astype(np.float32),
                structured_anns['track_id'].astype(np.float32),
                structured_anns['class_confidence'].astype(np.float32)
            ])

            print("Timestamp to frame_idx sample (first 5 rows):")
            for i in range(min(5, len(raw_annotations))):
                print(f"  t={raw_annotations[i,1]:.0f}us  ->  frame {int(raw_annotations[i,0])}")

            # O(N log N) vectorized group-by-frame
            order        = np.argsort(raw_annotations[:, 0])
            sorted_anns  = raw_annotations[order]
            keys, starts = np.unique(sorted_anns[:, 0].astype(np.int32), return_index=True)
            groups       = np.split(sorted_anns, starts[1:])

            self.annotation_index  = {int(k): g for k, g in zip(keys, groups)}
            total_annotated_frames = int(keys.max() + 1) if len(keys) > 0 else 0

        # -------------------------------------------------------------------
        # Build on-disk voxel cache if missing
        # -------------------------------------------------------------------
        cache_missing = (
            not os.path.exists(self.cache_path) or
            not os.path.exists(self.shape_path) or
            not os.path.exists(self.map_path)
        )
        if cache_missing:
            print(f"Cache [{config_hash}] not found — building (two-pass, memory-safe)...")
            self._build_cache(self.raw_path, delta_t, total_annotated_frames)

        # -------------------------------------------------------------------
        # Load metadata and define train / val index split
        # -------------------------------------------------------------------
        saved_shape          = tuple(int(x) for x in np.load(self.shape_path))
        self._saved_shape    = saved_shape
        total_cached_frames  = saved_shape[0]
        self.frame_index_map = np.load(self.map_path)

        split_idx    = int(total_cached_frames * split_ratio)
        self.indices = (
            np.arange(0, split_idx)
            if self.mode == "train"
            else np.arange(split_idx, total_cached_frames)
        )
        print(f"Dataset [{self.mode}] ready — {len(self.indices)} frames "
              f"(native {self.width}x{self.height} -> padded {self.pad_w}x{self.pad_h})")

    def _build_cache(self, raw_path, delta_t, total_annotated_frames):
        print("Pass 1/2: counting valid annotated frames...")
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

        mmap_array      = np.memmap(self.cache_path, dtype='float32', mode='w+', shape=shape)
        frame_index_map = []

        print(f"Pass 2/2: writing {frame_count} voxel frames to disk...")
        write_stream = EventDataLoader(input_path=raw_path, delta_t=delta_t)
        write_idx    = 0
        try:
            for frame_idx, event_slice in enumerate(write_stream):
                if frame_idx >= total_annotated_frames:
                    break
                if len(event_slice) == 0 or int(frame_idx) not in self.annotation_index:
                    continue

                voxel_tensor, _ = self.generator.to_voxel_grid_gpu(
                    event_slice, num_bins=self.num_bins
                )
                mmap_array[write_idx] = voxel_tensor.cpu().numpy()
                frame_index_map.append(frame_idx)
                write_idx += 1

                if write_idx % 500 == 0:
                    print(f"  Written {write_idx}/{frame_count}...")
        finally:
            del write_stream
            gc.collect()

        mmap_array.flush()
        del mmap_array
        np.save(self.map_path, np.array(frame_index_map, dtype=np.int32))
        print("Cache build complete.")

    def __len__(self):
        return len(self.indices)

    def __del__(self):
        if hasattr(self, 'mmap_voxels'):
            if hasattr(self.mmap_voxels, '_mmap'):
                self.mmap_voxels._mmap.close()
            del self.mmap_voxels
    
    def __getitem__(self, idx):
        try:
            if not hasattr(self, 'mmap_voxels'):
                self.mmap_voxels = np.memmap(
                    self.cache_path, dtype='float32', mode='r', shape=self._saved_shape
                )

            absolute_idx       = self.indices[idx]
            original_frame_idx = int(self.frame_index_map[absolute_idx])

            voxel_np = self.mmap_voxels[absolute_idx]
            c, h, w  = voxel_np.shape

            if h != self.pad_h or w != self.pad_w:
                padded = np.zeros((c, self.pad_h, self.pad_w), dtype=np.float32)
                padded[:, :h, :w] = voxel_np
                # Use torch.from_numpy directly on the new array (it is already a fresh copy)
                img_tensor = torch.from_numpy(padded)
            else:
                # If no padding is needed, clone it natively as a PyTorch tensor 
                # instead of running a heavy numpy physical copy pass
                img_tensor = torch.from_numpy(voxel_np).clone()

            frame_bboxes = self.annotation_index.get(original_frame_idx, np.zeros((0, 9)))
            num_boxes    = len(frame_bboxes)

            labels_tensor = torch.zeros((num_boxes, 5), dtype=torch.float32)
            if num_boxes > 0:
                assert np.all(
                    frame_bboxes[:, 6] == frame_bboxes[:, 6].astype(np.int32)
                ), f"Non-integer class_id in frame {original_frame_idx}"

                x_min = frame_bboxes[:, 2].astype(np.float32)
                y_min = frame_bboxes[:, 3].astype(np.float32)
                w_abs = frame_bboxes[:, 4].astype(np.float32)
                h_abs = frame_bboxes[:, 5].astype(np.float32)

                labels_tensor[:, 0] = torch.from_numpy(frame_bboxes[:, 6].astype(np.float32))
                labels_tensor[:, 1] = torch.from_numpy((x_min + w_abs / 2.0) / self.pad_w)
                labels_tensor[:, 2] = torch.from_numpy((y_min + h_abs / 2.0) / self.pad_h)
                labels_tensor[:, 3] = torch.from_numpy(w_abs / self.pad_w)
                labels_tensor[:, 4] = torch.from_numpy(h_abs / self.pad_h)

            return {
                "img":    img_tensor.float(),
                "cls":    labels_tensor[:, 0].float(),
                "bboxes": labels_tensor[:, 1:5].float(),
                "ori_shape": (self.height, self.width),
                "resized_shape": (self.pad_h, self.pad_w),
                "ratio_pad": ((1.0, 1.0), (0.0, 0.0)),
                "im_file": f"frame_{idx}.bin"
            }
        except Exception as e:
            print(f"Error at index {idx}: {e}")
            return None


# ---------------------------------------------------------------------------
# COLLATE
# ---------------------------------------------------------------------------

def event_collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    img_list = [sample["img"] for sample in batch]
    batch_idx_list = []
    cls_list = []
    bboxes_list = []
    ori_shape_list = [sample["ori_shape"] for sample in batch]
    resized_shape_list = [sample["resized_shape"] for sample in batch]
    ratio_pad_list = [sample["ratio_pad"] for sample in batch]
    im_file_list = [sample["im_file"] for sample in batch]

    # FIX: Loop explicitly through the absolute index position of every item in the batch
    for i in range(len(batch)):
        sample = batch[i]
        if sample["cls"].numel() > 0:
            # Safely bind the annotation to its exact stacked image index position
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
        "im_file": im_file_list
    }


# ---------------------------------------------------------------------------
# TRAINER
# ---------------------------------------------------------------------------

class EventYOLOTrainer(DetectionTrainer):
    def __init__(self, pipeline, train_dataset, val_dataset, overrides=None):
        self.pipeline      = pipeline
        self.train_dataset = train_dataset
        self.val_dataset   = val_dataset
        super().__init__(overrides=overrides)
        
        # REGISTER THE AUTO-WARNING CALLBACK HERE
        self.add_callback("on_train_batch_end", self.check_loss_sanity)

    def check_loss_sanity(self, trainer):
        """
        Runs at the end of every single batch. Inspects losses for NaNs or explosions.
        """
        if hasattr(trainer, 'loss_items') and trainer.loss_items is not None:
            # trainer.loss_items is an array/list of [box_loss, cls_loss, dfl_loss]
            loss_vals = [float(x) for x in trainer.loss_items]
            
            # 1. CRITICAL: Check for NaN or Infinity
            if any(np.isnan(x) or np.isinf(x) for x in loss_vals):
                print("\n" + "🚨" * 30)
                print("🚨 CRITICAL METRIC ALERT: NaN OR INF DETECTED IN LOSS REGISTERS!")
                print(f"🚨 Raw Loss Array: Box={loss_vals[0]:.4f} | Cls={loss_vals[1]:.4f} | Dfl={loss_vals[2]:.4f}")
                print("🚨 Gradients have collapsed. Terminating process to save GPU compute credits.")
                print("🚨" * 30 + "\n")
                
                # Gracefully flush out data streams and kill the script before wasting time
                sys.exit(1)
                
            # 2. WARNING: Check for Loss Explosion (Unusual sudden spike > 25.0)
            elif any(x > 25.0 for x in loss_vals):
                print("\n" + "⚠️" * 30)
                print("⚠️  TRAINING WARNING: LOSS EXPLOSION DETECTED!")
                print(f"⚠️  Current Spiking Values: Box={loss_vals[0]:.2f} | Cls={loss_vals[1]:.2f} | Dfl={loss_vals[2]:.2f}")
                print("⚠️  Your pre-normalized custom 5-channel voxel data ranges might be scaling too aggressively.")
                print("⚠️  " + "⚠️" * 28 + "\n")

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.pipeline.model.model
        if weights and isinstance(weights, str) and Path(weights).exists():
            if not weights.endswith(self.pipeline.model_variant):
                print(f"\n[Trainer] Restoring learned weights from {weights}...")
                ckpt = torch.load(weights, map_location=model.device)
                model_state = ckpt['model'].state_dict() if 'model' in ckpt else ckpt
                model.load_state_dict(model_state, strict=True)
                print("[Trainer] Checkpoint weights successfully injected into 5-channel model.")
        return model
    
    def plot_training_labels(self): pass
    def plot_metrics(self): pass
    def plot_training_samples(self, batch, ni): pass
    def plot_val_samples(self, batch, ni): pass

    def get_validator(self):
        validator = super().get_validator()
        validator.plot_val_samples = lambda *args, **kwargs: None
        validator.plot_predictions = lambda *args, **kwargs: None
        
        # FIX: Dynamically match the model's exact precision state (FP16 or FP32)
        def patched_val_preprocess(batch):
            if not hasattr(validator, '_cached_device'):
                validator._cached_device = next(validator.model.parameters()).device
            device = validator._cached_device
            
            # Query the model's parameters directly to see if it was cast to half-precision
            model_dtype = next(validator.model.parameters()).dtype
            
            batch["img"] = batch["img"].to(device, non_blocking=True).to(model_dtype)
            for k in ["batch_idx", "cls", "bboxes"]:
                if k in batch:
                    batch[k] = batch[k].to(device)
            return batch

        validator.preprocess = patched_val_preprocess
        return validator

    def final_eval(self):
        print("\nIntercepting AutoBackend.warmup to force 5-channel dummy tensor...")
        original_warmup = AutoBackend.warmup

        def patched_warmup(backend_self, imgsz=(1, 3, 1280, 1280), *args, **kwargs):
            new_imgsz = list(imgsz)
            if len(new_imgsz) >= 2:
                new_imgsz[1] = 5 
            return original_warmup(backend_self, imgsz=tuple(new_imgsz), *args, **kwargs)

        AutoBackend.warmup = patched_warmup

        try:
            eval_model = self.ema.ema if hasattr(self, 'ema') and self.ema else self.model
            print("[Trainer] Running validation on EMA weights for maximum precision.")
            self.metrics = self.validator(model=eval_model)
        finally:
            AutoBackend.warmup = original_warmup

        return self.metrics

    def build_dataset(self, img_path, mode="train", batch=None):
        return self.val_dataset if mode == "val" else self.train_dataset

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        dataset = self.build_dataset(dataset_path, mode=mode, batch=batch_size)
        
        sampler = None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            sampler = DistributedSampler(dataset, shuffle=(mode == "train"))

        pin_memory = (self.pipeline.device.type != 'cpu')

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(mode == "train" and sampler is None),
            sampler=sampler,
            num_workers=self.args.workers,
            collate_fn=event_collate,
            pin_memory=pin_memory,
            # SAFETIES APPLIED BELOW TO PREVENT DEADLOCK:
            prefetch_factor=2 if self.args.workers > 0 else None, # Dropped from 4 to 2 to save shared memory
            persistent_workers=True if self.args.workers > 0 else False
        )

    def preprocess_batch(self, batch):
        if not hasattr(self, '_cached_device'):
            self._cached_device = next(self.model.parameters()).device
        device = self._cached_device

        # Keep non_blocking on the huge images tensor
        batch["img"] = batch["img"].to(device, non_blocking=True).float()
        
        # Remove non_blocking from labels to guarantee CPU-GPU synchronization safety
        for k in ["batch_idx", "cls", "bboxes"]:
            if k in batch:
                batch[k] = batch[k].to(device) 
        return batch


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ultralytics.utils.checks.check_amp = lambda model: True
    
    import ultralytics.utils.ops
    def custom_scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=None, padding=True):
        """
        Since we use asymmetric top-left padding with NO aspect-ratio scaling (gain=1.0),
        the coordinates are already in the correct position. We just clip them to the 
        original sensor boundaries to prevent out-of-bounds artifact errors.
        """
        boxes[..., [0, 2]] = boxes[..., [0, 2]].clamp(0, img0_shape[1])  # Clip Width
        boxes[..., [1, 3]] = boxes[..., [1, 3]].clamp(0, img0_shape[0])  # Clip Height
        return boxes
        
    ultralytics.utils.ops.scale_boxes = custom_scale_boxes
    
    RAW_FILES  = [
        RAW_DATA_DIR   / "data_1.raw",
        RAW_DATA_DIR   / "data_2.raw",
        RAW_DATA_DIR   / "data_2.raw",   # oversample x2
        RAW_DATA_DIR   / "data_2.raw",   # oversample x3
        RAW_DATA_DIR   / "data_3.raw",
        RAW_DATA_DIR   / "data_4.raw",
        RAW_DATA_DIR   / "data_5.raw",
    ]
    BBOX_FILES = [
        LABEL_DATA_DIR / "label_1.npy",
        LABEL_DATA_DIR / "label_2.npy",
        LABEL_DATA_DIR / "label_2.npy",  # oversample x2
        LABEL_DATA_DIR / "label_2.npy",  # oversample x3
        LABEL_DATA_DIR / "label_3.npy",
        LABEL_DATA_DIR / "label_4.npy",
        LABEL_DATA_DIR / "label_5.npy",
    ]
    NUM_CLASSES          = 3   
    CHANNELS             = 5   
    MODEL_VARIANT        = "yolo11l.pt"  
    GLOBAL_TARGET_EPOCHS = 5 
    NATIVE_DELTA_T       = 33333  # FIX: Synced perfectly to native 30Hz e-trams tracking index

    pipeline = YOLOBenchmarkPipeline(
        model_variant=MODEL_VARIANT,
        input_channels=CHANNELS
    )
    
    pipeline.model.args['pretrained'] = False
    
    first_conv = next(
        m for m in pipeline.model.model.modules()
        if isinstance(m, torch.nn.Conv2d)
    )
    if first_conv.in_channels != CHANNELS:
        raise RuntimeError(
            f"Layer surgery failed — Conv2d has {first_conv.in_channels} channels, expected {CHANNELS}."
        )
    print(f"Conv2d patch verified: {first_conv.in_channels} input channels.\n")

    # Build datasets with custom duplication check to prevent oversampling validation data
    try:
        train_datasets = []
        val_datasets   = []
        added_val_files = set() # Track already assigned validation configurations

        for raw_path, bbox_path in zip(RAW_FILES, BBOX_FILES):
            train_ds = EventTrainingDataset(
                raw_path=raw_path,
                bbox_npy_path=bbox_path,
                device=pipeline.device,
                num_bins=CHANNELS,
                delta_t=NATIVE_DELTA_T,
                mode="train",
            )
            train_datasets.append(train_ds)

            if raw_path not in added_val_files:
                val_ds = EventTrainingDataset(
                    raw_path=raw_path,
                    bbox_npy_path=bbox_path,
                    device=pipeline.device,
                    num_bins=CHANNELS,
                    delta_t=NATIVE_DELTA_T,
                    mode="val",
                    prebuilt_annotation_index=train_ds.annotation_index,
                )
                val_datasets.append(val_ds)
                added_val_files.add(raw_path)

        train_dataset = ConcatDataset(train_datasets)
        val_dataset   = ConcatDataset(val_datasets)

        print(f"\nTotal train frames: {len(train_dataset)}")
        print(f"Total val frames:   {len(val_dataset)}")

    except Exception as e:
        print(f"Dataset build failed: {e}")
        sys.exit(1)

    _ref_ds = train_datasets[0]
    print("\nRunning dry-run shape verification...")
    test_loader = DataLoader(train_dataset, batch_size=2, collate_fn=event_collate)
    test_batch  = next(iter(test_loader))
    b, c, h, w  = test_batch['img'].shape
    print(f"Batch shape: [{b}, {c}, {h}, {w}] (expected [{2}, {CHANNELS}, {_ref_ds.pad_h}, {_ref_ds.pad_w}])")

    assert c == CHANNELS,          f"Channel mismatch:  got {c}, expected {CHANNELS}"
    assert h == _ref_ds.pad_h,     f"Height mismatch:   got {h}, expected {_ref_ds.pad_h}"
    assert w == _ref_ds.pad_w,     f"Width mismatch:    got {w}, expected {_ref_ds.pad_w}"
    print("Dry-run passed.\n")

    temp_yaml_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            anchor = str(pathlib.Path(f.name).parent)
            yaml.dump({
                'path':  anchor,
                'train': anchor,
                'val':   anchor,
                'nc':    NUM_CLASSES,
                'names': ['Pedestrian', 'Vehicle', 'Micro-mobility'],
                'ch':    CHANNELS,
            }, f)
            temp_yaml_path = f.name

        if pipeline.device.type == 'cpu':
            target_device = 'cpu'
        else:
            target_device = pipeline.device.index if pipeline.device.index is not None else 0

        PROJECT_DIR = Path("/usr/src/app/runs/detect/Event_YOLO")
        checkpoint  = PROJECT_DIR / "Run/weights/last.pt"
        
        if checkpoint.exists():
            ckpt           = torch.load(checkpoint, map_location='cpu', weights_only=False)
            done           = ckpt.get('epoch', -1) + 1
            remaining      = max(1, GLOBAL_TARGET_EPOCHS - done)
            selected_model = str(checkpoint)
            del ckpt
            print(f"Checkpoint found — {done} epochs completed, {remaining} remaining.")
        else:
            remaining      = GLOBAL_TARGET_EPOCHS
            selected_model = MODEL_VARIANT
            print(f"No checkpoint — starting fresh ({remaining} epochs).")

        training_args = dict(
            model        = selected_model,
            data         = temp_yaml_path,
            epochs       = remaining,
            batch        = 4,    
            imgsz        = 1280,
            rect         = False,  
            workers      = 6,
            device       = target_device,
            project      = str(PROJECT_DIR),  
            name         = "Run",
            plots        = False,
            resume       = False,             
            pretrained   = False,
            amp          = True,
            save         = True,
            exist_ok     = True,
            patience     = 15,    # FIX 6: Reduces computational overhead if optimization plateaus
            mosaic       = 0.0,   # FIX 5: Disable destructive visual spatial mixings
            close_mosaic = 0,     # FIX 5: Keeps spatial mosaic off completely
            hsv_h        = 0.0,   # FIX 5: Turn off standard camera lens augmentations
            hsv_s        = 0.0,   
            hsv_v        = 0.0,   
        )

        print("Initializing EventYOLOTrainer...")
        trainer = EventYOLOTrainer(
            pipeline      = pipeline,
            train_dataset = train_dataset,
            val_dataset   = val_dataset,
            overrides     = training_args,
        )
        
        print("Starting training...")
        trainer.train()
    finally:
        if temp_yaml_path and os.path.exists(temp_yaml_path):
            os.remove(temp_yaml_path)