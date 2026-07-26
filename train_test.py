import os
import sys
import gc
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
import ultralytics.utils.checks

# Suppress GUI display errors in headless HPC / Container environments
os.environ["MPLBACKEND"]      = "Agg"
os.environ["DISPLAY"]         = ""
os.environ["QT_QPA_PLATFORM"] = "offscreen"

# Import custom event data loading and voxel generation components from pipeline
from benchmark_pipeline import EventDataLoader, PyTorchGPUVoxelGenerator, YOLOBenchmarkPipeline

# Dynamic Base Directory Detection (Compatible with both Docker/Local and HPC job paths)
BASE_DIR       = Path(__file__).resolve().parent
RAW_DATA_DIR   = BASE_DIR / "data" / "raw_data"
LABEL_DATA_DIR = BASE_DIR / "data" / "label_data"


# ===========================================================================
# Dataset Definition
# ===========================================================================

class EventTrainingDataset(Dataset):
    """
    Direct File I/O Dataset for Event Voxel Streams.
    Bypasses memory mapping and RAM bloat to prevent OOM errors in container/HPC environments.
    """
    def __init__(self, raw_path, bbox_npy_path, device,
                 num_bins=3, delta_t=33333, mode="train", 
                 split_ratio=0.8, prebuilt_annotation_index=None):
        self.raw_path      = str(raw_path)
        self.bbox_npy_path = str(bbox_npy_path)
        self.delta_t   = delta_t
        self.num_bins  = num_bins
        self.mode      = mode
        self.device    = device

        config_hash     = hashlib.md5(f"bins{num_bins}_dt{delta_t}".encode()).hexdigest()[:8]
        self.cache_path = self.raw_path + f".voxel_cache_{config_hash}.bin"
        self.shape_path = self.cache_path + ".shape.npy"
        self.map_path   = self.cache_path + ".frame_map.npy"

        init_stream = EventDataLoader(input_path=self.raw_path, delta_t=delta_t)
        self.height, self.width = init_stream.height, init_stream.width
        del init_stream
        gc.collect()

        self.generator = PyTorchGPUVoxelGenerator(self.height, self.width, device)

        self.pad_h = 1280
        self.pad_w = 1280

        # Mapping bounding box annotations to voxel frame index offsets
        if prebuilt_annotation_index is not None:
            self.annotation_index  = prebuilt_annotation_index
            total_annotated_frames = (
                int(max(self.annotation_index.keys()) + 1)
                if self.annotation_index else 0
            )
        else:
            if not os.path.exists(self.bbox_npy_path):
                raise FileNotFoundError(f"Annotation file not found: '{self.bbox_npy_path}'")
            print(f"Indexing structured annotations for {Path(self.bbox_npy_path).name}...")
            
            structured_anns = np.load(self.bbox_npy_path, allow_pickle=True)
            t_col = structured_anns['t'].astype(np.int64)
            frame_indices = (t_col // delta_t).astype(np.int32)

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

            order        = np.argsort(raw_annotations[:, 0])
            sorted_anns  = raw_annotations[order]
            keys, starts = np.unique(sorted_anns[:, 0].astype(np.int32), return_index=True)
            groups       = np.split(sorted_anns, starts[1:])

            self.annotation_index  = {int(k): g for k, g in zip(keys, groups)}
            total_annotated_frames = int(keys.max() + 1) if len(keys) > 0 else 0

        # Verify on-disk cache files and trigger generation if missing
        cache_missing = (
            not os.path.exists(self.cache_path) or
            not os.path.exists(self.shape_path) or
            not os.path.exists(self.map_path)
        )
        if cache_missing:
            # Synchronize multi-GPU HPC processes so only Rank 0 builds cache
            is_rank_zero = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
            if is_rank_zero:
                print(f"Cache [{config_hash}] not found — building...")
                self._build_cache(self.raw_path, delta_t, total_annotated_frames)
            
            if torch.distributed.is_initialized():
                torch.distributed.barrier()  # Wait for rank 0 to finish cache creation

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

        # Pre-calculate file boundaries for fast binary seek operations
        self.bytes_per_element = 4  # float32 size
        self.elements_per_frame = self.num_bins * self.pad_h * self.pad_w
        self.bytes_per_frame = self.elements_per_frame * self.bytes_per_element

        print(f"Dataset [{self.mode}] ready (Direct I/O) — {len(self.indices)} frames.")

    def _build_cache(self, raw_path, delta_t, total_annotated_frames):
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

        shape = (frame_count, self.num_bins, self.pad_h, self.pad_w)
        np.save(self.shape_path, np.array(shape))

        mmap_array = np.memmap(self.cache_path, dtype='float32', mode='w+', shape=shape)
        frame_index_map = []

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
        del mmap_array
        np.save(self.map_path, np.array(frame_index_map, dtype=np.int32))

    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        absolute_idx       = self.indices[idx]
        original_frame_idx = int(self.frame_index_map[absolute_idx])

        # Read specific frame from cache using binary offsets
        offset = absolute_idx * self.bytes_per_frame
        with open(self.cache_path, 'rb') as f:
            f.seek(offset)
            raw_bytes = f.read(self.bytes_per_frame)
            
        voxel_np = np.frombuffer(raw_bytes, dtype=np.float32).reshape(self.num_bins, self.pad_h, self.pad_w)
        img_tensor = torch.from_numpy(voxel_np.copy())
        
        frame_bboxes = self.annotation_index.get(original_frame_idx, np.zeros((0, 9)))
        
        if len(frame_bboxes) > 0:
            c_id = frame_bboxes[:, 6]
            bx   = frame_bboxes[:, 2]
            by   = frame_bboxes[:, 3]
            bw   = frame_bboxes[:, 4]
            bh   = frame_bboxes[:, 5]

            valid_mask = (
                np.isfinite(bx) & np.isfinite(by) & np.isfinite(bw) & np.isfinite(bh) &
                (bw > 0.1) & (bh > 0.1) & (c_id >= 0) & (c_id < 3)
            )
            
            filtered_cls = c_id[valid_mask]
            filtered_bx  = bx[valid_mask]
            filtered_by  = by[valid_mask]
            filtered_bw  = bw[valid_mask]
            filtered_bh  = bh[valid_mask]
            
            num_boxes = len(filtered_cls)
        else:
            num_boxes = 0

        labels_tensor = torch.zeros((num_boxes, 5), dtype=torch.float32)
        if num_boxes > 0:
            x_center = (filtered_bx + filtered_bw / 2.0) / self.pad_w
            y_center = (filtered_by + filtered_bh / 2.0) / self.pad_h
            w_norm   = filtered_bw / self.pad_w
            h_norm   = filtered_bh / self.pad_h

            labels_tensor[:, 0] = torch.from_numpy(filtered_cls.astype(np.float32))
            labels_tensor[:, 1] = torch.from_numpy(np.clip(x_center, 0.0, 1.0))
            labels_tensor[:, 2] = torch.from_numpy(np.clip(y_center, 0.0, 1.0))
            labels_tensor[:, 3] = torch.from_numpy(np.clip(w_norm, 1e-4, 1.0))
            labels_tensor[:, 4] = torch.from_numpy(np.clip(h_norm, 1e-4, 1.0))

        r_h = self.pad_h / self.height
        r_w = self.pad_w / self.width
            
        return {
            "img":    img_tensor.float(),
            "cls":    labels_tensor[:, 0].float(),
            "bboxes": labels_tensor[:, 1:5].float(),
            "ori_shape": (self.height, self.width),
            "resized_shape": (self.pad_h, self.pad_w),
            "ratio_pad": (r_w, r_h, 0.0, 0.0), 
            "im_file": f"frame_{idx}.bin"
        }


# ===========================================================================
# Collate Function
# ===========================================================================

def event_collate(batch):
    """
    Collates individual data samples into a batch.
    """
    batch = [b for b in batch if b is not None]
    if not batch:
        return {
            "img": torch.zeros((0, 3, 1280, 1280), dtype=torch.float32),
            "batch_idx": torch.zeros((0,), dtype=torch.float32),
            "cls": torch.zeros((0, 1), dtype=torch.float32),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32),
            "ori_shape": [], "resized_shape": [], "ratio_pad": [], "im_file": []
        }

    img_list = [sample["img"] for sample in batch]
    batch_idx_list = []
    cls_list = []
    bboxes_list = []
    ori_shape_list = [sample["ori_shape"] for sample in batch]
    resized_shape_list = [sample["resized_shape"] for sample in batch]
    ratio_pad_list = [sample["ratio_pad"] for sample in batch]
    im_file_list = [sample["im_file"] for sample in batch]

    for i in range(len(batch)):
        sample = batch[i]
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
        "im_file": im_file_list
    }


# ===========================================================================
# Custom YOLO Trainer
# ===========================================================================

class EventYOLOTrainer(DetectionTrainer):
    """
    Custom YOLO trainer subclass that links custom pipeline logic and event datasets.
    """
    def __init__(self, pipeline, train_dataset, val_dataset, overrides=None):
        self.pipeline      = pipeline
        self.train_dataset = train_dataset
        self.val_dataset   = val_dataset
        super().__init__(overrides=overrides)
        self.add_callback("on_train_batch_end", self.check_loss_sanity)

    def check_loss_sanity(self, trainer):
        if hasattr(trainer, 'loss_items') and trainer.loss_items is not None:
            loss_vals = [float(x) for x in trainer.loss_items]
            if any(np.isnan(x) or np.isinf(x) for x in loss_vals):
                print("\n🚨 Loss anomaly detected (NaN or Inf). Terminating execution.")
                sys.exit(1)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.pipeline.model.model
        if weights and isinstance(weights, str) and Path(weights).exists():
            print(f"\n[Trainer] Restoring checkpoint from {weights}...")
            ckpt = torch.load(weights, map_location='cpu', weights_only=False)
            ckpt_state = ckpt['model'].state_dict() if hasattr(ckpt.get('model', None), 'state_dict') else ckpt
            model.load_state_dict(ckpt_state, strict=False)
        model.float()
        return model
    
    def plot_training_labels(self): pass
    def plot_metrics(self): pass
    def plot_training_samples(self, batch, ni): pass
    def plot_val_samples(self, batch, ni): pass

    def get_validator(self):
        validator = super().get_validator()
        validator.plot_val_samples = lambda *args, **kwargs: None
        validator.plot_predictions = lambda *args, **kwargs: None
        
        model_ref = self.model 

        def patched_val_preprocess(batch):
            if not hasattr(validator, '_cached_device'):
                validator._cached_device = next(model_ref.parameters()).device
            device = validator._cached_device
            model_dtype = next(model_ref.parameters()).dtype
            
            batch["img"] = batch["img"].to(device, non_blocking=True).to(model_dtype)
            batch["img"] = torch.nan_to_num(batch["img"], nan=0.0, posinf=1.0, neginf=-1.0)
            
            for k in ["batch_idx", "cls", "bboxes"]:
                if k in batch:
                    batch[k] = batch[k].to(device)
            return batch

        validator.preprocess = patched_val_preprocess
        return validator

    def final_eval(self):
        print("\nIntercepting AutoBackend.warmup to force custom channel dummy tensor...")
        original_warmup = AutoBackend.warmup
        runtime_channels = next(m for m in self.pipeline.model.model.modules() if isinstance(m, torch.nn.Conv2d)).in_channels

        def patched_warmup(backend_self, imgsz=(1, 3, 1280, 1280), *args, **kwargs):
            new_imgsz = list(imgsz)
            if len(new_imgsz) >= 2:
                new_imgsz[1] = runtime_channels
            return original_warmup(backend_self, imgsz=tuple(new_imgsz), *args, **kwargs)

        AutoBackend.warmup = patched_warmup
        try:
            eval_model = self.ema.ema if hasattr(self, 'ema') and self.ema else self.model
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

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(mode == "train" and sampler is None),
            sampler=sampler,
            num_workers=self.args.workers,
            collate_fn=event_collate,
            pin_memory=False, 
            prefetch_factor=2 if self.args.workers > 0 else None,
            persistent_workers=True if self.args.workers > 0 else False, 
            drop_last=(mode == "train")
        )

    def preprocess_batch(self, batch):
        if not hasattr(self, '_cached_device'):
            self._cached_device = next(self.model.parameters()).device
        device = self._cached_device

        model_dtype = next(self.model.parameters()).dtype
        batch["img"] = batch["img"].to(device, non_blocking=True).to(model_dtype)
        batch["img"] = torch.nan_to_num(batch["img"], nan=0.0, posinf=1.0, neginf=-1.0)
        
        for k in ["batch_idx", "cls", "bboxes"]:
            if k in batch:
                batch[k] = batch[k].to(device) 
        return batch


# ===========================================================================
# Execution Block
# ===========================================================================

if __name__ == "__main__":
    RAW_FILES  = [
        RAW_DATA_DIR   / "data_1.raw",
        RAW_DATA_DIR   / "data_2.raw",
        RAW_DATA_DIR   / "data_3.raw",
        RAW_DATA_DIR   / "data_4.raw",
        RAW_DATA_DIR   / "data_5.raw",
    ]
    BBOX_FILES = [
        LABEL_DATA_DIR / "label_1.npy",
        LABEL_DATA_DIR / "label_2.npy",
        LABEL_DATA_DIR / "label_3.npy",
        LABEL_DATA_DIR / "label_4.npy",
        LABEL_DATA_DIR / "label_5.npy",
    ]
    NUM_CLASSES          = 3   
    CHANNELS             = 3   
    MODEL_VARIANT        = "yolo11s.pt"  
    GLOBAL_TARGET_EPOCHS = 100 
    NATIVE_DELTA_T       = 33333 

    # GPU Guardrail Check
    if not torch.cuda.is_available():
        raise RuntimeError(
            "🚨 CRITICAL ERROR: No GPU detected! CPU fallback is disabled to prevent "
        )

    # Filter out integrated GPUs (e.g. Ryzen CPU graphics) to isolate discrete GPUs
    real_gpus = []
    for i in range(torch.cuda.device_count()):
        dev_name = torch.cuda.get_device_name(i).lower()
        if "ryzen" not in dev_name and "processor" not in dev_name:
            real_gpus.append(i)

    is_ddp = torch.distributed.is_available() and torch.distributed.is_initialized()

    if len(real_gpus) > 1 or is_ddp:
        # HPC Multi-GPU Mode
        target_device = real_gpus if len(real_gpus) > 1 else 0
        gpu_count     = len(real_gpus) if len(real_gpus) > 1 else 1
        print(f"HPC Multi-GPU Environment Detected! Dynamic scaling across GPUs: {target_device}")
    else:
        # Single Discrete GPU Mode (e.g. Local RX 9070 XT)
        target_device = 0
        gpu_count     = 1
        print(f"Single GPU Environment Detected: {torch.cuda.get_device_name(0)}")

    # Initialize pipeline with model variant and custom channels
    pipeline = YOLOBenchmarkPipeline(
        model_variant=MODEL_VARIANT,
        input_channels=CHANNELS
    )
    pipeline.model.args['pretrained'] = False
    
    # Verify that input layer surgery has correctly initialized the custom input channels
    first_conv = next(m for m in pipeline.model.model.modules() if isinstance(m, torch.nn.Conv2d))
    if first_conv.in_channels != CHANNELS:
        raise RuntimeError(f"Input layer surgery verification failed.")

    detect_module = None
    for m in pipeline.model.model.modules():
        if type(m).__name__ == 'Detect':
            detect_module = m
            break

    # Adapt the YOLO Detect head to output predictions for the custom number of classes
    if detect_module is not None:
        print(f"\n[Surgical Fix] Found Detect head with nc={detect_module.nc}. Morphing layers to nc={NUM_CLASSES}...")
        detect_module.nc = NUM_CLASSES
        for i, seq in enumerate(detect_module.cv3):
            if isinstance(seq[-1], nn.Conv2d):
                in_features = seq[-1].in_channels
                new_conv = nn.Conv2d(in_features, NUM_CLASSES, kernel_size=1, stride=1, padding=0)
                nn.init.kaiming_normal_(new_conv.weight, mode='fan_out', nonlinearity='linear')
                nn.init.constant_(new_conv.bias, -4.6)
                seq[-1] = new_conv
                print(f"  -> Reconstructed final branch layer cv3[{i}]: Conv2d({in_features} -> {NUM_CLASSES})")

    try:
        train_datasets = []
        val_datasets   = []
        added_val_files = set() 

        # Build and align dataset objects for the raw files and their annotations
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
                )
                val_datasets.append(val_ds)
                added_val_files.add(r_file)

        train_dataset = ConcatDataset(train_datasets)
        val_dataset   = ConcatDataset(val_datasets)

        print(f"\nTotal aggregated train frames: {len(train_dataset)}")
        print(f"Total aggregated val frames:   {len(val_dataset)}")
    except Exception as e:
        print(f"Dataset build failed: {e}")
        sys.exit(1)

    temp_yaml_path = None
    try:
        # Create temporary YOLO configuration file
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

        PROJECT_DIR = BASE_DIR / "runs" / "detect" / "Event_YOLO"
        checkpoint  = PROJECT_DIR / "Run" / "weights" / "last.pt"
        
        if checkpoint.exists():
            selected_model = str(checkpoint)
            is_resuming    = True
            print(f"Checkpoint found — resuming natively from {checkpoint}.")
        else:
            selected_model = MODEL_VARIANT
            is_resuming    = False

        training_args = dict(
            model        = selected_model,
            data         = temp_yaml_path,
            epochs       = GLOBAL_TARGET_EPOCHS,
            # Scales total batch size and dataloader threads automatically for multi-GPU
            batch        = 10 * gpu_count,  
            imgsz        = 1280,   
            rect         = False,  
            workers      = 4 * gpu_count,  
            device       = target_device,
            project      = str(PROJECT_DIR),
            name         = "Run",
            plots        = False,
            resume       = is_resuming,             
            pretrained   = False,
            amp          = True,
            save         = True,
            exist_ok     = True,
            patience     = 15,    
            mosaic       = 0.0,   
            close_mosaic = 0,     
            hsv_h        = 0.0,   
            hsv_s        = 0.0,   
            hsv_v        = 0.0,   
            
            # Optimizer and Scheduler Hyperparameters
            optimizer    = 'AdamW',     # Adaptive weight decay optimizer
            lr0          = 0.0005,      # Base peak learning rate
            lrf          = 0.01,        # Final LR factor (cosine annealing target)
            cos_lr       = True,        # Enable cosine learning rate scheduler
            warmup_epochs= 3.0,         # Warmup duration to stabilize early steps
            weight_decay = 0.0005,      # L2 penalty parameter
        )

        trainer = EventYOLOTrainer(
            pipeline      = pipeline,
            train_dataset = train_dataset,
            val_dataset   = val_dataset,
            overrides     = training_args,
        )
        
        # Overwrite internal arguments directly to ensure custom settings are preserved
        for key, val in training_args.items():
            setattr(trainer.args, key, val)
        
        print("Starting training...")
        trainer.train()
    finally:
        if temp_yaml_path and os.path.exists(temp_yaml_path):
            os.remove(temp_yaml_path)