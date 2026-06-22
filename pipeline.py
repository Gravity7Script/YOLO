import os
import sys
import time
import importlib.metadata
import numpy as np
import torch
import cv2
from ultralytics import YOLO
from metavision_core.event_io import EventsIterator
import torch.nn.functional as F


class EventDataLoader:
    """
    Handles streaming from OpenEB. Swaps transparently between a file
    recording and a live camera stream. Fully complies with iterator protocols.
    """
    def __init__(self, input_path="", delta_t=30000):
        """
        Args:
            input_path (str): Path to .raw/.hdf5 file. If empty "", opens live camera.
            delta_t (int): Time slice window in microseconds (default 30ms).
        """
        if input_path != "" and not os.path.exists(input_path):
            raise FileNotFoundError(
                f"Event file not found: '{input_path}'. "
                f"Check the path or set input_path='' to use a live camera."
            )

        source_label = 'Live Camera' if input_path == '' else input_path
        print(f"Initializing OpenEB Stream. Source: {source_label}")

        self.iterator = EventsIterator(input_path=input_path, delta_t=delta_t)

        # OpenEB get_size() returns (height, width) — verified against OpenEB 4.x docs
        self.height, self.width = self.iterator.get_size()
        print(f"Sensor Resolution: {self.width}x{self.height} (width x height)")

        self._iter_instance = iter(self.iterator)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._iter_instance)


class NumPyRepresentationGenerator:
    """
    Generates multi-channel event voxel grids natively on the GPU 
    via PyTorch ROCm/HIP, bypassing CPU bottlenecks.
    """
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.frame_pixels = width * height

    def to_voxel_grid_gpu(self, events, device, num_bins=5):
        """
        Builds the voxel grid natively on the GPU using scatter operations.
        """
        if len(events) == 0:
            return torch.zeros((num_bins, self.height, self.width), device=device, dtype=torch.float32)

        # 1. Send raw structured event arrays directly to the GPU
        x = torch.from_numpy(events['x'].astype(np.int32)).to(device, non_blocking=True)
        y = torch.from_numpy(events['y'].astype(np.int32)).to(device, non_blocking=True)
        p = torch.from_numpy(events['p'].astype(np.float32)).to(device, non_blocking=True)
        t = torch.from_numpy(events['t'].astype(np.float32)).to(device, non_blocking=True)

        # 2. Time normalization on GPU
        t_start = t.min()
        t_end = t.max()
        if t_start == t_end:
             return torch.zeros((num_bins, self.height, self.width), device=device, dtype=torch.float32)

        duration = t_end - t_start
        t_norm = ((t - t_start) / duration) * (num_bins - 1)

        # Polarity representation: {0, 1} -> {-1.0, +1.0}
        p_weights = (2.0 * p) - 1.0

        # 3. Calculate interpolation weights and indices
        bin_idx = torch.floor(t_norm).to(torch.int64)
        weights_right = t_norm - bin_idx.float()
        weights_left = 1.0 - weights_right

        # 4. Compute flattened spatial offsets
        spatial_offsets = (y * self.width) + x

        # Allocate flattened voxel grid buffer directly on GPU
        voxel_grid = torch.zeros(num_bins * self.height * self.width, device=device, dtype=torch.float32)

        # 5. Scatter Add accumulations (GPU-parallel bincount)
        flat_indices_left = (bin_idx * self.frame_pixels) + spatial_offsets
        voxel_grid.scatter_add_(0, flat_indices_left, p_weights * weights_left)

        bin_idx_right = torch.clamp(bin_idx + 1, 0, num_bins - 1)
        flat_indices_right = (bin_idx_right * self.frame_pixels) + spatial_offsets
        voxel_grid.scatter_add_(0, flat_indices_right, p_weights * weights_right)

        # Reshape to (Channels, Height, Width)
        return voxel_grid.view(num_bins, self.height, self.width)

    # Maintain an alias so you don't break code depending on the old name, 
    # but note it now requires the 'device' argument.
    def to_voxel_grid(self, events, device='cuda', num_bins=5):
        return self.to_voxel_grid_gpu(events, device, num_bins)

    def to_voxel_grid_gpu(self, events, device, num_bins=5):
        """
        Builds the voxel grid natively on the GPU, completely bypassing 
        the CPU NumPy bottleneck.
        """
        if len(events) == 0:
            return torch.zeros((num_bins, self.height, self.width), device=device, dtype=torch.float32)

        # 1. Send raw structured event arrays directly to the GPU
        # (Transferring 1D arrays is incredibly fast)
        x = torch.from_numpy(events['x'].astype(np.int32)).to(device, non_blocking=True)
        y = torch.from_numpy(events['y'].astype(np.int32)).to(device, non_blocking=True)
        p = torch.from_numpy(events['p'].astype(np.float32)).to(device, non_blocking=True)
        t = torch.from_numpy(events['t'].astype(np.float32)).to(device, non_blocking=True)

        # 2. Time normalization on GPU
        t_start = t.min()
        t_end = t.max()
        if t_start == t_end:
             return torch.zeros((num_bins, self.height, self.width), device=device, dtype=torch.float32)

        duration = t_end - t_start
        t_norm = ((t - t_start) / duration) * (num_bins - 1)

        # Polarity: {0, 1} → {-1.0, +1.0}
        p_weights = (2.0 * p) - 1.0

        # 3. Calculate interpolation weights and indices
        bin_idx = torch.floor(t_norm).to(torch.int64)
        weights_right = t_norm - bin_idx.float()
        weights_left = 1.0 - weights_right

        # 4. Flattened spatial offsets
        spatial_offsets = (y * self.width) + x

        # Create empty voxel grid on GPU
        voxel_grid = torch.zeros(num_bins * self.height * self.width, device=device, dtype=torch.float32)

        # 5. Scatter Add (The GPU-accelerated equivalent of np.bincount)
        flat_indices_left = (bin_idx * self.frame_pixels) + spatial_offsets
        voxel_grid.scatter_add_(0, flat_indices_left, p_weights * weights_left)

        bin_idx_right = torch.clamp(bin_idx + 1, 0, num_bins - 1)
        flat_indices_right = (bin_idx_right * self.frame_pixels) + spatial_offsets
        voxel_grid.scatter_add_(0, flat_indices_right, p_weights * weights_right)

        # Reshape back to (C, H, W) and return
        return voxel_grid.view(num_bins, self.height, self.width)


class YOLOBenchmarkPipeline:
    """
    Manages custom-channeled YOLO vision models on GPU/CPU hardware.
    Robustly patches arbitrary YOLO backbones regardless of layer topology.
    """
    def __init__(self, model_variant='yolov8n.yaml', input_channels=5, device=None):
        """
        Args:
            model_variant (str): Ultralytics YOLO config or weights file.
            input_channels (int): Number of input channels (must match representation output).
            device (str | None): 'cuda:0', 'cpu', etc. None = auto-detect.
        """
        # --- Device setup ---
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"Target Device: {self.device}")

        # Resolve integer device index for CUDA API calls (get_device_name, synchronize).
        # torch.device('cuda') without an explicit index has .index == None;
        # current_device() resolves it to the active GPU correctly.
        if self.device.type != 'cpu':
            self._device_index = (
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device()
            )
            try:
                hardware_name = torch.cuda.get_device_name(self._device_index)
                print(f"Bound to: {hardware_name}")
            except Exception:
                print("Bound to hardware accelerator — device name unavailable via driver.")
        else:
            self._device_index = None

        # Log active PyTorch backend (CUDA vs ROCm/HIP)
        hpc_backend = (
            "ROCm/HIP (AMD)"
            if (hasattr(torch.version, 'hip') and torch.version.hip)
            else "CUDA (NVIDIA)"
        )
        print(f"PyTorch backend: {hpc_backend}")

        # --- Ultralytics API guard ---
        ultralytics_version = importlib.metadata.version('ultralytics')
        self.model = YOLO(model_variant)
        if not hasattr(self.model, 'model') or not isinstance(self.model.model, torch.nn.Module):
            raise RuntimeError(
                f"Ultralytics internal API mismatch (version {ultralytics_version}). "
                f"Expected self.model.model to be an nn.Module. "
                f"The pipeline requires ultralytics >= 8.0."
            )

        # --- Input channel adaptation ---
        if input_channels == 3:
            # Standard RGB — no surgery needed
            self.model.to(self.device)
            return

        root_module = self.model.model
        target_layer_name, old_conv = self._find_first_conv2d(root_module, model_variant)

        new_conv = torch.nn.Conv2d(
            in_channels=input_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False
        )

        # Preserve pretrained weights for overlapping input channels.
        # Extra channels beyond old_conv.in_channels are seeded by averaging existing
        # channel weights — better initialisation than random noise for fine-tuning.
        with torch.no_grad():
            overlap = min(input_channels, old_conv.in_channels)
            new_conv.weight[:, :overlap, :, :] = old_conv.weight[:, :overlap, :, :]
            if input_channels > old_conv.in_channels:
                avg_weight = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, old_conv.in_channels:, :, :] = avg_weight.expand(
                    -1, input_channels - old_conv.in_channels, -1, -1
                )

        self._recursive_setattr(root_module, target_layer_name, new_conv)
        self.model.to(self.device)
        print(
            f"Layer '{target_layer_name}' adapted: "
            f"{old_conv.in_channels} → {input_channels} input channels "
            f"(pretrained weights preserved for first {overlap} channel(s))"
        )

    def _find_first_conv2d(self, root_module, model_variant):
        """
        Walks named_modules() to find the first Conv2d by dotted name path.
        Skips the empty-string root entry (root module itself is listed first).
        """
        for name, module in root_module.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                if name == '':
                    raise RuntimeError(
                        f"Root module of '{model_variant}' is itself a Conv2d — "
                        "cannot patch via attribute path. Architecture unsupported."
                    )
                return name, module
        raise RuntimeError(
            f"No Conv2d layer found in '{model_variant}'. "
            "Architecture may be unsupported or the model failed to load correctly."
        )

    def _recursive_setattr(self, root_module, attr_path, value):
        """
        Navigates a dot-notated attribute path and sets the final attribute.
        Both this method and _find_first_conv2d must receive the same root_module
        object — the dotted name is relative to that root.
        """
        parts = attr_path.split('.')
        for part in parts[:-1]:
            if not hasattr(root_module, part):
                raise AttributeError(
                    f"Module has no attribute '{part}' in path '{attr_path}'. "
                    "The layer path from named_modules() may be inconsistent with root."
                )
            root_module = getattr(root_module, part)
        setattr(root_module, parts[-1], value)

    def synchronize_device(self):
        """
        Backend-agnostic GPU synchronization for CUDA and ROCm targets.
        Uses resolved integer device index to satisfy PyTorch CUDA API contract.
        Silently passes on ROCm builds that do not expose the cuda alias.
        """
        if self.device.type == 'cpu':
            return
        try:
            torch.cuda.synchronize(self._device_index)
        except Exception:
            pass

    def prepare_tensor(self, GPU_voxel_tensor, pad_h=None, pad_w=None):
        """
        Takes a tensor already living on the GPU, pads it to stride-32 matching 
        YOLO expectations, and adds the batch dimension.
        """
        c, h, w = GPU_voxel_tensor.shape
        target_h = pad_h if pad_h is not None else h
        target_w = pad_w if pad_w is not None else w

        # Instant GPU-bound padding
        if h != target_h or w != target_w:
            pad_right = target_w - w
            pad_bottom = target_h - h
            GPU_voxel_tensor = F.pad(GPU_voxel_tensor, (0, pad_right, 0, pad_bottom))

        # Add batch dimension: (C, H, W) -> (1, C, H, W)
        return GPU_voxel_tensor.unsqueeze(0)


    def execute_inference(self, tensor_input):
        """
        Runs a raw forward pass through the model backbone.

        NOTE: Calls self.model.model() directly, bypassing Ultralytics pre/postprocessing
        and NMS. Output is raw network tensors, not decoded bounding boxes.
        This is intentional for latency benchmarking purposes.
        To get decoded detections use self.model.predict() instead.
        """
        with torch.no_grad():
            return self.model.model(tensor_input)

    def decode_and_annotate(self, raw_predictions, voxel_grid_native, conf_thres=0.25, iou_thres=0.45):
        """
        Decodes raw forward-pass output into bounding boxes via NMS, then draws
        them onto a viewable BGR frame derived from the voxel grid.

        Args:
            raw_predictions: output of execute_inference() — raw network tensors
            voxel_grid_native: the (C, H, W) float32 voxel grid BEFORE padding,
                                used to build a viewable background image
            conf_thres: confidence threshold for NMS
            iou_thres: IoU threshold for NMS

        Returns:
            annotated_frame: (H, W, 3) uint8 BGR image, ready for cv2.imshow / VideoWriter
        """
        # Ultralytics' NMS utility expects raw model output in its standard format.
        # non_max_suppression lives in ultralytics.utils.ops across 8.x/11.x versions.
        from ultralytics.utils.nms import non_max_suppression

        # Safely unpack raw predictions based on model variant architecture
        if isinstance(raw_predictions, dict):
            # End-to-end models (like YOLOv10) return dict keys like 'one2one' or 'one2many'
            if 'one2one' in raw_predictions:
                pred_tensor = raw_predictions['one2one']
            else:
                # Fallback to the first available dictionary tensor value
                pred_tensor = next(iter(raw_predictions.values()))
        elif isinstance(raw_predictions, (tuple, list)):
            pred_tensor = raw_predictions[0]
        else:
            pred_tensor = raw_predictions

        # If it's a tuple wrapped inside the dictionary/list values, grab the first element
        if isinstance(pred_tensor, (tuple, list)):
            pred_tensor = pred_tensor[0]

        detections = non_max_suppression(
            pred_tensor, conf_thres=conf_thres, iou_thres=iou_thres
        )[0]  # batch size is always 1 here — take the single image's results

        # --- Build a viewable background frame from the voxel grid ---
        # Collapse channels into a single grayscale-like visualization:
        # sum absolute polarity across all temporal bins, then normalize to 0-255
        c, h, w = voxel_grid_native.shape
        magnitude = np.abs(voxel_grid_native).sum(axis=0)  # (H, W)
        max_val = magnitude.max()
        if max_val > 0:
            magnitude = (magnitude / max_val * 255.0)
        frame_gray = magnitude.astype(np.uint8)
        annotated_frame = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)

        # --- Draw each detected box ---
        if detections is not None and len(detections) > 0:
            # detections columns: [x1, y1, x2, y2, confidence, class_id]
            for *box, conf, cls_id in detections.cpu().numpy():
                x1, y1, x2, y2 = [int(v) for v in box]
                # Clip to native (unpadded) frame bounds — padding was bottom/right only
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"cls{int(cls_id)} {conf:.2f}"
                cv2.putText(
                    annotated_frame, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
                )

        return annotated_frame


# ---------------------------------------------------------------------------
# PIPELINE SELF-TEST
# ---------------------------------------------------------------------------

def run_pipeline_checks(stream, generator, detector, num_temporal_bins, pad_h, pad_w):
    print("\n--- Running pipeline self-checks ---")

    # 1. Verify Model Channel Adaptation
    try:
        first_layer = next(detector.model.model.modules())
        if hasattr(first_layer, 'model') and hasattr(first_layer.model, '_modules'):
            conv_layer = first_layer.model[0].conv
        else:
            conv_layer = detector.model.model[0].conv
    except Exception as e:
        conv_layer = None
        for module in detector.model.modules():
            if isinstance(module, torch.nn.Conv2d):
                conv_layer = module
                break
        if conv_layer is None:
            raise RuntimeError(f"Could not verify channel adaptation: {e}")

    print(f"  [PASS] First Conv2d input channels: {conv_layer.in_channels}")
    assert conv_layer.in_channels == num_temporal_bins, "Channel adaptation verification failed!"

    # 2. Create mock structured event data
    fake_events = np.zeros(10, dtype=[('x', '<i2'), ('y', '<i2'), ('p', 'i1'), ('t', '<i8')])
    fake_events['x'] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    fake_events['y'] = [12, 22, 32, 42, 52, 62, 72, 82, 92, 102]
    fake_events['p'] = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    fake_events['t'] = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]

    # 3. Test GPU Voxel Generator
    voxel_tensor = generator.to_voxel_grid_gpu(fake_events, device=detector.device, num_bins=num_temporal_bins)
    assert isinstance(voxel_tensor, torch.Tensor), "Voxel grid output must be a torch.Tensor"
    assert voxel_tensor.is_cuda, "Voxel grid was not created on the GPU target device!"
    
    expected_voxel_shape = (num_temporal_bins, stream.height, stream.width)
    assert voxel_tensor.shape == expected_voxel_shape, \
        f"Voxel tensor shape mismatch! Expected {expected_voxel_shape}, but got {tuple(voxel_tensor.shape)}."
    print(f"  [PASS] Voxel grid shape and device: {tuple(voxel_tensor.shape)} on {voxel_tensor.device}")

    # 4. Test Tensor Padding (Changed variable name here to 'input_tensor')
    input_tensor = detector.prepare_tensor(voxel_tensor, pad_h=pad_h, pad_w=pad_w)
    expected_shape = (1, num_temporal_bins, pad_h, pad_w)
    
    assert isinstance(input_tensor, torch.Tensor), "Output from prepare_tensor must be a torch.Tensor"
    assert input_tensor.shape == expected_shape, f"Padded tensor shape mismatch. Expected {expected_shape}, got {input_tensor.shape}"
    assert input_tensor.device.type == detector.device.type, "Tensor device context loss occurred!"
    print(f"  [PASS] Tensor shape (padded) and device: {tuple(input_tensor.shape)} on {input_tensor.device}")

    # 5. Test Inference Forward Pass Execution (Now correctly uses 'input_tensor')
    try:
        predictions = detector.execute_inference(input_tensor)
        detector.synchronize_device()
        print("  [PASS] Forward pass and device synchronization")
    except Exception as e:
        print(f"  [FAIL] Forward pass execution failed: {e}")
        raise e

    print(f"  [INFO] Sensor native: {stream.width}x{stream.height} → Padded for inference: {pad_w}x{pad_h} (stride-32 aligned)")
    print("--- All self-checks passed ---\n")

# ---------------------------------------------------------------------------
# MASTER BENCHMARK RUNTIME LOOP (GPU-Accelerated)
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # --- Configuration ---
    DATASET_PATH      = "data.raw"   # Set to "" for live camera via USB
    DELTA_T           = 30000        # Time window per frame in microseconds (30ms ≈ 33 FPS)
    NUM_TEMPORAL_BINS = 5            # Voxel grid depth; must equal input_channels below
    TARGET_DEVICE     = None         # e.g. 'cuda:0', 'cuda:2', 'cpu'. None = auto-detect.

    # 1. Stream + generator initialization
    try:
        stream    = EventDataLoader(input_path=DATASET_PATH, delta_t=DELTA_T)
        generator = NumPyRepresentationGenerator(stream.width, stream.height)
    except FileNotFoundError as e:
        print(f"Initialization failed: {e}")
        sys.exit(1)

    # Compute stride-32 aligned padded dimensions.
    # YOLO's feature pyramid requires input dimensions divisible by 32.
    PAD_HEIGHT = ((stream.height + 31) // 32) * 32
    PAD_WIDTH  = ((stream.width  + 31) // 32) * 32
    print(f"Stride-32 padding: {stream.width}x{stream.height} → {PAD_WIDTH}x{PAD_HEIGHT}")

    # 2. YOLO initialization — input_channels must match NUM_TEMPORAL_BINS
    try:
        detector = YOLOBenchmarkPipeline(
            model_variant='yolov8n.yaml',
            input_channels=NUM_TEMPORAL_BINS,
            device=TARGET_DEVICE
        )
    except RuntimeError as e:
        print(f"Model initialization failed: {e}")
        sys.exit(1)

    # 3. Pipeline self-checks
    run_pipeline_checks(stream, generator, detector, NUM_TEMPORAL_BINS, PAD_HEIGHT, PAD_WIDTH)

    # 4. GPU warm-up: settle kernel compilation and memory allocation before timing
    if detector.device.type != 'cpu':
        print(f"Warming up {detector.device.type} accelerator (5 passes)...")
        dummy_warmup = torch.zeros(
            1, NUM_TEMPORAL_BINS, PAD_HEIGHT, PAD_WIDTH,
            device=detector.device, dtype=torch.float32
        )
        for _ in range(5):
            detector.execute_inference(dummy_warmup)
        detector.synchronize_device()
        print("Warm-up complete.\n")

    print("Starting benchmark loop. Press 'q' in the display window or Ctrl+C to stop.\n")
    frame_idx = 0

    # --- Video writer and live display setup ---
    VIDEO_OUTPUT_PATH = "yolo_event_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(
        VIDEO_OUTPUT_PATH, fourcc, 30.0, (stream.width, stream.height)
    )
    if not video_writer.isOpened():
        print(f"Warning: could not open video writer for '{VIDEO_OUTPUT_PATH}'. Saving will be skipped.")
        video_writer = None

    window_name = "Event-Stream YOLO Detection (Live)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, stream.width, stream.height)

    try:
        while True:
            try:
                # I/O stage: block until next event packet arrives from file or camera
                io_start       = time.perf_counter()
                event_slice    = next(stream)
                io_latency_ms  = (time.perf_counter() - io_start) * 1000

                # Skip empty windows (sensor idle or sparse region in recording)
                if len(event_slice) == 0:
                    continue

                # Stage A: convert events → voxel grid DIRECTLY on the GPU via ROCm
                # We synchronize the device before recording the timestamp to isolate GPU execution time.
                detector.synchronize_device()
                compute_start = time.perf_counter()
                
                voxel_tensor = generator.to_voxel_grid_gpu(event_slice, device=detector.device, num_bins=NUM_TEMPORAL_BINS)
                
                detector.synchronize_device()
                compute_latency_ms = (time.perf_counter() - compute_start) * 1000

                # Stage B: Stride-32 padding done completely on GPU
                tensor_start = time.perf_counter()
                
                input_tensor = detector.prepare_tensor(voxel_tensor, pad_h=PAD_HEIGHT, pad_w=PAD_WIDTH)
                
                detector.synchronize_device()
                tensor_latency_ms = (time.perf_counter() - tensor_start) * 1000

                # Stage C: YOLO Forward Pass
                inference_start = time.perf_counter()
                
                predictions = detector.execute_inference(input_tensor)
                
                detector.synchronize_device()
                inference_latency_ms = (time.perf_counter() - inference_start) * 1000

                # Stage D: Decode and Annotate
                # decode_and_annotate expects a numpy array for visualization. 
                # We copy the voxel grid back to CPU host memory ONLY for drawing.
                voxel_grid_cpu = voxel_tensor.cpu().numpy()
                annotated_frame = detector.decode_and_annotate(predictions, voxel_grid_cpu)

                # Save to disk
                if video_writer is not None:
                    video_writer.write(annotated_frame)

                # Live display
                cv2.imshow(window_name, annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nStopped via 'q' key in display window.")
                    break

                # Telemetry every 10 frames
                if frame_idx % 10 == 0:
                    pure_compute_ms = compute_latency_ms + tensor_latency_ms + inference_latency_ms
                    wall_clock_ms   = io_latency_ms + pure_compute_ms
                    compute_fps     = 1000.0 / pure_compute_ms if pure_compute_ms > 0 else 0.0
                    system_fps      = 1000.0 / wall_clock_ms   if wall_clock_ms   > 0 else 0.0

                    print(
                        f"[Frame {frame_idx:04d}] "
                        f"Events: {len(event_slice):6d} | "
                        f"I/O: {io_latency_ms:5.2f}ms | "
                        f"Voxel-GPU: {compute_latency_ms:5.2f}ms | "
                        f"Pad-GPU: {tensor_latency_ms:5.2f}ms | "
                        f"YOLO: {inference_latency_ms:6.2f}ms || "
                        f"Compute: {compute_fps:5.1f} FPS | "
                        f"System: {system_fps:5.1f} FPS"
                    )

                frame_idx += 1

            except StopIteration:
                print("\nEnd of recording reached.")
                break
            except KeyboardInterrupt:
                print("\nStopped by user.")
                break

    finally:
        # Always release video writer and destroy windows, even on crash or Ctrl+C
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()
        print(f"Video saved to '{VIDEO_OUTPUT_PATH}' (if writer opened successfully). Display window closed.")