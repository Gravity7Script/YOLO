import os
import sys
import time
import importlib.metadata
import numpy as np
import torch
import cv2
from ultralytics import YOLO
from metavision_core.event_io import EventsIterator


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
    Vectorized NumPy implementation for converting raw asynchronous events
    into structured matrix frames, hardened against overflows and edge cases.
    """
    def __init__(self, height, width):
        self.height = height
        self.width = width
        self.frame_pixels = height * width

    def to_histogram(self, events):
        """
        Creates a 2-Channel Histogram frame (Channel 0: Neg, Channel 1: Pos).
        Per-channel max normalization. Overflow-safe via int32 casts.
        Returns shape (2, H, W) float32.
        """
        if len(events) == 0:
            return np.zeros((2, self.height, self.width), dtype=np.float32)

        # Cast to int32 upfront — prevents uint16 overflow on sensors wider than ~255px
        # e.g. 720 * 1280 = 921600 which exceeds uint16 max of 65535
        x = events['x'].astype(np.int32)
        y = events['y'].astype(np.int32)
        p = events['p'].astype(np.int32)  # OpenEB natively uses {0, 1}

        spatial_offsets = y * self.width + x
        flat_indices    = p * self.frame_pixels + spatial_offsets

        # Guard: indices must be non-negative
        assert flat_indices.min() >= 0, (
            f"Negative flat index ({flat_indices.min()}) — coordinate or polarity out of range."
        )

        # bincount returns int64 by default; cast immediately to float32
        counts    = np.bincount(flat_indices, minlength=int(2 * self.frame_pixels))
        histogram = counts.reshape(2, self.height, self.width).astype(np.float32)

        # Independent per-channel normalization — prevents weak channel being crushed
        for c in range(2):
            ch_max = histogram[c].max()
            if ch_max > 0:
                histogram[c] /= ch_max

        return histogram

    def to_voxel_grid(self, events, num_bins=5):
        """
        Linearly interpolates events across num_bins temporal subdivisions.
        Guards: empty slice, single-timestamp, non-monotonic timestamps,
                uint16 overflow, float32 precision on long recordings.
        Returns shape (num_bins, H, W) float32.
        """
        voxel_grid = np.zeros((num_bins, self.height, self.width), dtype=np.float32)

        if len(events) == 0:
            return voxel_grid

        t_raw = events['t']

        # Use min/max instead of first/last to guard against non-monotonic timestamps
        t_start = t_raw.min()
        t_end   = t_raw.max()

        # Guard: single-event slice or all timestamps identical
        if t_end == t_start:
            return voxel_grid

        # Subtract absolute uint32 offset BEFORE casting to float32.
        # Prevents precision loss on long recordings where absolute timestamps
        # approach uint32 max (~71 min) and lose microsecond resolution in float32 mantissa.
        t_relative = (t_raw - t_start).astype(np.float32)
        duration   = float(t_end - t_start)

        # Cast to int32 — prevents uint16 overflow during flat index multiplication
        x = events['x'].astype(np.int32)
        y = events['y'].astype(np.int32)

        # Polarity: {0, 1} → {-1.0, +1.0} signed weights, kept in float32 throughout
        p_weights = (2.0 * events['p'].astype(np.float32) - 1.0)

        # Normalize timestamps to [0.0, num_bins - 1]
        t_norm = (t_relative / duration) * (num_bins - 1)

        # Linear interpolation split between neighbouring bins
        bin_idx       = np.floor(t_norm).astype(np.int32)
        weights_right = (t_norm - bin_idx).astype(np.float32)
        weights_left  = (1.0 - weights_right).astype(np.float32)

        spatial_offsets = y * self.width + x

        # ravel() returns a C-contiguous view — safe for in-place accumulation
        # because voxel_grid is always freshly allocated with np.zeros above
        flat_grid = voxel_grid.ravel()

        flat_indices_left = bin_idx * self.frame_pixels + spatial_offsets
        flat_grid += np.bincount(
            flat_indices_left,
            weights=p_weights * weights_left,
            minlength=int(voxel_grid.size)
        ).astype(np.float32)

        flat_indices_right = (
            np.clip(bin_idx + 1, 0, num_bins - 1) * self.frame_pixels + spatial_offsets
        )
        flat_grid += np.bincount(
            flat_indices_right,
            weights=p_weights * weights_right,
            minlength=int(voxel_grid.size)
        ).astype(np.float32)

        return voxel_grid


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

    def prepare_tensor(self, numpy_representation, pad_h=None, pad_w=None):
        """
        Converts a NumPy frame (C, H, W) float32 to a batched tensor (1, C, H, W).
        Validates shape, dtype, and contiguity before device transfer.

        Args:
            numpy_representation: float32 array of shape (C, H, W)
            pad_h (int | None): target height after padding (must be multiple of 32)
            pad_w (int | None): target width after padding (must be multiple of 32)

        Padding is applied to the bottom and right edges only so that the top-left
        origin stays at (0,0) and bounding box coordinates remain correct.
        """
        if numpy_representation.ndim != 3:
            raise ValueError(
                f"Expected 3D array (C, H, W), got shape {numpy_representation.shape}."
            )
        if numpy_representation.dtype != np.float32:
            raise ValueError(
                f"Expected float32 array, got {numpy_representation.dtype}. "
                "Ensure to_voxel_grid or to_histogram is called before prepare_tensor."
            )

        c, h, w = numpy_representation.shape
        target_h = pad_h if pad_h is not None else h
        target_w = pad_w if pad_w is not None else w

        if h != target_h or w != target_w:
            # Zero-pad bottom and right only — preserves top-left coordinate origin
            padded = np.zeros((c, target_h, target_w), dtype=np.float32)
            padded[:, :h, :w] = numpy_representation
            numpy_representation = padded

        # np.ascontiguousarray is a no-op if already C-contiguous — safe to always call
        arr    = np.ascontiguousarray(numpy_representation)
        # .copy() decouples the tensor from numpy memory — prevents mutation surprises
        # if the source array is reused in subsequent loop iterations
        tensor = torch.from_numpy(arr.copy()).to(self.device, dtype=torch.float32)
        return tensor.unsqueeze(0)  # (C, H, W) → (1, C, H, W)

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
    """
    Lightweight runtime checks validating layer patching, tensor pipeline,
    device synchronization, and voxel grid output before the benchmark runs.

    pad_h / pad_w: stride-aligned padded dimensions used for inference.
    Sensor native dimensions are used for voxel grid checks.
    """
    print("\n--- Running pipeline self-checks ---")

    # 1. Verify first Conv2d was patched to the correct channel count
    first_conv = next(
        (m for m in detector.model.model.modules() if isinstance(m, torch.nn.Conv2d)),
        None
    )
    assert first_conv is not None, "Self-check failed: no Conv2d found after patching."
    assert first_conv.in_channels == num_temporal_bins, (
        f"Self-check failed: Conv2d has {first_conv.in_channels} input channels, "
        f"expected {num_temporal_bins}."
    )
    print(f"  [PASS] First Conv2d input channels: {first_conv.in_channels}")

    # 2. Validate tensor pipeline shape and device using padded dimensions
    # Inference requires stride-32 aligned input — pad_h/pad_w ensure this
    dummy_np = np.zeros((num_temporal_bins, stream.height, stream.width), dtype=np.float32)
    tensor   = detector.prepare_tensor(dummy_np, pad_h=pad_h, pad_w=pad_w)
    expected = (1, num_temporal_bins, pad_h, pad_w)
    assert tensor.shape == torch.Size(expected), (
        f"Self-check failed: tensor shape {tuple(tensor.shape)} != {expected}."
    )
    assert tensor.device.type == detector.device.type, (
        f"Self-check failed: tensor on {tensor.device}, expected {detector.device}."
    )
    print(f"  [PASS] Tensor shape (padded) and device: {tuple(tensor.shape)} on {tensor.device}")

    # 3. Forward pass runs and synchronizes without error
    _ = detector.execute_inference(tensor)
    detector.synchronize_device()
    print("  [PASS] Forward pass and device synchronization")

    # 4. Voxel grid output shape and dtype using synthetic events
    # Voxel grids are produced at native sensor resolution before padding
    rng = np.random.default_rng(0)
    n   = 100
    fake_events = np.zeros(n, dtype=[
        ('x', np.uint16), ('y', np.uint16), ('p', np.uint8), ('t', np.uint32)
    ])
    fake_events['x'] = rng.integers(0, stream.width,  n, dtype=np.uint16)
    fake_events['y'] = rng.integers(0, stream.height, n, dtype=np.uint16)
    fake_events['p'] = rng.integers(0, 2,             n, dtype=np.uint8)
    fake_events['t'] = np.sort(rng.integers(0, 30000, n, dtype=np.uint32))

    voxel = generator.to_voxel_grid(fake_events, num_bins=num_temporal_bins)
    assert voxel.shape == (num_temporal_bins, stream.height, stream.width), (
        f"Self-check failed: voxel shape {voxel.shape} unexpected."
    )
    assert voxel.dtype == np.float32, f"Self-check failed: voxel dtype {voxel.dtype}."
    print(f"  [PASS] Voxel grid shape and dtype: {voxel.shape} {voxel.dtype}")

    print(f"  [INFO] Sensor native: {stream.width}x{stream.height} → "
          f"Padded for inference: {pad_w}x{pad_h} (stride-32 aligned)")
    print("--- All self-checks passed ---\n")


# ---------------------------------------------------------------------------
# MASTER BENCHMARK RUNTIME LOOP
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
        generator = NumPyRepresentationGenerator(stream.height, stream.width)
    except FileNotFoundError as e:
        print(f"Initialization failed: {e}")
        sys.exit(1)

    # Compute stride-32 aligned padded dimensions.
    # YOLO's feature pyramid requires input dimensions divisible by 32.
    # 1280x720: width 1280/32=40.0 (fine), height 720/32=22.5 (not fine → pad to 736).
    # Padding is bottom/right only so the top-left origin stays at (0,0).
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

    # 3. Pipeline self-checks — pass padded dims so inference check uses correct shape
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
    # Output video uses the native (unpadded) sensor resolution since that's what
    # decode_and_annotate draws on — padding is an inference-only concern.
    VIDEO_OUTPUT_PATH = "yolo_event_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(
        VIDEO_OUTPUT_PATH, fourcc, 30.0, (stream.width, stream.height)
    )
    if not video_writer.isOpened():
        print(f"Warning: could not open video writer for '{VIDEO_OUTPUT_PATH}'. "
              f"Saving will be skipped.")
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

                # Stage A: convert events → voxel grid at native sensor resolution (NumPy, CPU)
                compute_start      = time.perf_counter()
                voxel_grid         = generator.to_voxel_grid(event_slice, num_bins=NUM_TEMPORAL_BINS)
                compute_latency_ms = (time.perf_counter() - compute_start) * 1000

                # Stage B: copy + pad to stride-32 dims + transfer to GPU tensor
                tensor_start      = time.perf_counter()
                input_tensor      = detector.prepare_tensor(voxel_grid, pad_h=PAD_HEIGHT, pad_w=PAD_WIDTH)
                tensor_latency_ms = (time.perf_counter() - tensor_start) * 1000

                # Stage C: forward pass.
                # synchronize_device() blocks until GPU finishes — prevents early CPU timer
                # stop that would report only kernel launch time, not true compute time.
                inference_start    = time.perf_counter()
                predictions        = detector.execute_inference(input_tensor)
                detector.synchronize_device()
                inference_latency_ms = (time.perf_counter() - inference_start) * 1000

                # Stage D: decode raw output via NMS and draw boxes on a viewable frame.
                # Uses the native (unpadded) voxel_grid so the output image matches
                # the sensor's real resolution rather than the stride-aligned one.
                annotated_frame = detector.decode_and_annotate(predictions, voxel_grid)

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
                        f"NumPy: {compute_latency_ms:5.2f}ms | "
                        f"Transfer: {tensor_latency_ms:5.2f}ms | "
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
        print(f"Video saved to '{VIDEO_OUTPUT_PATH}' (if writer opened successfully). "
              f"Display window closed.")