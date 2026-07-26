"""
Event-Camera YOLO Benchmarking Pipeline
========================================

Real-time object detection on raw event-camera data (e.g. Prophesee/OpenEB
sensors) using a YOLO model trained on voxelized event data (see
train_test.py for the matching training pipeline).

Architecture (producer/consumer with GPU compute pinned to the main thread):

    [I/O thread]  raw event slices  -->  io_queue
                                              |
    [main thread] voxelize -> pad -> YOLO forward -> NMS -> annotate
                                              |
    [display thread]  annotated frames <-- output_queue  -->  video file / window

Keeping voxelization + inference on the main thread (rather than spreading
it across threads) avoids Python GIL contention around CUDA calls; only the
genuinely I/O-bound work (reading the event stream, writing video frames,
rendering to screen) is offloaded to background threads.

IMPORTANT: preprocessing here must exactly mirror train_test.py's
EventTrainingDataset / EventYOLOTrainer.preprocess_batch, or the model sees
out-of-distribution input. Three points in particular are load-bearing and
should not be "simplified" without re-checking train_test.py:
  1. Padding is a FIXED 1280x1280 canvas (imgsz=1280), corner-anchored
     (zero-padded bottom/right only) -- not derived from sensor resolution.
  2. No 0-255 / 0-1 image-style normalization is applied anywhere -- raw
     voxel values are fed to the model as-is (only NaN/Inf guarded).
  3. Inference must bypass Ultralytics' high-level `self.model(...)` API,
     which silently auto-normalizes ("divides by 255") any tensor whose max
     exceeds 1.0. We call the raw `self.model.model(...)` forward pass and
     do NMS manually instead.
"""

import os
import time
import queue
import threading

import numpy as np
import torch

# Must be set before `import cv2` to suppress a noisy (harmless) Qt font
# warning that some OpenCV/Qt builds emit on every GUI window creation.
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.fonts.warning=false"
import cv2

from ultralytics import YOLO
from ultralytics.utils.ops import scale_boxes
try:
    # Ultralytics >= ~8.4 moved NMS out of utils.ops and into utils.nms.
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    # Older Ultralytics releases keep it in utils.ops.
    from ultralytics.utils.ops import non_max_suppression

from metavision_core.event_io import EventsIterator

# Set to True to skip cv2.imshow entirely (headless benchmarking / servers
# without a display) for maximum throughput -- video is still written to disk.
HEADLESS = False


# --------------------------------------------------------------------------- #
# Event stream I/O
# --------------------------------------------------------------------------- #
class EventDataLoader:
    """Thin iterable wrapper around Metavision's EventsIterator.

    Yields fixed-duration event slices (`delta_t` microseconds each) from a
    recorded `.raw` file, or from a live camera if `input_path=""`.
    """

    def __init__(self, input_path: str = "", delta_t: int = 33333):
        if input_path != "" and not os.path.exists(input_path):
            raise FileNotFoundError(f"Event file not found: '{input_path}'.")

        source_label = "Live Camera" if input_path == "" else input_path
        print(f"Initializing OpenEB Stream. Source: {source_label}")

        self.iterator = EventsIterator(input_path=input_path, delta_t=delta_t)
        self.height, self.width = self.iterator.get_size()
        print(f"Sensor Resolution: {self.width}x{self.height} (width x height)")
        self._iter_instance = iter(self.iterator)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._iter_instance)


# --------------------------------------------------------------------------- #
# Voxelization
# --------------------------------------------------------------------------- #
class PyTorchGPUVoxelGenerator:
    """Converts a slice of raw events into a multi-bin voxel grid on the GPU.

    Each event (x, y, polarity p, timestamp t) is bilinearly splatted across
    two adjacent temporal bins based on where its timestamp falls within the
    slice, using `index_add_` for a fully vectorized (no Python loop over
    events) scatter-accumulate. Polarity is mapped from {0, 1} to {-1, +1}
    so that ON/OFF events partially cancel rather than both contributing
    positively.
    """

    def __init__(self, height: int, width: int, device: torch.device):
        self.height = height
        self.width = width
        self.device = device
        self.frame_pixels = int(height * width)

    def to_voxel_grid_gpu(self, events: np.ndarray, num_bins: int = 3):
        voxel_grid = torch.zeros((num_bins, self.height, self.width), dtype=torch.float32, device=self.device)
        if len(events) == 0:
            return voxel_grid, 0.0

        voxel_start = time.perf_counter()

        x = torch.from_numpy(events["x"].astype(np.int64)).to(self.device, non_blocking=True)
        y = torch.from_numpy(events["y"].astype(np.int64)).to(self.device, non_blocking=True)
        p = torch.from_numpy(events["p"].astype(np.float32)).to(self.device, non_blocking=True)

        # Timestamps are cast via int64 -> float64 (NOT float32) before the
        # subtraction below. Metavision timestamps are absolute microsecond
        # counters that keep growing for the whole recording; float32 only
        # has exact integer precision up to ~16.7M, so on streams longer than
        # ~16-17s, `t_end - t_start` in float32 can lose enough precision to
        # silently corrupt bin assignment. float64 keeps this exact.
        t_raw = torch.from_numpy(events["t"].astype(np.int64)).to(self.device, non_blocking=True).to(torch.float64)

        t_start = t_raw[0]
        t_end = t_raw[-1]
        if t_end == t_start:
            # Degenerate slice (all events at the same timestamp) -- nothing
            # to interpolate; return an all-zero grid rather than dividing by 0.
            return voxel_grid, (time.perf_counter() - voxel_start) * 1000

        # Normalize each event's timestamp to a fractional bin index in
        # [0, num_bins - 1], then split its contribution between the two
        # neighboring integer bins in proportion to how close it falls to each
        # (linear/bilinear temporal interpolation).
        t_norm = (((t_raw - t_start) / (t_end - t_start)) * (num_bins - 1)).to(torch.float32)
        bin_idx = torch.floor(t_norm).long()

        weights_right = t_norm - bin_idx.float()
        weights_left = 1.0 - weights_right
        p_weights = 2.0 * p - 1.0  # polarity {0, 1} -> {-1, +1}

        spatial_offsets = y * self.width + x
        flat_grid = voxel_grid.view(-1)

        # Left-neighbor bin contribution.
        flat_indices_left = bin_idx * self.frame_pixels + spatial_offsets
        flat_grid.index_add_(0, flat_indices_left, p_weights * weights_left)

        # Right-neighbor bin contribution (clamped so events in the final
        # bin don't try to write past the last valid bin index).
        flat_indices_right = torch.clamp(bin_idx + 1, max=num_bins - 1) * self.frame_pixels + spatial_offsets
        flat_grid.index_add_(0, flat_indices_right, p_weights * weights_right)

        voxel_latency_ms = (time.perf_counter() - voxel_start) * 1000
        return voxel_grid, voxel_latency_ms


# --------------------------------------------------------------------------- #
# Detection pipeline
# --------------------------------------------------------------------------- #
class YOLOBenchmarkPipeline:
    """Loads a YOLO checkpoint, adapts it to N-channel voxel input, and runs
    raw (non-Ultralytics-wrapped) inference + manual NMS on voxel tensors.
    """

    def __init__(self, model_variant: str = "best.pt", input_channels: int = 3,
                 device: str = None, use_fp16: bool = True):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
        print(f"Target Device: {self.device}")

        # FP16 is only meaningful on CUDA; silently fall back to FP32 on CPU
        # rather than requiring the caller to know that.
        self.use_fp16 = use_fp16 and self.device.type != "cpu"

        if self.device.type != "cpu":
            self._device_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            print(f"Bound to GPU: {torch.cuda.get_device_name(self._device_index)}")
        else:
            self._device_index = None

        self.model = YOLO(model_variant)
        root_module = self.model.model

        # Capture number of classes from the loaded model so NMS always
        # matches this checkpoint rather than hardcoding a class count.
        self.nc = getattr(root_module, "nc", 3)

        target_layer_name, old_conv = self._find_first_conv2d(root_module)
        self._adapt_input_channels(root_module, target_layer_name, old_conv, input_channels)

        self.model.to(self.device)

        # BatchNorm folding (Conv+BN -> Conv) is a pure inference-speed
        # optimization that's safe in either precision, so it always runs.
        # Only the *weight dtype* conversion to FP16 is gated behind
        # `use_fp16`: on this pipeline's raw, non-image-like voxel input
        # (values well outside the usual 0-1 image range), full FP16 weight
        # conversion was found to saturate the classification head (every
        # detection reporting ~1.00 confidence). FP32 fixed it. Re-enable
        # FP16 only after re-validating confidence spread on your data.
        self.model.fuse()
        if self.use_fp16:
            self.model.model.half()
            print(f"FP16 inference enabled on {self.device}.")
        else:
            print(f"Running in FP32 on {self.device}.")

        self.padded_cache = None  # lazily-allocated, reused padded input buffer

    @staticmethod
    def _find_first_conv2d(root_module: torch.nn.Module):
        for name, module in root_module.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                return name, module
        raise RuntimeError("No Conv2d layer found.")

    @staticmethod
    def _recursive_setattr(root_module: torch.nn.Module, attr_path: str, value):
        parts = attr_path.split(".")
        for part in parts[:-1]:
            root_module = getattr(root_module, part)
        setattr(root_module, parts[-1], value)

    def _adapt_input_channels(self, root_module, target_layer_name, old_conv, input_channels):
        """Replace the model's first Conv2d if it doesn't already expect
        `input_channels` (e.g. a 3-channel COCO-pretrained stem being
        adapted to N-bin voxel input). Overlapping channels keep their
        pretrained weights; any extra new channels are initialized from the
        mean of the existing ones so the layer starts from a sane baseline
        rather than random noise.
        """
        if old_conv.in_channels == input_channels:
            return  # nothing to adapt

        assert old_conv.bias is None, (
            "Old conv layer contained a bias term that would be silently "
            "dropped by this channel-adaptation path."
        )

        new_conv = torch.nn.Conv2d(
            in_channels=input_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )

        with torch.no_grad():
            overlap = min(input_channels, old_conv.in_channels)
            new_conv.weight[:, :overlap, :, :] = old_conv.weight[:, :overlap, :, :]
            if input_channels > old_conv.in_channels:
                new_conv.weight[:, old_conv.in_channels:, :, :] = old_conv.weight.mean(
                    dim=1, keepdim=True
                ).expand(-1, input_channels - old_conv.in_channels, -1, -1)

        self._recursive_setattr(root_module, target_layer_name, new_conv)

    def synchronize_device(self):
        """Block until all queued CUDA work completes -- used to get
        accurate per-stage timing rather than measuring async dispatch time.
        """
        if self.device.type != "cpu":
            torch.cuda.synchronize(self._device_index)

    def pad_tensor_gpu(self, voxel_grid: torch.Tensor, pad_h: int = 1280, pad_w: int = 1280) -> torch.Tensor:
        """Zero-pad a native-resolution voxel grid into the fixed
        (pad_h, pad_w) canvas the model was trained on, corner-anchored
        (image occupies the top-left, padding fills bottom/right).

        The padded buffer is cached and reused across calls (zeroed in
        place) to avoid a fresh CUDA allocation every frame -- allocation
        churn is a common hidden cost in tight real-time loops.
        """
        c, h, w = voxel_grid.shape
        dtype = torch.float16 if self.use_fp16 else torch.float32

        if self.padded_cache is None or self.padded_cache.shape != (c, pad_h, pad_w):
            self.padded_cache = torch.zeros((c, pad_h, pad_w), dtype=dtype, device=self.device)
        else:
            self.padded_cache.zero_()

        self.padded_cache[:, :h, :w] = voxel_grid.to(dtype)

        # Matches train_test.py's preprocess_batch exactly: no image-style
        # 0-255/0-1 normalization -- only a NaN/Inf guard against corrupt
        # sensor data reaching the model.
        clean_tensor = torch.nan_to_num(self.padded_cache, nan=0.0, posinf=1.0, neginf=-1.0)
        return clean_tensor.unsqueeze(0)

    def execute_inference(self, tensor_input: torch.Tensor):
        """Raw forward pass on the underlying nn.Module.

        Deliberately bypasses Ultralytics' high-level `self.model(...)`
        predict() wrapper: that wrapper auto-normalizes any tensor input
        whose max exceeds 1.0 by dividing by 255 ("torch.Tensor inputs
        should be normalized 0.0-1.0 ... Dividing input by 255."). Since
        training never applies that normalization, going through the
        wrapper would silently reintroduce the exact mismatch
        `pad_tensor_gpu` is built to avoid.
        """
        with torch.inference_mode():
            return self.model.model(tensor_input)

    def decode_and_annotate(self, raw_predictions, voxel_grid_native: torch.Tensor,
                             pad_h: int = 1280, pad_w: int = 1280,
                             conf_thres: float = 0.25, iou_thres: float = 0.45) -> np.ndarray:
        """Run NMS on the raw model output, rescale boxes back to native
        sensor resolution, and draw them over an event-magnitude image.
        """
        # model.model(...)'s raw output is always [batch, 4+nc, anchors]
        # (channels-first) -- no transpose/orientation heuristic needed,
        # since we know the exact format coming out of the raw head.
        preds = raw_predictions[0] if isinstance(raw_predictions, (list, tuple)) else raw_predictions
        preds = preds.clone().float()

        results = non_max_suppression(preds, conf_thres=conf_thres, iou_thres=iou_thres, nc=self.nc)[0]

        # Build a viewable background frame from the event magnitude
        # (sum of |voxel value| across temporal bins), scaled to 0-255.
        magnitude = torch.abs(voxel_grid_native).sum(dim=0)
        max_val = magnitude.max()
        if max_val > 0:
            magnitude = magnitude * (255.0 / max_val)
        annotated_frame = cv2.cvtColor(magnitude.byte().cpu().numpy(), cv2.COLOR_GRAY2BGR)
        native_h, native_w = voxel_grid_native.shape[1:]

        if results is not None and len(results) > 0:
            # Rescale from the padded (pad_h, pad_w) canvas back to native
            # sensor resolution. Padding is corner-anchored zero-pad
            # (bottom/right only, matching train_test.py's F.pad), so
            # ratio=1.0 and pad=(0,0) -- NOT Ultralytics' default assumption
            # of centered/letterboxed padding.
            boxes_t = scale_boxes(
                (pad_h, pad_w), results[:, :4].clone(), (native_h, native_w),
                ratio_pad=((1.0, 1.0), (0, 0)),
            )
            boxes = boxes_t.int().cpu().numpy()
            scores = results[:, 4].cpu().numpy()
            classes = results[:, 5].int().cpu().numpy()
        else:
            boxes = np.zeros((0, 4), dtype=int)
            scores = np.zeros(0)
            classes = np.zeros(0, dtype=int)

        for (x1, y1, x2, y2), score, cls in zip(boxes, scores, classes):
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(native_w - 1, x2), min(native_h - 1, y2)

            # Drop degenerate/near-zero-area boxes (typically artifacts near
            # frame edges or padding boundaries) rather than rendering them.
            if (x2 - x1) < 5 or (y2 - y1) < 5:
                continue

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label_text = f"cls{cls} {score:.2f}"
            cv2.putText(
                annotated_frame, label_text, (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
            )

        return annotated_frame


# --------------------------------------------------------------------------- #
# Producer / consumer worker threads
# --------------------------------------------------------------------------- #
def raw_io_producer_worker(stream: EventDataLoader, io_queue: queue.Queue, stop_event: threading.Event):
    """Reads event slices off the (I/O-bound) stream and hands them to the
    main thread via `io_queue`. Runs in its own thread so slow disk/camera
    reads never stall GPU compute in the main loop.

    Uses a poll-with-timeout put (rather than an unbounded blocking put) so
    that if the consumer stops draining the queue after `stop_event` is
    set, this thread doesn't hang past its `join(timeout=...)` in __main__.
    """
    try:
        for event_slice in stream:
            if stop_event.is_set():
                break
            io_start = time.perf_counter()
            events_cp = np.copy(event_slice)
            io_latency_ms = (time.perf_counter() - io_start) * 1000

            while not stop_event.is_set():
                try:
                    io_queue.put((events_cp, io_latency_ms), block=True, timeout=0.1)
                    break
                except queue.Full:
                    continue
    except StopIteration:
        pass
    finally:
        io_queue.put(None)  # sentinel: tells the main loop the stream has ended


def visualization_consumer_worker(output_queue: queue.Queue, video_path: str,
                                   width: int, height: int, stop_event: threading.Event):
    """Writes annotated frames to disk and (optionally) displays them live.
    Runs in its own thread so video encoding / GUI rendering never blocks
    the main thread's inference loop.
    """
    video_writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))

    if not HEADLESS:
        window_name = "Event-Stream YOLO Detection (Live)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, width, height)

    try:
        while True:
            item = output_queue.get(block=True)
            if item is None:
                break
            annotated_frame = item
            if video_writer.isOpened():
                video_writer.write(annotated_frame)
            if not HEADLESS:
                cv2.imshow(window_name, annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stop_event.set()
                    break
    finally:
        video_writer.release()
        if not HEADLESS:
            cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    DATASET_PATH = "data/raw_data/data_2.raw"
    DELTA_T = 33333            # microseconds per event slice (~30 Hz)
    NUM_TEMPORAL_BINS = 3      # must match input_channels below and training

    # Fixed 1280x1280 canvas -- must match train_test.py's EventTrainingDataset
    # (imgsz=1280) exactly. NOT derived from sensor resolution: the sensor's
    # native frame sits zero-padded in the canvas's top-left corner.
    PAD_HEIGHT = 1280
    PAD_WIDTH = 1280

    # FP16 was found to saturate this model's classification head on raw
    # voxel input (see YOLOBenchmarkPipeline docstring / __init__ comments).
    # Keep False until re-validated; flip to True to test recovered GPU speed.
    USE_FP16 = False

    # NMS operating point. Lower conf_thres surfaces more (lower-confidence)
    # detections; lower iou_thres suppresses more aggressively when boxes
    # overlap. Defaults are a reasonable starting point -- tune against your
    # own precision/recall needs.
    CONF_THRES = 0.25
    IOU_THRES = 0.45

    stream = EventDataLoader(input_path=DATASET_PATH, delta_t=DELTA_T)

    detector = YOLOBenchmarkPipeline(model_variant="best.pt", input_channels=NUM_TEMPORAL_BINS, use_fp16=USE_FP16)
    generator = PyTorchGPUVoxelGenerator(stream.height, stream.width, detector.device)

    if detector.device.type != "cpu":
        print("Warming up accelerator...")
        dummy_dtype = torch.float16 if detector.use_fp16 else torch.float32
        dummy_warmup = torch.zeros(1, NUM_TEMPORAL_BINS, PAD_HEIGHT, PAD_WIDTH, dtype=dummy_dtype, device=detector.device)
        for _ in range(5):
            detector.execute_inference(dummy_warmup)
        detector.synchronize_device()
        print("Warm-up complete.\n")

    io_queue = queue.Queue(maxsize=32)
    output_queue = queue.Queue(maxsize=32)
    stop_event = threading.Event()

    producer_thread = threading.Thread(
        target=raw_io_producer_worker, args=(stream, io_queue, stop_event), daemon=True
    )
    producer_thread.start()

    consumer_thread = threading.Thread(
        target=visualization_consumer_worker,
        args=(output_queue, "yolo_event_output.mp4", stream.width, stream.height, stop_event),
        daemon=True,
    )
    consumer_thread.start()

    frame_idx = 0

    try:
        while not stop_event.is_set():
            queue_data = io_queue.get(block=True)
            if queue_data is None:
                break  # producer signaled end of stream

            event_slice, io_ms = queue_data
            if len(event_slice) == 0:
                continue  # empty slice: nothing to voxelize/infer on

            voxel_grid, voxel_gpu_ms = generator.to_voxel_grid_gpu(event_slice, num_bins=NUM_TEMPORAL_BINS)

            pad_start = time.perf_counter()
            input_tensor = detector.pad_tensor_gpu(voxel_grid, PAD_HEIGHT, PAD_WIDTH)
            pad_gpu_ms = (time.perf_counter() - pad_start) * 1000

            inference_start = time.perf_counter()
            prediction_result = detector.execute_inference(input_tensor)
            detector.synchronize_device()  # ensures yolo_ms reflects actual GPU compute, not async dispatch
            yolo_ms = (time.perf_counter() - inference_start) * 1000

            annotated_frame = detector.decode_and_annotate(
                prediction_result, voxel_grid,
                pad_h=PAD_HEIGHT, pad_w=PAD_WIDTH,
                conf_thres=CONF_THRES, iou_thres=IOU_THRES,
            )
            output_queue.put(annotated_frame)

            if frame_idx % 10 == 0:
                pure_compute = voxel_gpu_ms + pad_gpu_ms + yolo_ms
                wall_clock = io_ms + pure_compute
                c_fps = 1000.0 / pure_compute if pure_compute > 0 else 0.0
                s_fps = 1000.0 / wall_clock if wall_clock > 0 else 0.0

                print(
                    f"[Frame {frame_idx:04d}] "
                    f"Events: {len(event_slice):6d} | "
                    f"I/O: {io_ms:5.2f}ms | "
                    f"Voxel-GPU: {voxel_gpu_ms:5.2f}ms | "
                    f"Pad-GPU: {pad_gpu_ms:5.2f}ms | "
                    f"YOLO: {yolo_ms:6.2f}ms || "
                    f"Compute: {c_fps:5.1f} FPS | "
                    f"System: {s_fps:5.1f} FPS"
                )

            frame_idx += 1

    except KeyboardInterrupt:
        print("\nPipeline interrupted by user.")
    finally:
        stop_event.set()
        output_queue.put(None)
        producer_thread.join(timeout=1.0)
        consumer_thread.join(timeout=1.0)
        print("Pipeline shut down safely.")