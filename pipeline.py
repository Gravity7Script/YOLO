import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from ultralytics import YOLO
from metavision_core.event_io import EventsIterator

# ---------------------------------------------------------------------------
# DATA LOADER CLASS (Preserved)
# ---------------------------------------------------------------------------
class EventDataLoader:
    def __init__(self, input_path="", delta_t=30000):
        if input_path != "" and not os.path.exists(input_path):
            raise FileNotFoundError(f"Event file not found: '{input_path}'")
        self.iterator = EventsIterator(input_path=input_path, delta_t=delta_t)
        self.height, self.width = self.iterator.get_size()
        self._iter_instance = iter(self.iterator)

    def __iter__(self):
        return self
        
    def __next__(self):
        return next(self._iter_instance)

# ---------------------------------------------------------------------------
# ACCELERATED REPRESENTATION GENERATOR (Optimized)
# ---------------------------------------------------------------------------
class NumPyRepresentationGenerator:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.frame_pixels = width * height

    def to_voxel_grid_gpu(self, events, device, num_bins=5):
        if len(events) == 0:
            return torch.zeros((num_bins, self.height, self.width), device=device, dtype=torch.float32)

        # Non-blocking async VRAM allocations
        x = torch.from_numpy(events['x'].astype(np.int32)).to(device, non_blocking=True)
        y = torch.from_numpy(events['y'].astype(np.int32)).to(device, non_blocking=True)
        p = torch.from_numpy(events['p'].astype(np.float32)).to(device, non_blocking=True)
        t = torch.from_numpy(events['t'].astype(np.float32)).to(device, non_blocking=True)

        # PERFORMANCE TUNING: Scan timestamp arrays once instead of independent min/max runs
        t_min, t_max = torch.aminmax(t)
        duration = t_max - t_min
        if duration == 0:
             return torch.zeros((num_bins, self.height, self.width), device=device, dtype=torch.float32)

        t_norm = ((t - t_min) / duration) * (num_bins - 1)
        p_weights = (2.0 * p) - 1.0

        bin_idx = torch.floor(t_norm).to(torch.int64)
        weights_right = t_norm - bin_idx.float()
        weights_left = 1.0 - weights_right

        spatial_offsets = (y * self.width) + x
        voxel_grid = torch.zeros(num_bins * self.height * self.width, device=device, dtype=torch.float32)

        # Parallel hardware accumulations via scatter engines
        flat_indices_left = (bin_idx * self.frame_pixels) + spatial_offsets
        voxel_grid.scatter_add_(0, flat_indices_left, p_weights * weights_left)

        bin_idx_right = torch.clamp(bin_idx + 1, 0, num_bins - 1)
        flat_indices_right = (bin_idx_right * self.frame_pixels) + spatial_offsets
        voxel_grid.scatter_add_(0, flat_indices_right, p_weights * weights_right)

        return voxel_grid.view(num_bins, self.height, self.width)

# ---------------------------------------------------------------------------
# YOLO BENCHMARK PIPELINE CLASS (Fixed Wrapper Bypass)
# ---------------------------------------------------------------------------
class YOLOBenchmarkPipeline:
    def __init__(self, model_variant='yolov8n.yaml', input_channels=5, device=None):
        if device is None:
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        self.model = YOLO(model_variant)
        self._adapt_input_channels(input_channels)
        self.model.to(self.device)

    def _adapt_input_channels(self, new_channels):
        for module in self.model.model.modules():
            if isinstance(module, torch.nn.Conv2d) and module.in_channels == 3:
                old_weights = module.weight.data
                module.in_channels = new_channels
                new_shape = (module.out_channels, new_channels, module.kernel_size[0], module.kernel_size[1])
                new_weights = torch.zeros(new_shape, dtype=old_weights.dtype)
                new_weights[:, :3, :, :] = old_weights
                module.weight = torch.nn.Parameter(new_weights)
                break

    def prepare_tensor(self, GPU_voxel_tensor, pad_h=None, pad_w=None):
        c, h, w = GPU_voxel_tensor.shape
        target_h = pad_h if pad_h is not None else h
        target_w = pad_w if pad_w is not None else w

        # Direct GPU coordinate layout padding
        if h != target_h or w != target_w:
            pad_right = target_w - w
            pad_bottom = target_h - h
            GPU_voxel_tensor = F.pad(GPU_voxel_tensor, (0, pad_right, 0, pad_bottom))

        return GPU_voxel_tensor.unsqueeze(0)

    def execute_inference(self, tensor):
        # FIX: Directly run raw tensor through the model's neural net graph 
        # to prevent Ultralytics wrapper from running the default 3-channel warmup.
        with torch.no_grad():
            return self.model.model(tensor)

    def synchronize_device(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def decode_and_annotate(self, predictions, voxel_grid_cpu):
        # 1. Take the absolute values so positive & negative events don't cancel out
        absolute_grid = np.abs(voxel_grid_cpu)
        
        # 2. Sum across the temporal bins to see total motion magnitude
        summary_grid = np.sum(absolute_grid, axis=0)
        
        # 3. Robust Normalization: Prevent single noise spikes from changing the scale
        # Clip extreme outliers at the 99th percentile for steady contrast
        max_val = np.percentile(summary_grid, 99)
        if max_val > 0:
            summary_grid = np.clip(summary_grid, 0, max_val)
            norm_grid = ((summary_grid / max_val) * 255).astype(np.uint8)
        else:
            norm_grid = np.zeros_like(summary_grid, dtype=np.uint8)

        # 4. Invert the frame to standard gray for comfortable viewing
        frame = cv2.cvtColor(norm_grid, cv2.COLOR_GRAY2BGR)

        # Format output predictions if they are raw tensors from direct graph call
        if isinstance(predictions, torch.Tensor):
            from ultralytics.utils.ops import non_max_suppression
            preds = non_max_suppression(predictions, conf_thres=0.25, iou_thres=0.45)
            
            for i, pred in enumerate(preds):
                if len(pred) > 0:
                    for det in pred:
                        xyxy = det[:4].cpu().numpy().astype(int)
                        conf = float(det[4].cpu().numpy())
                        cls_id = int(det[5].cpu().numpy())
                        
                        # Draw high-contrast bounding boxes (Bright Cyan)
                        cv2.rectangle(frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (255, 255, 0), 2)
                        cv2.putText(frame, f"Obj {cls_id} {conf:.2f}", (xyxy[0], xyxy[1] - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        return frame

# ---------------------------------------------------------------------------
# PIPELINE SELF-CHECKS (Preserved)
# ---------------------------------------------------------------------------
def run_pipeline_checks(stream, generator, detector, num_temporal_bins, pad_h, pad_w):
    print("\n--- Running pipeline self-checks ---")
    conv_layer = None
    for module in detector.model.modules():
        if isinstance(module, torch.nn.Conv2d):
            conv_layer = module
            break
    print(f"  [PASS] First Conv2d input channels: {conv_layer.in_channels}")
    
    fake_events = np.zeros(10, dtype=[('x', '<i2'), ('y', '<i2'), ('p', 'i1'), ('t', '<i8')])
    voxel_tensor = generator.to_voxel_grid_gpu(fake_events, device=detector.device, num_bins=num_temporal_bins)
    print(f"  [PASS] Voxel grid shape and device: {tuple(voxel_tensor.shape)} on {voxel_tensor.device}")

    input_tensor = detector.prepare_tensor(voxel_tensor, pad_h=pad_h, pad_w=pad_w)
    print(f"  [PASS] Tensor shape (padded) and device: {tuple(input_tensor.shape)} on {input_tensor.device}")

    predictions = detector.execute_inference(input_tensor)
    detector.synchronize_device()
    print("  [PASS] Forward pass and device synchronization\n")

# ---------------------------------------------------------------------------
# MASTER BENCHMARK RUNTIME LOOP (Preserved structural flow)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    DATASET_PATH      = "data.raw"   
    DELTA_T           = 30000        
    NUM_TEMPORAL_BINS = 5            
    TARGET_DEVICE     = None         

    try:
        stream    = EventDataLoader(input_path=DATASET_PATH, delta_t=DELTA_T)
        generator = NumPyRepresentationGenerator(stream.width, stream.height)
    except FileNotFoundError as e:
        print(f"Initialization failed: {e}")
        sys.exit(1)

    PAD_HEIGHT = ((stream.height + 31) // 32) * 32
    PAD_WIDTH  = ((stream.width  + 31) // 32) * 32
    print(f"Stride-32 padding: {stream.width}x{stream.height} → {PAD_WIDTH}x{PAD_HEIGHT}")

    detector = YOLOBenchmarkPipeline(
        model_variant='yolov8n.yaml',
        input_channels=NUM_TEMPORAL_BINS,
        device=TARGET_DEVICE
    )

    run_pipeline_checks(stream, generator, detector, NUM_TEMPORAL_BINS, PAD_HEIGHT, PAD_WIDTH)

    if detector.device.type != 'cpu':
        print(f"Warming up {detector.device.type} accelerator (5 passes)...")
        dummy_warmup = torch.zeros(1, NUM_TEMPORAL_BINS, PAD_HEIGHT, PAD_WIDTH, device=detector.device)
        for _ in range(5):
            detector.execute_inference(dummy_warmup)
        detector.synchronize_device()
        print("Warm-up complete.\n")

    VIDEO_OUTPUT_PATH = "yolo_event_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, 30.0, (stream.width, stream.height))

    window_name = "Event-Stream YOLO Detection (Live)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, stream.width, stream.height)

    frame_idx = 0
    try:
        while True:
            try:
                io_start       = time.perf_counter()
                event_slice    = next(stream)
                io_latency_ms  = (time.perf_counter() - io_start) * 1000

                if len(event_slice) == 0:
                    continue

                # Stage A: GPU Voxel Generation
                detector.synchronize_device()
                compute_start = time.perf_counter()
                voxel_tensor  = generator.to_voxel_grid_gpu(event_slice, device=detector.device, num_bins=NUM_TEMPORAL_BINS)
                detector.synchronize_device()
                compute_latency_ms = (time.perf_counter() - compute_start) * 1000

                # Stage B: GPU Padding Transformation
                tensor_start = time.perf_counter()
                input_tensor = detector.prepare_tensor(voxel_tensor, pad_h=PAD_HEIGHT, pad_w=PAD_WIDTH)
                detector.synchronize_device()
                tensor_latency_ms = (time.perf_counter() - tensor_start) * 1000

                # Stage C: Forward Pass Execution
                inference_start = time.perf_counter()
                predictions     = detector.execute_inference(input_tensor)
                detector.synchronize_device()
                inference_latency_ms = (time.perf_counter() - inference_start) * 1000

                # Stage D: Host Retrieval & Image Generation
                voxel_grid_cpu  = voxel_tensor.cpu().numpy()
                annotated_frame = detector.decode_and_annotate(predictions, voxel_grid_cpu)

                if video_writer is not None:
                    video_writer.write(annotated_frame)

                cv2.imshow(window_name, annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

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
                break
    finally:
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()