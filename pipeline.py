import os
import sys
import time
import queue
import threading
import numpy as np
import torch

# Cleanly silence Qt font warning bugs
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.fonts.warning=false"
import cv2

from ultralytics import YOLO
from metavision_core.event_io import EventsIterator

HEADLESS = False  # Set to True to skip cv2.imshow completely for maximum training pipeline test speeds


class EventDataLoader:
    def __init__(self, input_path="", delta_t=33333):
        if input_path != "" and not os.path.exists(input_path):
            raise FileNotFoundError(f"Event file not found: '{input_path}'.")

        source_label = 'Live Camera' if input_path == '' else input_path
        print(f"Initializing OpenEB Stream. Source: {source_label}")

        self.iterator = EventsIterator(input_path=input_path, delta_t=delta_t)
        self.height, self.width = self.iterator.get_size()
        print(f"Sensor Resolution: {self.width}x{self.height} (width x height)")
        self._iter_instance = iter(self.iterator)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._iter_instance)


class PyTorchGPUVoxelGenerator:
    """
    HPC Optimized: Voxel grid accumulation computed entirely via parallel GPU hardware kernels.
    """
    def __init__(self, height, width, device):
        self.height = height
        self.width = width
        self.device = device
        self.frame_pixels = int(height * width)
        self.grid_size = None

    def to_voxel_grid_gpu(self, events, num_bins=5):
        if self.grid_size is None:
            self.grid_size = num_bins * self.height * self.width

        # Initialize the output grid directly in GPU VRAM
        voxel_grid = torch.zeros((num_bins, self.height, self.width), dtype=torch.float32, device=self.device)
        if len(events) == 0:
            return voxel_grid, 0.0

        voxel_start = time.perf_counter()

        # 1. Stream light raw event vectors to GPU instantly
        x = torch.from_numpy(events['x'].astype(np.int64)).to(self.device, non_blocking=True)
        y = torch.from_numpy(events['y'].astype(np.int64)).to(self.device, non_blocking=True)
        p = torch.from_numpy(events['p'].astype(np.float32)).to(self.device, non_blocking=True)
        t_raw = torch.from_numpy(events['t'].astype(np.float32)).to(self.device, non_blocking=True)

        t_start = t_raw[0]
        t_end = t_raw[-1]

        if t_end == t_start:
            return voxel_grid, (time.perf_counter() - voxel_start) * 1000

        # 2. Vectorized temporal interpolations
        t_norm = ((t_raw - t_start) / (t_end - t_start)) * (num_bins - 1)
        bin_idx = torch.floor(t_norm).long()
        
        weights_right = t_norm - bin_idx.float()
        weights_left = 1.0 - weights_right
        p_weights = 2.0 * p - 1.0

        spatial_offsets = y * self.width + x

        # 3. Parallel Hardware Index Accumulation
        flat_grid = voxel_grid.view(-1)

        flat_indices_left = bin_idx * self.frame_pixels + spatial_offsets
        flat_grid.put_(flat_indices_left, p_weights * weights_left, accumulate=True)

        flat_indices_right = torch.clamp(bin_idx + 1, max=num_bins - 1) * self.frame_pixels + spatial_offsets
        flat_grid.put_(flat_indices_right, p_weights * weights_right, accumulate=True)

        voxel_latency_ms = (time.perf_counter() - voxel_start) * 1000
        return voxel_grid, voxel_latency_ms


class YOLOBenchmarkPipeline:
    def __init__(self, model_variant='yolo11s.yaml', input_channels=5, device=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device is None else torch.device(device)
        print(f"Target Device: {self.device}")

        if self.device.type != 'cpu':
            self._device_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            print(f"Bound to: {torch.cuda.get_device_name(self._device_index)}")
        else:
            self._device_index = None

        self.model = YOLO(model_variant)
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

        with torch.no_grad():
            overlap = min(input_channels, old_conv.in_channels)
            new_conv.weight[:, :overlap, :, :] = old_conv.weight[:, :overlap, :, :]
            if input_channels > old_conv.in_channels:
                new_conv.weight[:, old_conv.in_channels:, :, :] = old_conv.weight.mean(dim=1, keepdim=True).expand(
                    -1, input_channels - old_conv.in_channels, -1, -1
                )

        self._recursive_setattr(root_module, target_layer_name, new_conv)
        self.model.to(self.device)
        
        # OPTIMIZATION 1 & 2: Fuse layers and convert to Half-Precision (FP16)
        if self.device.type != 'cpu':
            self.model.fuse() 
            self.model.model.half()
            
        print(f"Layer '{target_layer_name}' adapted to {input_channels} channels. FP16 Inference enabled.")
        
        # OPTIMIZATION 4: Pre-allocate padded tensor cache
        self.padded_cache = None

    def _find_first_conv2d(self, root_module, model_variant):
        for name, module in root_module.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                return name, module
        raise RuntimeError("No Conv2d layer found.")

    def _recursive_setattr(self, root_module, attr_path, value):
        parts = attr_path.split('.')
        for part in parts[:-1]:
            root_module = getattr(root_module, part)
        setattr(root_module, parts[-1], value)

    def synchronize_device(self):
        if self.device.type != 'cpu':
            torch.cuda.synchronize(self._device_index)

    def pad_tensor_gpu(self, voxel_grid, pad_h, pad_w):
        """ Pads stride-32 directly on the GPU using a cached tensor to save memory allocation overhead """
        c, h, w = voxel_grid.shape
        if h == pad_h and w == pad_w:
            return voxel_grid.unsqueeze(0)
            
        # Re-use memory cache instead of creating torch.zeros every frame
        if self.padded_cache is None or self.padded_cache.shape != (c, pad_h, pad_w):
            self.padded_cache = torch.zeros((c, pad_h, pad_w), dtype=torch.float32, device=self.device)
            
        self.padded_cache[:, :h, :w] = voxel_grid
        return self.padded_cache.unsqueeze(0)

    def execute_inference(self, tensor_input):
        # OPTIMIZATION 3: inference_mode is strictly faster than no_grad
        with torch.inference_mode():
            if self.device.type != 'cpu':
                tensor_input = tensor_input.half()
            return self.model.model(tensor_input)

    def decode_and_annotate(self, raw_predictions, voxel_grid_native, conf_thres=0.25, iou_thres=0.45):
        from ultralytics.utils.nms import non_max_suppression

        if isinstance(raw_predictions, dict):
            pred_tensor = raw_predictions.get('one2one', next(iter(raw_predictions.values())))
        else:
            pred_tensor = raw_predictions

        while isinstance(pred_tensor, (tuple, list)):
            pred_tensor = pred_tensor[0]

        # FIX: Clone the read-only inference tensor to make a writable copy for NMS
        pred_tensor = pred_tensor.clone()

        detections = non_max_suppression(pred_tensor, conf_thres=conf_thres, iou_thres=iou_thres)[0]

        # Convert back to standard visualization coordinates efficiently
        c, h, w = voxel_grid_native.shape
        magnitude = torch.abs(voxel_grid_native).sum(dim=0)
        max_val = magnitude.max()
        if max_val > 0:
            magnitude = magnitude * (255.0 / max_val)
        
        annotated_frame = cv2.cvtColor(magnitude.byte().cpu().numpy(), cv2.COLOR_GRAY2BGR)

        if detections is not None and len(detections) > 0:
            boxes = detections[:, :4].int().cpu().numpy()
            scores = detections[:, 4].cpu().numpy()
            classes = detections[:, 5].int().cpu().numpy()

            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    annotated_frame, f"cls{classes[i]} {scores[i]:.2f}", (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
                )
        return annotated_frame


# Background worker to stream disk chunks asynchronously
def raw_io_producer_worker(stream, io_queue, stop_event):
    try:
        for event_slice in stream:
            if stop_event.is_set():
                break
            io_start = time.perf_counter()
            events_cp = np.copy(event_slice)
            io_latency_ms = (time.perf_counter() - io_start) * 1000
            io_queue.put((events_cp, io_latency_ms), block=True)
    except StopIteration:
        pass
    finally:
        io_queue.put(None)


def visualization_consumer_worker(output_queue, video_path, width, height, stop_event):
    video_writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (width, height))
    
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
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    stop_event.set()
                    break
    finally:
        video_writer.release()
        if not HEADLESS:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    DATASET_PATH = "data_1.raw"
    DELTA_T = 30000
    NUM_TEMPORAL_BINS = 5

    stream = EventDataLoader(input_path=DATASET_PATH, delta_t=DELTA_T)
    
    PAD_HEIGHT = ((stream.height + 31) // 32) * 32
    PAD_WIDTH  = ((stream.width  + 31) // 32) * 32

    # Assuming you are testing your trained weights here:
    detector = YOLOBenchmarkPipeline(model_variant='yolo11s.pt', input_channels=NUM_TEMPORAL_BINS)
    generator = PyTorchGPUVoxelGenerator(stream.height, stream.width, detector.device)

    if detector.device.type != 'cpu':
        print("Warming up accelerator...")
        dummy_warmup = torch.zeros(1, NUM_TEMPORAL_BINS, PAD_HEIGHT, PAD_WIDTH, device=detector.device)
        for _ in range(5):
            detector.execute_inference(dummy_warmup)
        detector.synchronize_device()
        print("Warm-up complete.\n")

    io_queue = queue.Queue(maxsize=32)
    output_queue = queue.Queue(maxsize=32)
    stop_event = threading.Event()
    
    producer_thread = threading.Thread(target=raw_io_producer_worker, args=(stream, io_queue, stop_event), daemon=True)
    producer_thread.start()

    consumer_thread = threading.Thread(target=visualization_consumer_worker, args=(output_queue, "yolo_event_output.mp4", stream.width, stream.height, stop_event), daemon=True)
    consumer_thread.start()

    frame_idx = 0

    try:
        while not stop_event.is_set():
            queue_data = io_queue.get(block=True)
            if queue_data is None:
                break
                
            event_slice, io_ms = queue_data
            if len(event_slice) == 0:
                continue

            # Core GPU Voxel Processing Stage
            voxel_grid, voxel_gpu_ms = generator.to_voxel_grid_gpu(event_slice, num_bins=NUM_TEMPORAL_BINS)

            # Stride Padding on GPU
            pad_start = time.perf_counter()
            input_tensor = detector.pad_tensor_gpu(voxel_grid, PAD_HEIGHT, PAD_WIDTH)
            pad_gpu_ms = (time.perf_counter() - pad_start) * 1000

            # YOLO Forward Pass
            inference_start = time.perf_counter()
            predictions = detector.execute_inference(input_tensor)
            detector.synchronize_device()
            yolo_ms = (time.perf_counter() - inference_start) * 1000

            # Decode Bounding Boxes
            annotated_frame = detector.decode_and_annotate(predictions, voxel_grid)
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