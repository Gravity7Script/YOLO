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

HEADLESS = False  # Set to True to remove all UI overhead and gain extra FPS


class EventDataLoader:
    def __init__(self, input_path="", delta_t=30000):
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


class NumPyRepresentationGenerator:
    def __init__(self, height, width):
        self.height = height
        self.width = width
        self.frame_pixels = int(height * width)

    def to_voxel_grid(self, events, num_bins=5):
        voxel_grid = np.zeros((num_bins, self.height, self.width), dtype=np.float32)
        if len(events) == 0:
            return voxel_grid

        t_raw = events['t']
        t_start = t_raw.min()
        t_end   = t_raw.max()

        if t_end == t_start:
            return voxel_grid

        t_relative = (t_raw - t_start).astype(np.float32)
        duration   = float(t_end - t_start)

        x = events['x'].astype(np.int32)
        y = events['y'].astype(np.int32)
        p_weights = (2.0 * events['p'].astype(np.float32) - 1.0)

        t_norm = (t_relative / duration) * (num_bins - 1)
        bin_idx       = np.floor(t_norm).astype(np.int32)
        weights_right = (t_norm - bin_idx).astype(np.float32)
        weights_left  = (1.0 - weights_right).astype(np.float32)

        spatial_offsets = y * self.width + x
        flat_grid = voxel_grid.ravel()

        flat_indices_left = bin_idx * self.frame_pixels + spatial_offsets
        flat_grid += np.bincount(
            flat_indices_left,
            weights=p_weights * weights_left,
            minlength=voxel_grid.size
        ).astype(np.float32)

        flat_indices_right = (
            np.clip(bin_idx + 1, 0, num_bins - 1) * self.frame_pixels + spatial_offsets
        )
        flat_grid += np.bincount(
            flat_indices_right,
            weights=p_weights * weights_right,
            minlength=voxel_grid.size
        ).astype(np.float32)

        return voxel_grid


class YOLOBenchmarkPipeline:
    def __init__(self, model_variant='yolov8n.yaml', input_channels=5, device=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device is None else torch.device(device)
        print(f"Target Device: {self.device}")

        if self.device.type != 'cpu':
            self._device_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            try:
                print(f"Bound to: {torch.cuda.get_device_name(self._device_index)}")
            except Exception:
                print("Bound to hardware accelerator.")
        else:
            self._device_index = None

        hpc_backend = "ROCm/HIP (AMD)" if (hasattr(torch.version, 'hip') and torch.version.hip) else "CUDA (NVIDIA)"
        print(f"PyTorch backend: {hpc_backend}")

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
        print(f"Layer '{target_layer_name}' adapted to {input_channels} channels.")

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
            try:
                torch.cuda.synchronize(self._device_index)
            except Exception:
                pass

    def prepare_tensor(self, numpy_representation, pad_h=None, pad_w=None):
        c, h, w = numpy_representation.shape
        target_h = pad_h if pad_h is not None else h
        target_w = pad_w if pad_w is not None else w

        if h != target_h or w != target_w:
            padded = np.zeros((c, target_h, target_w), dtype=np.float32)
            padded[:, :h, :w] = numpy_representation
            numpy_representation = padded

        # DO NOT call .copy() here — use fast direct pinning to non_blocking
        tensor = torch.from_numpy(numpy_representation).to(self.device, non_blocking=True)
        return tensor.unsqueeze(0)

    def execute_inference(self, tensor_input):
        with torch.no_grad():
            return self.model.model(tensor_input)

    def decode_and_annotate(self, raw_predictions, voxel_grid_native, conf_thres=0.25, iou_thres=0.45):
        from ultralytics.utils.nms import non_max_suppression

        if isinstance(raw_predictions, dict):
            pred_tensor = raw_predictions.get('one2one', next(iter(raw_predictions.values())))
        else:
            pred_tensor = raw_predictions

        while isinstance(pred_tensor, (tuple, list)):
            pred_tensor = pred_tensor[0]

        detections = non_max_suppression(pred_tensor, conf_thres=conf_thres, iou_thres=iou_thres)[0]

        c, h, w = voxel_grid_native.shape
        magnitude = np.abs(voxel_grid_native).sum(axis=0)
        max_val = magnitude.max()
        if max_val > 0:
            magnitude = (magnitude / max_val * 255.0)
        annotated_frame = cv2.cvtColor(magnitude.astype(np.uint8), cv2.COLOR_GRAY2BGR)

        # Slice coordinates on GPU first to prevent thread blocking during CPU transfer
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


# Background worker function to keep the voxel data pre-computed and queued
def event_producer_worker(stream, generator, num_bins, data_queue, stop_event):
    try:
        for event_slice in stream:
            if stop_event.is_set():
                break
            if len(event_slice) == 0:
                continue
            
            # Generate the voxel representation on the background CPU thread
            voxel_grid = generator.to_voxel_grid(event_slice, num_bins=num_bins)
            
            # Push into queue (block if the queue gets too full to avoid leaking RAM)
            data_queue.put((voxel_grid, len(event_slice)), block=True, timeout=None)
    except StopIteration:
        pass
    finally:
        data_queue.put(None)  # Sentinel to tell main thread we are done


if __name__ == "__main__":
    DATASET_PATH = "data.raw"
    DELTA_T = 30000
    NUM_TEMPORAL_BINS = 5

    stream = EventDataLoader(input_path=DATASET_PATH, delta_t=DELTA_T)
    generator = NumPyRepresentationGenerator(stream.height, stream.width)

    PAD_HEIGHT = ((stream.height + 31) // 32) * 32
    PAD_WIDTH  = ((stream.width  + 31) // 32) * 32

    detector = YOLOBenchmarkPipeline(model_variant='yolov8n.yaml', input_channels=NUM_TEMPORAL_BINS)

    if detector.device.type != 'cpu':
        print("Warming up accelerator...")
        dummy_warmup = torch.zeros(1, NUM_TEMPORAL_BINS, PAD_HEIGHT, PAD_WIDTH, device=detector.device)
        for _ in range(5):
            detector.execute_inference(dummy_warmup)
        detector.synchronize_device()
        print("Warm-up complete.\n")

    VIDEO_OUTPUT_PATH = "yolo_event_output.mp4"
    video_writer = cv2.VideoWriter(VIDEO_OUTPUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (stream.width, stream.height))

    if not HEADLESS:
        window_name = "Event-Stream YOLO Detection (Live)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, stream.width, stream.height)

    # Setup the Asynchronous Double-Buffer Queue
    data_queue = queue.Queue(maxsize=32)
    stop_event = threading.Event()
    
    # Start the background CPU worker thread
    producer_thread = threading.Thread(
        target=event_producer_worker,
        args=(stream, generator, NUM_TEMPORAL_BINS, data_queue, stop_event),
        daemon=True
    )
    producer_thread.start()

    frame_idx = 0
    pipeline_start_time = time.perf_counter()

    try:
        while True:
            try:
                # Get pre-computed data from the background thread instantly
                queue_start = time.perf_counter()
                queue_data = data_queue.get(block=True, timeout=5.0)
                
                if queue_data is None:  # Check for end of stream sentinel
                    break
                    
                voxel_grid, num_events = queue_data

                # Perform GPU upload and Inference
                tensor_start = time.perf_counter()
                input_tensor = detector.prepare_tensor(voxel_grid, pad_h=PAD_HEIGHT, pad_w=PAD_WIDTH)
                tensor_latency_ms = (time.perf_counter() - tensor_start) * 1000

                inference_start = time.perf_counter()
                predictions = detector.execute_inference(input_tensor)
                detector.synchronize_device()
                inference_latency_ms = (time.perf_counter() - inference_start) * 1000

                # Frame annotations
                annotated_frame = detector.decode_and_annotate(predictions, voxel_grid)

                if video_writer.isOpened():
                    video_writer.write(annotated_frame)

                if not HEADLESS:
                    cv2.imshow(window_name, annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        stop_event.set()
                        break

                if frame_idx % 10 == 0:
                    # Pure Compute loops only track what is happening sequentially on the GPU thread now!
                    pure_compute = tensor_latency_ms + inference_latency_ms
                    print(f"[Frame {frame_idx:04d}] Compute FPS: {1000.0/pure_compute:5.1f} | YOLO: {inference_latency_ms:5.2f}ms")

                frame_idx += 1
            except queue.Empty:
                print("Stream timed out or ended.")
                break
    except KeyboardInterrupt:
        print("\nStopped by user.")
        stop_event.set()
    finally:
        stop_event.set()
        producer_thread.join(timeout=1.0)
        video_writer.release()
        if not HEADLESS:
            cv2.destroyAllWindows()
        print("Pipeline shut down safely.")