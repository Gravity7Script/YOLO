import torch
from benchmark_pipeline import YOLOBenchmarkPipeline

print("Initializing YOLOBenchmarkPipeline...")
# Pass model path or dataset path if required by your __init__ signature
pipeline = YOLOBenchmarkPipeline()

# Access the underlying PyTorch model module
model = pipeline.model.model if hasattr(pipeline.model, 'model') else pipeline.model
model.eval()

# Check device and dtype
device = next(model.parameters()).device
dtype = next(model.parameters()).dtype

print(f"Model loaded on device: {device} | Precision: {dtype}")

# Retrieve input channels and resolution from pipeline parameters or defaults
channels = getattr(pipeline, 'num_bins', 3) # e.g., 2, 5, or 10 polarity channels
height, width = 736, 1280

test_input = torch.randn(1, channels, height, width, device=device, dtype=dtype)

print("Executing test forward pass...")
with torch.no_grad():
    output = model(test_input)

print("\n--- FORWARD PASS SUCCESSFUL ---")
print("Output structure type:", type(output))
if isinstance(output, (list, tuple)):
    for i, item in enumerate(output):
        if isinstance(item, torch.Tensor):
            print(f"  Output feature map [{i}] shape:", item.shape)
else:
    print("  Output tensor shape:", output.shape)