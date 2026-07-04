# Project Lettuce - CNN Build Pipeline

Commercial-grade computer vision system for scanning lettuce plants, detecting diseased or deficient leaves, identifying multi-occurring conditions, and recommending corrective actions.

## Architecture

This system uses a **two-stage** real-time inference pipeline:

1. **Stage 1 (Segmentation):** Uses YOLO-seg (Ultralytics) to isolate individual leaves in a frame, avoiding single-label classification on complex multi-leaf plant structures.
2. **Stage 2 (Diagnosis):** Processes individual leaf crops through a fine-tuned ConvNeXt-V2 multi-label classifier.

### Key Features
- **Multi-Label Classification:** Identifies co-occurring conditions (e.g., Nitrogen Deficiency + Downy Mildew on the same leaf) using Multi-Label Focal Loss.
- **Open-Set / Unknown Detection:** Uses Energy-based OOD scoring to flag novel diseases not seen in training.
- **Deterministic Remediation Engine:** Maps predictions to verifiable hydroponic adjustments (pH, EC, humidity) via an auditable rules engine.
- **Explainability:** Applies Grad-CAM overlays per condition to visually indicate symptomatic areas.

## Directory Structure
- `/src`: Contains the training scripts (`train.py`) and model training implementations.
- `/models`: Contains PyTorch model definitions for Segmentation (YOLO) and Diagnosis (ConvNeXt-V2).
- `/utils`: Contains the rules-based remediation engine and Grad-CAM explainability logic.
- `/pipeline`: The `main.py` tying the pipeline components into a cohesive inference module.
- `/data`: Placeholder for local datasets and exemplar replay buffers for Continual Learning.
- `/tests`: Placeholder for unit and integration tests.

## Setup

### Using Docker (Recommended)
You can easily set up the environment using Docker. Ensure Docker is installed on your machine.

1. Build the Docker image:
```bash
docker build -t lettuce-pipeline .
```

2. Run the Docker container:
```bash
docker run --gpus all -it lettuce-pipeline
```
*(Note: Remove `--gpus all` if you are running on a CPU-only machine)*

### Local Setup (Using pip)
Alternatively, you can install the dependencies locally:

```bash
pip install -r requirements.txt
```

## Running the Pipeline

```python
import cv2
from pipeline.main import LettucePipeline

# Initialize the pipeline
pipeline = LettucePipeline(device='cuda')

# Read an image from the camera feed
frame = cv2.imread('sample_lettuce_plant.jpg')

# Process the frame
sensor_data = {"pH": 6.2, "humidity": 80} # Optional sensor data
report = pipeline.run_inference(frame, sensor_data=sensor_data)

print(report)
```

## Future Work (Continual Learning)
This pipeline supports Rehearsal Replay + Knowledge Distillation out of the box due to the multi-label focal loss setup and the explicit OOD handling which queues images for human labeling.
