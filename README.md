# Bedsores Detection AI System

Research prototype for detecting and outlining pressure injuries (bedsores) in camera images, using a local vision model (Gemma via Ollama) and a YOLO classifier.

**Made for a medical device.** Not clinically validated yet (expected clinical trials; end of 2026)

## Files
- `segment_local.py`: outlines a wound in one image using Gemma through Ollama
- `live_outline.py`: live camera view with YOLO presence checks and Gemma outlines

## Setup
1. Install Ollama and pull the vision model: `ollama pull gemma4:e4b`
2. Create a virtual environment and install packages:
   `pip3 install ultralytics huggingface_hub opencv-python pillow numpy requests`
3. Run a single image: `python3 segment_local.py yourimage.jpg`
4. Run live: `python3 live_outline.py`

The YOLO weights come from the Hugging Face repo `MrCzaro/Pressure_sore_classifier_YOLO`, which downloads automatically. Check that repo's license before reuse.
