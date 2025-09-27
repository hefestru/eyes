# Configuration file for Eye Detection Project
# Available models in the models/ directory
AVAILABLE_MODELS = {
    "yolov8n": "models/yolov8n-oiv7.pt",
    "yolo11n": "models/yolo11n_objects_detection.pt"
}

SELECTED_MODEL = "yolov8n"  # Selected model (change this to switch models) Options: "yolov8n", "yolo11n"
MODEL_PATH = AVAILABLE_MODELS[SELECTED_MODEL] # Get the model path

# =============================================================================
# CAMERA CONFIGURATION
# =============================================================================
# Processing scale for camera frames
# 0.25 = 25% of original size (4x faster)
# 0.5 = 50% of original size (2x faster) 
# 0.75 = 75% of original size (1.3x faster)
# 1.0 = Original size (no optimization)
PROCESSING_SCALE = 0.8

# =============================================================================
# DETECTION CONFIGURATION
# =============================================================================
# Confidence threshold for object detection (0.0 to 1.0)
CONFIDENCE_THRESHOLD = 0.5

# Debug mode
DEBUG_MODE = True