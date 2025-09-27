from ultralytics import YOLO
import cv2
import os
from utils.traffic_light_analyzer import TrafficLightAnalyzer, analyze_traffic_lights
from utils.depthai_detector import DepthAIDetector, analyze_proximity
from config import *

# Load model from configuration
print(f"Loading YOLO model: {SELECTED_MODEL}")
print(f"Model path: {MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    print(f"Error: Model not found at {MODEL_PATH}")
    print("Make sure the model file is in the models/ directory")
    exit()
model = YOLO(MODEL_PATH)

# Initialize analyzers
traffic_analyzer = TrafficLightAnalyzer()
depthai_detector = DepthAIDetector()

# Initialize camera system (DepthAI or fallback)
print("Inicializando sistema de cámara...")
if not depthai_detector.initialize():
    print("Error: No se pudo inicializar ningún sistema de cámara")
    exit()

while True:
    # Get frame from camera system
    frame, depth_frame = depthai_detector.get_frame()
    if frame is None:
        break
    
    # Reducir tamaño del frame para procesamiento más rápido
    height, width = frame.shape[:2]
    new_width = int(width * PROCESSING_SCALE)
    new_height = int(height * PROCESSING_SCALE)
    frame = cv2.resize(frame, (new_width, new_height))
    
    # Convert BGR to RGB for YOLO processing
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detectar objetos
    results = model(rgb_frame, verbose=False)
    
    # Filter detections with confidence threshold
    if len(results[0].boxes) > 0:
        # Get indices of detections with confidence > threshold
        high_conf_indices = results[0].boxes.conf > CONFIDENCE_THRESHOLD
        
        # Filtrar boxes, conf, cls
        results[0].boxes = results[0].boxes[high_conf_indices]
    
    # Dibujar detecciones
    annotated_frame = results[0].plot()
    
    # Convert RGB to BGR for OpenCV display
    annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
    
    # Analyze traffic lights
    annotated_frame = analyze_traffic_lights(rgb_frame, results[0], annotated_frame, model, traffic_analyzer, PROCESSING_SCALE)
    
    # Analyze proximity and distance
    annotated_frame, proximity_analysis = analyze_proximity(annotated_frame, depth_frame, results[0].boxes, depthai_detector)
        
    # Show frame only in debug mode
    if DEBUG_MODE:
        cv2.imshow("Live Detection", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): # Exit with 'q' key
            break
    else:
        # In non-debug mode, just process without showing window. Add a small delay to prevent excessive CPU usage
        cv2.waitKey(1)

# Limpiar
depthai_detector.cleanup()
cv2.destroyAllWindows()
print("Proceso completado")
