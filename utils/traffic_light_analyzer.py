import cv2
import numpy as np
from typing import Tuple, Optional
from config import DEBUG_MODE

TRAFFIC_LIGHT_KEYWORDS = ['traffic', 'light']

class TrafficLightAnalyzer:
    """
    Analyzes traffic light colors from detected bounding boxes.
    """
    
    def __init__(self):
        # Define color ranges in HSV for better color detection
        self.color_ranges = {
            'red': [
                (np.array([0, 120, 70]), np.array([10, 255, 255])),  # Red range 1
                (np.array([170, 120, 70]), np.array([180, 255, 255]))  # Red range 2
            ],
            'yellow': [
                (np.array([20, 100, 100]), np.array([30, 255, 255]))
            ],
            'green': [
                (np.array([40, 50, 50]), np.array([80, 255, 255]))
            ]
        }
    
    def extract_traffic_light_region(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Extract the traffic light region from the frame using bounding box coordinates.
        
        Args:
            frame: Input frame
            bbox: Bounding box coordinates (x1, y1, x2, y2)
            
        Returns:
            Cropped region containing the traffic light
        """
        x1, y1, x2, y2 = bbox
        # Ensure coordinates are within frame bounds
        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(frame.shape[1], int(x2))
        y2 = min(frame.shape[0], int(y2))
        
        return frame[y1:y2, x1:x2]
    
    def detect_dominant_color(self, region: np.ndarray) -> str:
        """
        Detect the dominant color in the traffic light region.
        
        Args:
            region: Cropped region containing the traffic light
            
        Returns:
            Detected color ('red', 'yellow', 'green', or 'unknown')
        """
        if region.size == 0:
            return 'unknown'
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        
        # Calculate color scores for each color
        color_scores = {}
        
        for color_name, ranges in self.color_ranges.items():
            total_pixels = 0
            for lower, upper in ranges:
                mask = cv2.inRange(hsv, lower, upper)
                total_pixels += cv2.countNonZero(mask)
            color_scores[color_name] = total_pixels
        
        # Find the color with the highest score
        if not color_scores or max(color_scores.values()) < 50:  # Minimum threshold
            return 'unknown'
        
        dominant_color = max(color_scores, key=color_scores.get)
        return dominant_color
    
    def analyze_traffic_light(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> dict:
        """
        Analyze a traffic light and return its state.
        
        Args:
            frame: Input frame
            bbox: Bounding box coordinates (x1, y1, x2, y2)
            
        Returns:
            Dictionary containing analysis results
        """
        # Extract traffic light region
        region = self.extract_traffic_light_region(frame, bbox)
        
        if region.size == 0:
            return {
                'color': 'unknown',
                'confidence': 0.0,
                'region_size': 0
            }
        
        # Detect dominant color
        detected_color = self.detect_dominant_color(region)
        
        # Calculate confidence based on region size and color strength
        region_area = region.shape[0] * region.shape[1]
        confidence = min(1.0, region_area / 1000.0)  # Normalize confidence
        
        return {
            'color': detected_color,
            'confidence': confidence,
            'region_size': region_area
        }
    
    def draw_traffic_light_analysis(self, frame: np.ndarray, bbox: Tuple[int, int, int, int], 
                                  analysis: dict) -> np.ndarray:
        """
        Draw traffic light analysis results on the frame.
        
        Args:
            frame: Input frame
            bbox: Bounding box coordinates (x1, y1, x2, y2)
            analysis: Analysis results from analyze_traffic_light
            
        Returns:
            Frame with analysis annotations
        """
        x1, y1, x2, y2 = bbox
        color = analysis['color']
        confidence = analysis['confidence']
        
        # Choose color for annotation based on detected traffic light color
        annotation_color = {
            'red': (0, 0, 255),      # Red in BGR
            'yellow': (0, 255, 255), # Yellow in BGR
            'green': (0, 255, 0),    # Green in BGR
            'unknown': (128, 128, 128)  # Gray for unknown
        }.get(color, (128, 128, 128))
        
        # Draw bounding box
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), annotation_color, 2)
        
        # Draw label
        label = f"Traffic Light: {color.upper()}"
        confidence_text = f"Conf: {confidence:.2f}"
        
        # Calculate text position
        text_x = int(x1)
        text_y = int(y1) - 10 if int(y1) - 10 > 10 else int(y1) + 20
        
        # Draw background rectangle for text
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (text_x, text_y - text_height - 5), 
                     (text_x + text_width, text_y + 5), annotation_color, -1)
        
        # Draw text
        cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw confidence below the main label
        cv2.putText(frame, confidence_text, (text_x, text_y + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return frame

def analyze_traffic_lights(frame, results, annotated_frame, model, traffic_analyzer, scale_factor):
    """Analyze and annotate traffic lights in the frame."""
    if len(results.boxes) > 0:
        for box in results.boxes:
            class_name = model.names[int(box.cls[0])]
            # Use configurable keywords to detect traffic lights
            if any(keyword in class_name.lower() for keyword in TRAFFIC_LIGHT_KEYWORDS):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                # Escalar coordenadas de vuelta al tamaño original para visualización
                scale_back = 1.0 / scale_factor
                x1, y1, x2, y2 = x1 * scale_back, y1 * scale_back, x2 * scale_back, y2 * scale_back
                analysis = traffic_analyzer.analyze_traffic_light(frame, (x1, y1, x2, y2))
                annotated_frame = traffic_analyzer.draw_traffic_light_analysis(annotated_frame, (x1, y1, x2, y2), analysis)
                if DEBUG_MODE:
                    print(f"Traffic Light: {analysis['color'].upper()} (conf: {analysis['confidence']:.2f})")
    return annotated_frame
