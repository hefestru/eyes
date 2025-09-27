import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any
import depthai as dai
import threading
import time

class DepthAIDetector:
    """
    DepthAI detector for distance measurement and proximity warnings.
    Falls back gracefully to webcam if DepthAI camera is not available.
    """
    
    def __init__(self):
        self.pipeline = None
        self.device = None
        self.depth_queue = None
        self.rgb_queue = None
        self.is_initialized = False
        self.fallback_mode = False
        self.webcam = None
        
        # Distance thresholds (in meters)
        self.CLOSE_DISTANCE = 1.0  # 1 meter
        self.WARNING_DISTANCE = 2.0  # 2 meters
        
    def initialize(self) -> bool:
        """
        Initialize DepthAI camera or fallback to webcam.
        
        Returns:
            bool: True if camera initialized successfully, False otherwise
        """
        try:
            # Try to initialize DepthAI first
            if self._initialize_depthai():
                print("✓ DepthAI camera initialized successfully")
                return True
        except Exception as e:
            print(f"DepthAI initialization failed: {e}")
        
        # Fallback to webcam
        try:
            if self._initialize_webcam():
                print("✓ Fallback to webcam initialized successfully")
                self.fallback_mode = True
                return True
        except Exception as e:
            print(f"Webcam initialization failed: {e}")
        
        return False
    
    def _initialize_depthai(self) -> bool:
        """Initialize DepthAI camera pipeline."""
        # Create pipeline
        self.pipeline = dai.Pipeline()
        
        # Define sources and outputs
        cam_rgb = self.pipeline.create(dai.node.ColorCamera)
        cam_rgb.setPreviewSize(640, 480)
        cam_rgb.setInterleaved(False)
        cam_rgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.RGB)
        
        # Create depth source
        mono_left = self.pipeline.create(dai.node.MonoCamera)
        mono_right = self.pipeline.create(dai.node.MonoCamera)
        mono_left.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        mono_left.setBoardSocket(dai.CameraBoardSocket.LEFT)
        mono_right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        mono_right.setBoardSocket(dai.CameraBoardSocket.RIGHT)
        
        # Create depth node
        stereo = self.pipeline.create(dai.node.StereoDepth)
        stereo.setDefaultProfilePreset(dai.StereoDepthProperties.PresetMode.HIGH_ACCURACY)
        stereo.initialConfig.setMedianFilter(dai.MedianFilter.KERNEL_7x7)
        stereo.setLeftRightCheck(True)
        stereo.setExtendedDisparity(False)
        stereo.setSubpixel(False)
        
        # Create outputs
        xout_rgb = self.pipeline.create(dai.node.XLinkOut)
        xout_rgb.setStreamName("rgb")
        xout_depth = self.pipeline.create(dai.node.XLinkOut)
        xout_depth.setStreamName("depth")
        
        # Link nodes
        cam_rgb.preview.link(xout_rgb.input)
        mono_left.out.link(stereo.left)
        mono_right.out.link(stereo.right)
        stereo.depth.link(xout_depth.input)
        
        # Connect to device
        self.device = dai.Device(self.pipeline)
        self.rgb_queue = self.device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        self.depth_queue = self.device.getOutputQueue(name="depth", maxSize=4, blocking=False)
        
        self.is_initialized = True
        return True
    
    def _initialize_webcam(self) -> bool:
        """Initialize webcam as fallback."""
        self.webcam = cv2.VideoCapture(0)
        if not self.webcam.isOpened():
            return False
        self.is_initialized = True
        return True
    
    def get_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Get RGB frame and depth data.
        
        Returns:
            Tuple of (rgb_frame, depth_frame) or (None, None) if failed
        """
        if not self.is_initialized:
            return None, None
        
        if self.fallback_mode:
            return self._get_webcam_frame()
        else:
            return self._get_depthai_frame()
    
    def _get_depthai_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get frame from DepthAI camera."""
        try:
            rgb_data = self.rgb_queue.get()
            depth_data = self.depth_queue.get()
            
            if rgb_data is None or depth_data is None:
                return None, None
            
            rgb_frame = rgb_data.getCvFrame()
            depth_frame = depth_data.getCvFrame()
            
            # DepthAI returns RGB, convert to BGR for OpenCV display
            bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            
            return bgr_frame, depth_frame
        except Exception as e:
            print(f"Error getting DepthAI frame: {e}")
            return None, None
    
    def _get_webcam_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get frame from webcam (no depth data available)."""
        try:
            ret, frame = self.webcam.read()
            if not ret:
                return None, None
            
            # Webcam already returns BGR format, no conversion needed
            return frame, None
        except Exception as e:
            print(f"Error getting webcam frame: {e}")
            return None, None
    
    def analyze_proximity(self, depth_frame: Optional[np.ndarray], 
                         detection_boxes: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Analyze proximity of objects in the scene.
        
        Args:
            depth_frame: Depth frame from camera
            detection_boxes: Bounding boxes from object detection
            
        Returns:
            Dictionary with proximity analysis results
        """
        if depth_frame is None:
            return {
                'has_depth': False,
                'closest_distance': None,
                'warning_level': 'no_depth',
                'message': 'No depth data available'
            }
        
        # Calculate median depth in the center region
        h, w = depth_frame.shape
        center_h, center_w = h // 2, w // 2
        region_size = min(h, w) // 4
        
        # Extract center region
        y1 = max(0, center_h - region_size)
        y2 = min(h, center_h + region_size)
        x1 = max(0, center_w - region_size)
        x2 = min(w, center_w + region_size)
        
        center_region = depth_frame[y1:y2, x1:x2]
        
        # Filter out invalid depth values (0 or very large values)
        valid_depths = center_region[center_region > 0]
        valid_depths = valid_depths[valid_depths < 10000]  # Remove unrealistic values
        
        if len(valid_depths) == 0:
            return {
                'has_depth': True,
                'closest_distance': None,
                'warning_level': 'no_data',
                'message': 'No valid depth data in center region'
            }
        
        # Calculate median distance (more robust than mean)
        median_distance = np.median(valid_depths) / 1000.0  # Convert mm to meters
        
        # Determine warning level
        if median_distance < self.CLOSE_DISTANCE:
            warning_level = 'danger'
            message = f'¡PELIGRO! Objeto muy cerca: {median_distance:.1f}m'
        elif median_distance < self.WARNING_DISTANCE:
            warning_level = 'warning'
            message = f'Advertencia: Objeto cerca: {median_distance:.1f}m'
        else:
            warning_level = 'safe'
            message = f'Camino despejado: {median_distance:.1f}m'
        
        return {
            'has_depth': True,
            'closest_distance': median_distance,
            'warning_level': warning_level,
            'message': message,
            'center_region': (x1, y1, x2, y2)
        }
    
    def draw_proximity_analysis(self, frame: np.ndarray, analysis: Dict[str, Any]) -> np.ndarray:
        """
        Draw proximity analysis on the frame.
        
        Args:
            frame: Input frame
            analysis: Analysis results from analyze_proximity
            
        Returns:
            Frame with proximity annotations
        """
        if not analysis['has_depth']:
            # Show no depth data message
            cv2.putText(frame, "Sin datos de profundidad", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return frame
        
        # Choose color based on warning level
        color_map = {
            'danger': (0, 0, 255),      # Red
            'warning': (0, 165, 255),   # Orange
            'safe': (0, 255, 0),        # Green
            'no_data': (128, 128, 128)  # Gray
        }
        
        color = color_map.get(analysis['warning_level'], (128, 128, 128))
        
        # Draw center region rectangle
        if 'center_region' in analysis:
            x1, y1, x2, y2 = analysis['center_region']
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw warning message
        message = analysis['message']
        cv2.putText(frame, message, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Draw distance info
        if analysis['closest_distance'] is not None:
            distance_text = f"Distancia: {analysis['closest_distance']:.1f}m"
            cv2.putText(frame, distance_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return frame
    
    def cleanup(self):
        """Clean up resources."""
        if self.device:
            self.device.close()
        if self.webcam:
            self.webcam.release()
        self.is_initialized = False

def analyze_proximity(frame: np.ndarray, depth_frame: Optional[np.ndarray], 
                     detection_boxes: Optional[np.ndarray] = None, 
                     depthai_detector: Optional[DepthAIDetector] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Analyze proximity and draw results on frame.
    
    Args:
        frame: Input frame
        depth_frame: Depth frame (None if not available)
        detection_boxes: Detection bounding boxes
        depthai_detector: DepthAI detector instance
        
    Returns:
        Tuple of (annotated_frame, analysis_results)
    """
    if depthai_detector is None:
        return frame, {'has_depth': False, 'warning_level': 'no_detector'}
    
    analysis = depthai_detector.analyze_proximity(depth_frame, detection_boxes)
    annotated_frame = depthai_detector.draw_proximity_analysis(frame, analysis)
    
    return annotated_frame, analysis
