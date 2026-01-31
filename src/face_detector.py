"""
Face Detection Module using OpenCV DNN
Uses pre-trained Caffe model for accurate face detection
"""

import cv2
import numpy as np
from pathlib import Path


class FaceDetector:
    """OpenCV DNN-based face detector with multi-face support"""
    
    def __init__(self, confidence_threshold: float = 0.5):
        """
        Initialize the face detector with pre-trained model
        
        Args:
            confidence_threshold: Minimum confidence for detection (0-1)
        """
        self.confidence_threshold = confidence_threshold
        self.net = None
        self._load_model()
    
    def _load_model(self):
        """Load the pre-trained Caffe model for face detection"""
        model_dir = Path(__file__).parent.parent / "models"
        prototxt_path = model_dir / "deploy.prototxt"
        caffemodel_path = model_dir / "res10_300x300_ssd_iter_140000.caffemodel"
        
        if not prototxt_path.exists() or not caffemodel_path.exists():
            raise FileNotFoundError(
                f"Model files not found. Please download:\n"
                f"  - deploy.prototxt\n"
                f"  - res10_300x300_ssd_iter_140000.caffemodel\n"
                f"Place them in: {model_dir}"
            )
        
        self.net = cv2.dnn.readNetFromCaffe(
            str(prototxt_path), 
            str(caffemodel_path)
        )
        
        # Use GPU if available
        if cv2.cuda.getCudaEnabledDeviceCount() > 0:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
    
    def detect_faces(self, frame: np.ndarray) -> list[dict]:
        """
        Detect faces in a frame/image
        
        Args:
            frame: BGR image as numpy array
            
        Returns:
            List of detected faces with bounding boxes and confidence
            [{"box": (x, y, w, h), "confidence": float}, ...]
        """
        if frame is None or frame.size == 0:
            return []
        
        h, w = frame.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )
        
        # Forward pass through network
        self.net.setInput(blob)
        detections = self.net.forward()
        
        faces = []
        
        # Process detections
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > self.confidence_threshold:
                # Get bounding box coordinates
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype("int")
                
                # Ensure coordinates are within frame bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)
                
                faces.append({
                    "box": (x1, y1, x2 - x1, y2 - y1),  # (x, y, w, h)
                    "confidence": float(confidence),
                    "coords": (x1, y1, x2, y2)  # For face_recognition compatibility
                })
        
        return faces
    
    def detect_and_draw(self, frame: np.ndarray, labels: list[str] = None) -> np.ndarray:
        """
        Detect faces and draw bounding boxes with labels
        
        Args:
            frame: BGR image as numpy array
            labels: Optional list of labels for each detected face
            
        Returns:
            Frame with drawn bounding boxes and labels
        """
        result = frame.copy()
        faces = self.detect_faces(frame)
        
        for i, face in enumerate(faces):
            x, y, w, h = face["box"]
            confidence = face["confidence"]
            
            # Draw bounding box
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Prepare label
            if labels and i < len(labels):
                label = labels[i]
            else:
                label = f"Face {confidence:.0%}"
            
            # Draw label background
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(
                result, 
                (x, y - 25), 
                (x + label_size[0] + 10, y), 
                (0, 255, 0), 
                -1
            )
            
            # Draw label text
            cv2.putText(
                result, 
                label, 
                (x + 5, y - 8), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, 
                (0, 0, 0), 
                2
            )
        
        return result
    
    def extract_face_regions(self, frame: np.ndarray, padding: int = 20) -> list[np.ndarray]:
        """
        Extract face regions from frame
        
        Args:
            frame: BGR image as numpy array
            padding: Extra pixels around face region
            
        Returns:
            List of cropped face images
        """
        faces = self.detect_faces(frame)
        h, w = frame.shape[:2]
        face_images = []
        
        for face in faces:
            x, y, fw, fh = face["box"]
            
            # Add padding
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(w, x + fw + padding)
            y2 = min(h, y + fh + padding)
            
            face_images.append(frame[y1:y2, x1:x2])
        
        return face_images


# Singleton instance for easy import
_detector_instance = None

def get_detector(confidence_threshold: float = 0.5) -> FaceDetector:
    """Get or create a FaceDetector singleton instance"""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = FaceDetector(confidence_threshold)
    return _detector_instance
