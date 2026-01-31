"""
Face Recognition Module
Uses face_recognition library for embedding generation and matching
"""

import cv2
import numpy as np
from typing import Optional
import face_recognition

from .face_detector import FaceDetector, get_detector
from .face_database import FaceDatabase, get_database


class FaceRecognizer:
    """Face recognition using embeddings with configurable matching threshold"""
    
    def __init__(self, tolerance: float = 0.6, detector: FaceDetector = None, database: FaceDatabase = None):
        """
        Initialize the face recognizer
        
        Args:
            tolerance: Distance threshold for face matching (lower = stricter)
            detector: Optional FaceDetector instance
            database: Optional FaceDatabase instance
        """
        self.tolerance = tolerance
        self.detector = detector or get_detector()
        self.database = database or get_database()
    
    def get_face_embedding(self, frame: np.ndarray, face_location: tuple = None) -> Optional[np.ndarray]:
        """
        Generate face embedding for a detected face
        
        Args:
            frame: BGR image as numpy array
            face_location: Optional (top, right, bottom, left) coordinates
            
        Returns:
            128-dimensional face embedding or None if no face found
        """
        # Convert BGR to RGB for face_recognition
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        if face_location:
            # Use provided location
            face_locations = [face_location]
        else:
            # Detect face location
            face_locations = face_recognition.face_locations(rgb_frame, model="hog")
        
        if not face_locations:
            return None
        
        # Generate embedding for the first face
        embeddings = face_recognition.face_encodings(rgb_frame, face_locations)
        
        if embeddings:
            return embeddings[0]
        return None
    
    def get_all_embeddings(self, frame: np.ndarray) -> list[tuple[np.ndarray, tuple]]:
        """
        Get embeddings for all faces in a frame
        
        Args:
            frame: BGR image as numpy array
            
        Returns:
            List of (embedding, location) tuples
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame, model="hog")
        embeddings = face_recognition.face_encodings(rgb_frame, face_locations)
        
        return list(zip(embeddings, face_locations))
    
    def identify_face(self, embedding: np.ndarray) -> tuple[str, float]:
        """
        Identify a face by comparing embedding with known faces
        
        Args:
            embedding: 128-dimensional face embedding
            
        Returns:
            Tuple of (name, confidence) or ("Unknown", 0.0)
        """
        known_embeddings, known_names = self.database.get_all_embeddings()
        
        if not known_embeddings:
            return "Unknown", 0.0
        
        # Calculate distances to all known faces
        distances = face_recognition.face_distance(known_embeddings, embedding)
        
        # Find best match
        best_idx = np.argmin(distances)
        best_distance = distances[best_idx]
        
        if best_distance <= self.tolerance:
            # Convert distance to confidence (0-1, higher is better)
            confidence = 1.0 - best_distance
            return known_names[best_idx], confidence
        
        return "Unknown", 0.0
    
    def recognize_faces(self, frame: np.ndarray) -> list[dict]:
        """
        Detect and recognize all faces in a frame
        
        Args:
            frame: BGR image as numpy array
            
        Returns:
            List of recognized faces with bounding boxes, names, and confidence
        """
        results = []
        
        # Get all face embeddings
        face_data = self.get_all_embeddings(frame)
        
        for embedding, location in face_data:
            # face_recognition uses (top, right, bottom, left) format
            top, right, bottom, left = location
            
            # Identify the face
            name, confidence = self.identify_face(embedding)
            
            results.append({
                "name": name,
                "confidence": confidence,
                "box": (left, top, right - left, bottom - top),  # (x, y, w, h)
                "location": location,
                "embedding": embedding
            })
        
        return results
    
    def recognize_and_draw(self, frame: np.ndarray) -> np.ndarray:
        """
        Recognize faces and draw annotated bounding boxes
        
        Args:
            frame: BGR image as numpy array
            
        Returns:
            Annotated frame with bounding boxes and labels
        """
        result = frame.copy()
        faces = self.recognize_faces(frame)
        
        for face in faces:
            x, y, w, h = face["box"]
            name = face["name"]
            confidence = face["confidence"]
            
            # Choose color based on recognition
            if name == "Unknown":
                color = (0, 0, 255)  # Red for unknown
            else:
                color = (0, 255, 0)  # Green for recognized
            
            # Draw bounding box
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)
            
            # Prepare label
            if name == "Unknown":
                label = "Unknown"
            else:
                label = f"{name} ({confidence:.0%})"
            
            # Draw label background
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(
                result,
                (x, y - 28),
                (x + label_size[0] + 10, y),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                result,
                label,
                (x + 5, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        return result
    
    def register_face(self, frame: np.ndarray, name: str) -> Optional[str]:
        """
        Register a new face from a frame
        
        Args:
            frame: BGR image containing a face
            name: Person's name
            
        Returns:
            Face ID if successful, None otherwise
        """
        embedding = self.get_face_embedding(frame)
        
        if embedding is None:
            return None
        
        face_id = self.database.add_face(name, embedding)
        return face_id


# Singleton instance
_recognizer_instance = None

def get_recognizer(tolerance: float = 0.6) -> FaceRecognizer:
    """Get or create a FaceRecognizer singleton instance"""
    global _recognizer_instance
    if _recognizer_instance is None:
        _recognizer_instance = FaceRecognizer(tolerance)
    return _recognizer_instance
