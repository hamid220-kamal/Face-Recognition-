"""
Face Database Module
Stores and manages face embeddings for recognition
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional
import threading


class FaceDatabase:
    """JSON-based face embeddings storage with CRUD operations"""
    
    def __init__(self, db_path: str = None):
        """
        Initialize the face database
        
        Args:
            db_path: Path to the JSON database file
        """
        if db_path is None:
            db_path = Path(__file__).parent.parent / "data" / "known_faces.json"
        
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._data = self._load_database()
    
    def _load_database(self) -> dict:
        """Load database from JSON file"""
        if self.db_path.exists():
            try:
                with open(self.db_path, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return {"faces": [], "metadata": {"created": datetime.now().isoformat()}}
        return {"faces": [], "metadata": {"created": datetime.now().isoformat()}}
    
    def _save_database(self):
        """Save database to JSON file"""
        self._data["metadata"]["updated"] = datetime.now().isoformat()
        with open(self.db_path, 'w') as f:
            json.dump(self._data, f, indent=2)
    
    def add_face(self, name: str, embedding: np.ndarray, image_path: str = None) -> str:
        """
        Add a new face to the database
        
        Args:
            name: Person's name/identifier
            embedding: Face embedding as numpy array (128-dim)
            image_path: Optional path to the source image
            
        Returns:
            ID of the added face entry
        """
        with self._lock:
            face_id = f"face_{len(self._data['faces'])}_{int(datetime.now().timestamp())}"
            
            entry = {
                "id": face_id,
                "name": name,
                "embedding": embedding.tolist(),
                "image_path": image_path,
                "created_at": datetime.now().isoformat()
            }
            
            self._data["faces"].append(entry)
            self._save_database()
            
            return face_id
    
    def get_all_faces(self) -> list[dict]:
        """Get all registered faces"""
        return self._data["faces"]
    
    def get_face_by_name(self, name: str) -> list[dict]:
        """Get all face entries for a given name"""
        return [f for f in self._data["faces"] if f["name"].lower() == name.lower()]
    
    def get_face_by_id(self, face_id: str) -> Optional[dict]:
        """Get a specific face entry by ID"""
        for face in self._data["faces"]:
            if face["id"] == face_id:
                return face
        return None
    
    def delete_face(self, face_id: str) -> bool:
        """Delete a face entry by ID"""
        with self._lock:
            for i, face in enumerate(self._data["faces"]):
                if face["id"] == face_id:
                    self._data["faces"].pop(i)
                    self._save_database()
                    return True
            return False
    
    def delete_person(self, name: str) -> int:
        """Delete all face entries for a person"""
        with self._lock:
            original_count = len(self._data["faces"])
            self._data["faces"] = [
                f for f in self._data["faces"] 
                if f["name"].lower() != name.lower()
            ]
            deleted = original_count - len(self._data["faces"])
            if deleted > 0:
                self._save_database()
            return deleted
    
    def get_all_embeddings(self) -> tuple[list[np.ndarray], list[str]]:
        """
        Get all embeddings and corresponding names
        
        Returns:
            Tuple of (embeddings list, names list)
        """
        embeddings = []
        names = []
        
        for face in self._data["faces"]:
            embeddings.append(np.array(face["embedding"]))
            names.append(face["name"])
        
        return embeddings, names
    
    def get_unique_names(self) -> list[str]:
        """Get list of unique registered person names"""
        return list(set(f["name"] for f in self._data["faces"]))
    
    def get_stats(self) -> dict:
        """Get database statistics"""
        names = self.get_unique_names()
        return {
            "total_faces": len(self._data["faces"]),
            "unique_people": len(names),
            "people": names,
            "database_path": str(self.db_path)
        }
    
    def clear_database(self):
        """Clear all entries from the database"""
        with self._lock:
            self._data["faces"] = []
            self._save_database()


# Singleton instance
_db_instance = None

def get_database(db_path: str = None) -> FaceDatabase:
    """Get or create a FaceDatabase singleton instance"""
    global _db_instance
    if _db_instance is None:
        _db_instance = FaceDatabase(db_path)
    return _db_instance
