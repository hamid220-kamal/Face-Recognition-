"""
Face Registration Script
CLI tool to capture and register new faces
"""

import cv2
import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.face_recognizer import get_recognizer
from src.face_database import get_database


def capture_and_register(name: str, num_samples: int = 3):
    """
    Capture multiple face samples from webcam and register them
    
    Args:
        name: Person's name
        num_samples: Number of samples to capture
    """
    recognizer = get_recognizer()
    database = get_database()
    
    print(f"\n📷 Registering face for: {name}")
    print(f"   Will capture {num_samples} sample(s)")
    print("   Press SPACE to capture, ESC to cancel\n")
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return False
    
    samples_captured = 0
    
    while samples_captured < num_samples:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Draw face detection
        display = recognizer.recognize_and_draw(frame)
        
        # Add instructions
        cv2.putText(
            display,
            f"Sample {samples_captured + 1}/{num_samples} - Press SPACE to capture",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )
        
        cv2.imshow(f"Register Face - {name}", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == 27:  # ESC
            print("❌ Registration cancelled")
            break
        elif key == 32:  # SPACE
            # Try to register face
            face_id = recognizer.register_face(frame, name)
            
            if face_id:
                samples_captured += 1
                print(f"✅ Sample {samples_captured} captured (ID: {face_id})")
            else:
                print("⚠️  No face detected, try again")
    
    cap.release()
    cv2.destroyAllWindows()
    
    if samples_captured > 0:
        print(f"\n✅ Successfully registered {samples_captured} sample(s) for {name}")
        print(f"   Database now has {database.get_stats()['total_faces']} faces")
        return True
    
    return False


def register_from_image(name: str, image_path: str):
    """
    Register a face from an image file
    
    Args:
        name: Person's name
        image_path: Path to the image file
    """
    recognizer = get_recognizer()
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Error: Could not read image: {image_path}")
        return False
    
    face_id = recognizer.register_face(image, name)
    
    if face_id:
        print(f"✅ Successfully registered {name} from {image_path}")
        return True
    else:
        print(f"❌ No face detected in {image_path}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Register a new face to the database")
    parser.add_argument("name", help="Person's name")
    parser.add_argument("-i", "--image", help="Path to image file (optional, uses webcam if not provided)")
    parser.add_argument("-n", "--samples", type=int, default=3, help="Number of samples to capture (default: 3)")
    
    args = parser.parse_args()
    
    if args.image:
        register_from_image(args.name, args.image)
    else:
        capture_and_register(args.name, args.samples)


if __name__ == "__main__":
    main()
