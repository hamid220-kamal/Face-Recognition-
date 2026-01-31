"""
Test Face Detection Script
Quick test to verify face detection is working
"""

import cv2
import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.face_recognizer import get_recognizer


def test_on_image(image_path: str, output_path: str = None):
    """Test face detection on an image file"""
    recognizer = get_recognizer()
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Error: Could not read image: {image_path}")
        return
    
    # Recognize faces
    faces = recognizer.recognize_faces(image)
    print(f"\n📷 Detected {len(faces)} face(s) in {image_path}")
    
    for i, face in enumerate(faces):
        print(f"   Face {i+1}: {face['name']} ({face['confidence']:.0%})")
    
    # Draw annotations
    result = recognizer.recognize_and_draw(image)
    
    if output_path:
        cv2.imwrite(output_path, result)
        print(f"✅ Saved result to {output_path}")
    else:
        cv2.imshow("Face Detection Result", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def test_webcam():
    """Test face detection on webcam feed"""
    recognizer = get_recognizer()
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return
    
    print("\n📷 Starting webcam test (Press ESC to exit)")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Recognize and draw
        result = recognizer.recognize_and_draw(frame)
        
        cv2.imshow("Face Detection Test", result)
        
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break
    
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Test face detection")
    parser.add_argument("-i", "--image", help="Path to image file")
    parser.add_argument("-o", "--output", help="Path to save output image")
    parser.add_argument("-w", "--webcam", action="store_true", help="Test with webcam")
    
    args = parser.parse_args()
    
    if args.image:
        test_on_image(args.image, args.output)
    elif args.webcam:
        test_webcam()
    else:
        print("Usage: python test_detection.py --image <path> OR --webcam")


if __name__ == "__main__":
    main()
