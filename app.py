"""
Face Detection & Recognition Web Application
Flask server with real-time video streaming and face registration
"""

import os
import cv2
import base64
import numpy as np
from flask import Flask, render_template, Response, request, jsonify
from flask_cors import CORS
import threading
import time

# Import our modules
from src.face_detector import get_detector
from src.face_recognizer import get_recognizer
from src.face_database import get_database


app = Flask(__name__)
CORS(app)

# Global instances
detector = None
recognizer = None
database = None

# Camera settings
camera = None
camera_lock = threading.Lock()
is_streaming = False


def get_camera():
    """Get or initialize camera"""
    global camera
    with camera_lock:
        if camera is None:
            camera = cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
        return camera


def release_camera():
    """Release camera resource"""
    global camera
    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None


def generate_frames():
    """Generator for video streaming with face detection"""
    global is_streaming
    is_streaming = True
    
    cam = get_camera()
    
    while is_streaming:
        success, frame = cam.read()
        if not success:
            break
        
        # Recognize faces and draw annotations
        try:
            annotated_frame = recognizer.recognize_and_draw(frame)
        except Exception as e:
            # Fallback to detection only if recognition fails
            annotated_frame = detector.detect_and_draw(frame)
        
        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    release_camera()


@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    """Video streaming endpoint"""
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/stop_stream', methods=['POST'])
def stop_stream():
    """Stop video streaming"""
    global is_streaming
    is_streaming = False
    release_camera()
    return jsonify({"status": "stopped"})


@app.route('/capture', methods=['POST'])
def capture_frame():
    """Capture a single frame from camera"""
    cam = get_camera()
    success, frame = cam.read()
    
    if not success:
        return jsonify({"error": "Failed to capture frame"}), 500
    
    # Detect faces
    faces = recognizer.recognize_faces(frame)
    
    # Encode frame as base64
    _, buffer = cv2.imencode('.jpg', frame)
    frame_b64 = base64.b64encode(buffer).decode('utf-8')
    
    return jsonify({
        "image": f"data:image/jpeg;base64,{frame_b64}",
        "faces": [{"name": f["name"], "confidence": f["confidence"], "box": f["box"]} for f in faces]
    })


@app.route('/register', methods=['POST'])
def register_face():
    """Register a new face"""
    data = request.json
    name = data.get('name', '').strip()
    
    if not name:
        return jsonify({"error": "Name is required"}), 400
    
    # Capture frame
    cam = get_camera()
    success, frame = cam.read()
    
    if not success:
        return jsonify({"error": "Failed to capture frame"}), 500
    
    # Register face
    face_id = recognizer.register_face(frame, name)
    
    if face_id:
        return jsonify({
            "status": "success",
            "face_id": face_id,
            "name": name,
            "message": f"Successfully registered {name}"
        })
    else:
        return jsonify({"error": "No face detected in frame"}), 400


@app.route('/register_image', methods=['POST'])
def register_face_from_image():
    """Register a face from uploaded image"""
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    
    name = request.form.get('name', '').strip()
    if not name:
        return jsonify({"error": "Name is required"}), 400
    
    file = request.files['image']
    
    # Read image
    file_bytes = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if frame is None:
        return jsonify({"error": "Invalid image file"}), 400
    
    # Register face
    face_id = recognizer.register_face(frame, name)
    
    if face_id:
        return jsonify({
            "status": "success",
            "face_id": face_id,
            "name": name,
            "message": f"Successfully registered {name}"
        })
    else:
        return jsonify({"error": "No face detected in image"}), 400


@app.route('/detect', methods=['POST'])
def detect_faces():
    """Detect faces in uploaded image"""
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    
    file = request.files['image']
    
    # Read image
    file_bytes = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if frame is None:
        return jsonify({"error": "Invalid image file"}), 400
    
    # Recognize faces
    faces = recognizer.recognize_faces(frame)
    
    # Draw annotations
    annotated = recognizer.recognize_and_draw(frame)
    
    # Encode result
    _, buffer = cv2.imencode('.jpg', annotated)
    result_b64 = base64.b64encode(buffer).decode('utf-8')
    
    return jsonify({
        "image": f"data:image/jpeg;base64,{result_b64}",
        "faces": [{"name": f["name"], "confidence": f["confidence"], "box": f["box"]} for f in faces],
        "count": len(faces)
    })


@app.route('/people', methods=['GET'])
def get_people():
    """Get list of registered people"""
    stats = database.get_stats()
    return jsonify(stats)


@app.route('/people/<name>', methods=['DELETE'])
def delete_person(name):
    """Delete a person from the database"""
    deleted = database.delete_person(name)
    if deleted > 0:
        return jsonify({"status": "success", "deleted": deleted})
    return jsonify({"error": "Person not found"}), 404


@app.route('/clear', methods=['POST'])
def clear_database():
    """Clear all registered faces"""
    database.clear_database()
    return jsonify({"status": "success", "message": "Database cleared"})


def initialize():
    """Initialize all components"""
    global detector, recognizer, database
    
    print("🚀 Initializing Face Detection & Recognition System...")
    
    # Try to initialize face detection
    try:
        detector = get_detector()
        print("✅ Face Detector initialized")
    except FileNotFoundError as e:
        print(f"⚠️  Face Detector models not found. Detection will use face_recognition library.")
        detector = None
    
    # Initialize database
    database = get_database()
    print(f"✅ Face Database loaded ({database.get_stats()['total_faces']} faces)")
    
    # Initialize recognizer
    recognizer = get_recognizer()
    print("✅ Face Recognizer initialized")


if __name__ == '__main__':
    initialize()
    print("\n🌐 Starting server at http://localhost:5000")
    print("📷 Press Ctrl+C to stop\n")
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
