"""
Face Detection & Recognition Web Application
Flask server with real-time video streaming
"""

import os
import cv2
import base64
import numpy as np
from flask import Flask, render_template, Response, request, jsonify
from flask_cors import CORS
import threading
import json
from pathlib import Path


app = Flask(__name__)
CORS(app)

# Camera settings
camera = None
camera_lock = threading.Lock()
is_streaming = False

# Face detection using Haar Cascade (built into OpenCV, no extra deps needed)
face_cascade = None

# Simple database
DB_PATH = Path(__file__).parent / "data" / "known_faces.json"


def init_detector():
    """Initialize Haar Cascade face detector"""
    global face_cascade
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    print("✅ Face Detector initialized (Haar Cascade)")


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


def detect_faces(frame):
    """Detect faces using Haar Cascade"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )
    return faces


def draw_faces(frame, faces):
    """Draw bounding boxes around detected faces"""
    result = frame.copy()
    for i, (x, y, w, h) in enumerate(faces):
        # Green bounding box
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Label
        label = f"Face {i + 1}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(result, (x, y - 25), (x + label_size[0] + 10, y), (0, 255, 0), -1)
        cv2.putText(result, label, (x + 5, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    return result


def generate_frames():
    """Generator for video streaming with face detection"""
    global is_streaming
    is_streaming = True
    
    cam = get_camera()
    
    while is_streaming:
        success, frame = cam.read()
        if not success:
            break
        
        # Detect and draw faces
        faces = detect_faces(frame)
        annotated_frame = draw_faces(frame, faces)
        
        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    release_camera()


def load_database():
    """Load the face database"""
    if DB_PATH.exists():
        with open(DB_PATH, 'r') as f:
            return json.load(f)
    return {"faces": [], "metadata": {}}


def save_database(data):
    """Save the face database"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DB_PATH, 'w') as f:
        json.dump(data, f, indent=2)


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
    faces = detect_faces(frame)
    
    # Encode frame as base64
    _, buffer = cv2.imencode('.jpg', frame)
    frame_b64 = base64.b64encode(buffer).decode('utf-8')
    
    face_list = []
    for i, (x, y, w, h) in enumerate(faces):
        face_list.append({
            "name": f"Face {i + 1}",
            "confidence": 1.0,
            "box": [int(x), int(y), int(w), int(h)]
        })
    
    return jsonify({
        "image": f"data:image/jpeg;base64,{frame_b64}",
        "faces": face_list
    })


@app.route('/register', methods=['POST'])
def register_face():
    """Register a new face (stores name only in basic mode)"""
    data = request.json
    name = data.get('name', '').strip()
    
    if not name:
        return jsonify({"error": "Name is required"}), 400
    
    db = load_database()
    face_id = f"face_{len(db['faces'])}_{int(__import__('time').time())}"
    
    db['faces'].append({
        "id": face_id,
        "name": name,
        "created_at": __import__('datetime').datetime.now().isoformat()
    })
    save_database(db)
    
    return jsonify({
        "status": "success",
        "face_id": face_id,
        "name": name,
        "message": f"Registered {name} (Note: Full recognition requires face_recognition library)"
    })


@app.route('/register_image', methods=['POST'])
def register_face_from_image():
    """Register a face from uploaded image"""
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    
    name = request.form.get('name', '').strip()
    if not name:
        return jsonify({"error": "Name is required"}), 400
    
    file = request.files['image']
    file_bytes = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if frame is None:
        return jsonify({"error": "Invalid image file"}), 400
    
    # Check if face is present
    faces = detect_faces(frame)
    if len(faces) == 0:
        return jsonify({"error": "No face detected in image"}), 400
    
    # Save to database
    db = load_database()
    face_id = f"face_{len(db['faces'])}_{int(__import__('time').time())}"
    
    db['faces'].append({
        "id": face_id,
        "name": name,
        "created_at": __import__('datetime').datetime.now().isoformat()
    })
    save_database(db)
    
    return jsonify({
        "status": "success",
        "face_id": face_id,
        "name": name,
        "message": f"Registered {name} successfully!"
    })


@app.route('/detect', methods=['POST'])
def detect_in_image():
    """Detect faces in uploaded image"""
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    
    file = request.files['image']
    file_bytes = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if frame is None:
        return jsonify({"error": "Invalid image file"}), 400
    
    # Detect and draw
    faces = detect_faces(frame)
    annotated = draw_faces(frame, faces)
    
    # Encode result
    _, buffer = cv2.imencode('.jpg', annotated)
    result_b64 = base64.b64encode(buffer).decode('utf-8')
    
    face_list = []
    for i, (x, y, w, h) in enumerate(faces):
        face_list.append({
            "name": f"Face {i + 1}",
            "confidence": 1.0,
            "box": [int(x), int(y), int(w), int(h)]
        })
    
    return jsonify({
        "image": f"data:image/jpeg;base64,{result_b64}",
        "faces": face_list,
        "count": len(faces)
    })


@app.route('/people', methods=['GET'])
def get_people():
    """Get list of registered people"""
    db = load_database()
    names = list(set(f.get("name", "") for f in db.get("faces", [])))
    return jsonify({
        "total_faces": len(db.get("faces", [])),
        "unique_people": len(names),
        "people": names
    })


@app.route('/people/<name>', methods=['DELETE'])
def delete_person(name):
    """Delete a person from the database"""
    db = load_database()
    original = len(db['faces'])
    db['faces'] = [f for f in db['faces'] if f.get('name', '').lower() != name.lower()]
    deleted = original - len(db['faces'])
    
    if deleted > 0:
        save_database(db)
        return jsonify({"status": "success", "deleted": deleted})
    return jsonify({"error": "Person not found"}), 404


@app.route('/clear', methods=['POST'])
def clear_database():
    """Clear all registered faces"""
    save_database({"faces": [], "metadata": {}})
    return jsonify({"status": "success", "message": "Database cleared"})


if __name__ == '__main__':
    init_detector()
    print("\n🎭 Face Detection & Recognition System")
    print("=" * 40)
    print("🌐 Open: http://localhost:5000")
    print("📷 Press Ctrl+C to stop\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
