# 🎭 Face Detection & Recognition System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=for-the-badge&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green?style=for-the-badge&logo=opencv)
![Flask](https://img.shields.io/badge/Flask-3.0+-red?style=for-the-badge&logo=flask)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

**Real-time face detection and recognition powered by deep learning**

[Features](#features) • [Installation](#installation) • [Usage](#usage) • [API](#api)

</div>

---

## ✨ Features

- 🔍 **Real-time Detection** - OpenCV DNN-based face detection with multi-face support
- 🧠 **Smart Recognition** - Face embedding comparison using face_recognition library
- 📷 **Live Video Stream** - Real-time webcam feed with annotated bounding boxes
- 👤 **Easy Registration** - CLI and web-based face registration
- 🌐 **Modern Web UI** - Premium dark theme with glassmorphism design
- 📊 **Database Management** - JSON-based face database with CRUD operations

---

## 🚀 Installation

### Prerequisites

1. **Python 3.9+**
2. **CMake** (required for dlib)
3. **Visual Studio Build Tools** (Windows only)

### Windows Setup

```bash
# 1. Install CMake
winget install cmake

# 2. Install Visual Studio Build Tools (if not installed)
# Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/

# 3. Clone repository
git clone https://github.com/hamid220-kamal/Face_Detection_Recognition.git
cd Face_Detection_Recognition

# 4. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 5. Install dependencies
pip install -r requirements.txt
```

### Download Face Detection Model

Download the pre-trained model files and place them in the `models/` folder:

```bash
# Download from OpenCV GitHub
curl -L -o models/res10_300x300_ssd_iter_140000.caffemodel \
  https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel
```

Or download manually from [OpenCV Face Detector](https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector).

---

## 🎯 Usage

### Web Application

```bash
# Start the server
python app.py

# Open in browser
# http://localhost:5000
```

### CLI - Register Faces

```bash
# Register via webcam (capture 3 samples)
python scripts/register_face.py "John Doe"

# Register from image file
python scripts/register_face.py "Jane Doe" --image path/to/photo.jpg

# Custom number of samples
python scripts/register_face.py "Alex" --samples 5
```

### CLI - Test Detection

```bash
# Test with webcam
python scripts/test_detection.py --webcam

# Test with image
python scripts/test_detection.py --image photo.jpg --output result.jpg
```

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/video_feed` | GET | Live video stream |
| `/capture` | POST | Capture single frame |
| `/detect` | POST | Detect faces in image |
| `/register` | POST | Register face from camera |
| `/register_image` | POST | Register face from upload |
| `/people` | GET | List registered people |
| `/people/<name>` | DELETE | Remove a person |
| `/clear` | POST | Clear all data |

---

## 📁 Project Structure

```
Face_Detection_Recognition/
├── app.py                 # Flask web server
├── requirements.txt       # Dependencies
├── src/
│   ├── face_detector.py   # OpenCV DNN detection
│   ├── face_recognizer.py # Embedding & matching
│   └── face_database.py   # JSON storage
├── scripts/
│   ├── register_face.py   # CLI registration
│   └── test_detection.py  # Testing script
├── models/                # DNN model files
├── data/                  # Face database
├── templates/             # HTML templates
└── static/                # CSS & JS assets
```

---

## 🛠️ Tech Stack

- **Detection**: OpenCV DNN (Caffe model)
- **Recognition**: face_recognition (dlib)
- **Backend**: Flask
- **Frontend**: HTML5, CSS3, JavaScript
- **Database**: JSON file

---

## 📝 License

MIT License - feel free to use in your projects!

---

<div align="center">
Made with ❤️ by <a href="https://github.com/hamid220-kamal">Hamid Kamal</a>
</div>
