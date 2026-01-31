<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-4.8-green?style=for-the-badge&logo=opencv" alt="OpenCV">
  <img src="https://img.shields.io/badge/Flask-3.0-red?style=for-the-badge&logo=flask" alt="Flask">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="License">
</p>

<h1 align="center">🎭 Face Detection & Recognition</h1>

<p align="center">
  <strong>Real-time face detection powered by OpenCV with a modern web interface</strong>
</p>

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔍 **Real-time Detection** | Live webcam feed with instant face detection |
| 📷 **Image Upload** | Drag & drop images for face analysis |
| 👤 **Face Registration** | Register faces via camera or image upload |
| 📊 **Database Management** | View, manage, and delete registered faces |
| 🎨 **Premium Dark UI** | Glassmorphism design with smooth animations |

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/hamid220-kamal/Face-Recognition-.git
cd Face-Recognition-

# 2. Install dependencies
pip install flask flask-cors opencv-python numpy Pillow

# 3. Run the application
python app.py

# 4. Open in browser
# http://localhost:5000
```

---

## 📁 Project Structure

```
Face_Detection_Recognition/
├── app.py              # Flask web server
├── requirements.txt    # Python dependencies
├── src/
│   ├── face_detector.py
│   ├── face_recognizer.py
│   └── face_database.py
├── scripts/
│   ├── register_face.py    # CLI registration
│   └── test_detection.py   # Testing script
├── templates/
│   └── index.html          # Web interface
├── static/
│   ├── css/styles.css
│   └── js/app.js
└── data/
    └── known_faces.json    # Face database
```

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/video_feed` | GET | Live video stream |
| `/capture` | POST | Capture frame |
| `/detect` | POST | Detect faces in image |
| `/register` | POST | Register from camera |
| `/register_image` | POST | Register from upload |
| `/people` | GET | List registered people |
| `/clear` | POST | Clear database |

---

## 🛠️ Tech Stack

- **Detection**: OpenCV Haar Cascade
- **Backend**: Flask + Flask-CORS
- **Frontend**: HTML5, CSS3, JavaScript
- **Database**: JSON file storage

---

## 📝 License

MIT License - See [LICENSE](LICENSE) for details.

---

<p align="center">
  Made with ❤️ by <a href="https://github.com/hamid220-kamal">Hamid Kamal</a>
</p>
