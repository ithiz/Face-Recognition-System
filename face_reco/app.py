from flask import Flask, render_template, Response, request, redirect, url_for
import cv2
import os
from face_recognition_core import load_known_faces, process_frame

# Get the absolute path to the directory containing this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'known_faces')
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Ensure known_faces directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load known faces once at startup
known_faces_path = os.path.join(BASE_DIR, 'known_faces')
known_encodings, known_names = load_known_faces(known_faces_path)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def generate_frames():
    camera = None
    for i in range(3):
        camera = cv2.VideoCapture(i)
        if camera.isOpened():
            print(f"Using camera index {i}")
            break
    else:
        print("Error: No camera found.")
        return
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            processed_frame = process_frame(frame, known_encodings, known_names)
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            if not ret:
                continue
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    
    camera.release()

@app.route('/')
def index():
    known_faces_list = [f for f in os.listdir(known_faces_path) if allowed_file(f)]
    return render_template('index.html', known_faces=known_faces_list)

@app.route('/upload_face', methods=['POST'])
def upload_face():
    if 'file' not in request.files:
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return redirect(request.url)
    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        global known_encodings, known_names
        known_encodings, known_names = load_known_faces(known_faces_path)
        return redirect(url_for('index'))

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)