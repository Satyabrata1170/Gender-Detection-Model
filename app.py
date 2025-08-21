from flask import Flask, render_template, Response
import cv2
import numpy as np
from keras.models import load_model

# Load the trained model
model = load_model("model.weights.best.keras")
labels = ['female','male']

# Initialize Flask app
app = Flask(__name__)
camera = cv2.VideoCapture(0)  # 0 for default webcam

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Define generator for live webcam feed
def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

         
            for (x, y, w, h) in faces:
                roi_color = frame[y:y+h, x:x+w]  # Use color ROI
                roi_color = cv2.resize(roi_color, (128, 128))  # Resize to model input size
                roi_color = roi_color / 255.0
                roi_color = roi_color.reshape(1, 128, 128, 3)  # 3 channels
                prediction = model.predict(roi_color)
                label = labels[np.argmax(prediction)]

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
          

            # Encode the frame to stream
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# Route for homepage
@app.route('/')
def index():
    return render_template('index.html')

# Route for video streaming
@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Run the app
if __name__ == '__main__':
    app.run(debug=True)
