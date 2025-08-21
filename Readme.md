# 👤 Gender Detection Model (Flask + CNN)

This project implements a **real-time Gender Detection System** using **Deep Learning** and **Flask**.  
It captures live webcam feed, detects faces with OpenCV, and classifies them as **Male** or **Female** using a CNN model.  

> *“The goal is to turn data into information, and information into insight.”*

---

##  Project Structure

GENDER DETECTION MODEL/
│── images_dataset/              # Dataset for training
│   ├── female/                  # Female images
│   └── male/                    # Male images
│
│── templates/                   # HTML templates for Flask
│   └── index.html               # Main frontend page
│
│── app.py                       # Flask application (deployment code)
│── Gender_Classification.ipynb  # Jupyter Notebook for model training
│── model.weights.best.keras     # Trained CNN model weights
│── Readme.md                    # Project documentation
│── requirements.txt             # Dependencies list



---

##  Model Details
- **Architecture:** Convolutional Neural Network (CNN) built with Keras/TensorFlow  
- **Input:** 128x128 RGB face images  
- **Output:** Binary classification → `Male` or `Female`  
- **Preprocessing:** Haar Cascade for face detection, resizing, normalization  
- **Training:** Conducted in `Gender_Classification.ipynb` with early stopping and best weights saved  

---

## Methodology
1. **Data Collection**  
   - Images divided into `male/` and `female/` folders.  

2. **Data Preprocessing**  
   - Resized images to `128x128` pixels  
   - Normalized pixel values (0–1)  
   - Split dataset into training & testing sets  

3. **Model Training**  
   - CNN with layers: `Conv2D`, `MaxPooling`, `Dense`, `Dropout`  
   - Optimizer: **Adam**  
   - Loss: **Categorical Crossentropy**  
   - Used early stopping and best weight saving  

4. **Deployment**  
   - Flask application (`app.py`) loads trained model  
   - OpenCV Haar Cascade detects faces in webcam feed  
   - Predictions are displayed on live video stream with bounding boxes + labels  

---

##  Results
-  Achieved accurate real-time detection and classification  
-  Labels (`Male`, `Female`) overlayed on detected faces  
-  Smooth performance in live webcam stream  

---
