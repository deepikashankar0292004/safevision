# 🛡️ SafeVision – AI-Based Pre-Upload Video Content Moderation System

## 📌 Project Overview

**SafeVision** is an AI-powered content moderation system designed to identify potentially harmful content in images and videos before they are uploaded or shared online.

The system uses deep learning and computer vision techniques to detect three major categories of harmful content:

- **Violence Detection** – Identifies violent activities and scenes.
- **Weapon Detection** – Identifies weapons in images and video frames.
- **Blood Detection** – Detects the presence of blood in visual content.

SafeVision analyzes uploaded images or videos and generates detection results to help users review potentially unsafe content before posting.

## 🎯 Objectives

- Develop an AI-based pre-upload content moderation system.
- Detect violence, weapons, and blood using deep learning models.
- Analyze both images and video content.
- Provide visual detection scores and frame-by-frame analysis.
- Help identify potentially inappropriate content before it is shared online.

## ✨ Key Features

1. **Image and Video Upload:** Supports image and video file uploads.
2. **Violence Detection:** Uses a trained deep learning model to identify violent content.
3. **Weapon Detection:** Uses a TensorFlow Lite model for weapon detection.
4. **Blood Detection:** Uses a MobileNetV3-based model for blood detection.
5. **Frame Sampling:** Extracts and analyzes video frames for content moderation.
6. **Detection Visualization:** Displays model scores and frame-by-frame detection graphs.
7. **Flagged Frame Identification:** Displays video frames that cross the detection thresholds.
8. **Content Review:** Provides a final indication to review potentially harmful content before posting.

## 🧠 Deep Learning Models

SafeVision integrates three detection models:

| Detection Task | Model |
|---|---|
| Violence Detection | Violence Classification Model |
| Weapon Detection | TensorFlow Lite Model |
| Blood Detection | MobileNetV3 |

### Model Files

- `violence_model_final.keras`
- `weapon_detectorm.tflite`
- `best_blood_mobilenetv3.pth`
- `blood_mobilenetv3.tflite`

The blood detection module supports a PyTorch model with a TensorFlow Lite fallback.

## 🛠️ Technologies Used

**Programming Language**
- Python

**Deep Learning Frameworks**
- TensorFlow / Keras
- PyTorch
- TensorFlow Lite

**Computer Vision**
- OpenCV
- NumPy

**Data Processing and Visualization**
- Pandas
- Altair

**User Interface**
- Streamlit

**Version Control**
- Git
- GitHub

## ⚙️ System Workflow

1. The user uploads an image or video.
2. The uploaded content is displayed in the application.
3. The user clicks the **Check before posting** button.
4. If the input is a video, the system extracts up to 80 frames for analysis.
5. The extracted frames are passed through the violence, weapon, and blood detection models.
6. Each model generates a detection score.
7. The scores are compared with predefined detection thresholds.
8. The application identifies potentially harmful content.
9. The results are displayed through detection status indicators, charts, and flagged frame thumbnails.

## 📂 Project Structure

```text
SafeVision/
│
├── BloodshotNet-Dataset/
│
├── app.py
├── main.py
│
├── best_blood_mobilenetv3.pth
├── blood_mobilenetv3.onnx
├── blood_mobilenetv3.tflite
│
├── best_violence_finetuned.keras
├── best_violence_finetuned.tflite
├── best_violence_inference.keras
├── best_violence_repaired.keras
├── violence_model_final.keras
│
├── weapon_detectorm.tflite
│
├── app_backup_before_images.py
├── app_backup_v2.py
│
└── README.md
```

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/deepikashankar0292004/safevision.git
```

### 2. Navigate to the Project Directory

```bash
cd safevision
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Required Libraries

```bash
pip install streamlit tensorflow opencv-python numpy pandas altair torch torchvision
```

PyTorch is needed for the `.pth` blood detection model. The application can use the TensorFlow Lite blood model as a fallback when PyTorch is unavailable.

## ▶️ Run the Application

Execute the following command:

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 📊 Detection Results

The application provides:

- Violence detection status.
- Weapon detection status.
- Blood detection status.
- Model confidence scores.
- Frame-by-frame analysis graphs for videos.
- Highlighted frames that cross detection thresholds.
- A final content review indication.

## 🚀 Future Enhancements

- Improve detection accuracy using larger and more diverse datasets.
- Optimize real-time video analysis.
- Integrate additional harmful-content detection categories.
- Deploy the application on a cloud platform.
- Develop an automated content moderation pipeline for social media platforms.
- Improve model performance and reduce processing time.

## ⚠️ Disclaimer

SafeVision is an AI-assisted content moderation project. Its predictions are model estimates and may produce false positives or false negatives. Detection results should be reviewed by a human before making final content moderation decisions.

## 👩‍💻 Project Repository

**GitHub:** https://github.com/deepikashankar0292004/safevision

---

**SafeVision – Making Digital Content Safer with Artificial Intelligence.** 🛡️