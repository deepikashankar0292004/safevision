import os
import tempfile

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf


# ============================================================
# CONFIGURATION
# ============================================================

APP_DIR = os.path.dirname(os.path.abspath(__file__))

VIOLENCE_MODEL_PATH = os.path.join(APP_DIR, "violence_model_final.keras")
BLOOD_MODEL_PATH = os.path.join(APP_DIR, "blood_mobilenetv3.tflite")

IMAGE_SIZE = 160
MAX_FRAMES = 80

VIOLENCE_THRESHOLD = 0.480
BLOOD_THRESHOLD = 0.500


# ============================================================
# PAGE CONFIG + STYLE
# ============================================================

st.set_page_config(page_title="SafeVision", page_icon="🛡️", layout="centered")

st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(160deg, #fdf2ff 0%, #eef4ff 45%, #fff7ed 100%);
    }

    .hero {
        text-align: center;
        padding: 28px 20px 24px 20px;
        border-radius: 24px;
        margin-bottom: 22px;
        background: linear-gradient(120deg, #ff5ea8 0%, #8b5cf6 45%, #6366f1 75%, #22d3ee 100%);
        box-shadow: 0 10px 30px rgba(139, 92, 246, 0.25);
    }

    .title {
        font-size: 46px;
        font-weight: 900;
        color: #ffffff;
        margin-bottom: 4px;
        text-shadow: 0 2px 10px rgba(0,0,0,0.15);
    }

    .subtitle {
        font-size: 16px;
        font-weight: 600;
        color: rgba(255,255,255,0.92);
    }

    .result-card {
        border-radius: 20px;
        padding: 22px;
        text-align: center;
        color: #ffffff;
        box-shadow: 0 8px 22px rgba(0,0,0,0.12);
    }

    .card-violence {
        background: linear-gradient(135deg, #f97316 0%, #ec4899 100%);
    }

    .card-blood {
        background: linear-gradient(135deg, #ef4444 0%, #b91c1c 100%);
    }

    .percentage {
        font-size: 40px;
        font-weight: 900;
        margin: 6px 0;
    }

    .badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 999px;
        background: rgba(255,255,255,0.25);
        font-weight: 700;
        font-size: 13px;
        letter-spacing: 0.5px;
    }

    .verdict-safe {
        border-radius: 24px;
        padding: 28px;
        text-align: center;
        color: #ffffff;
        background: linear-gradient(120deg, #22c55e 0%, #16a34a 50%, #0ea5e9 100%);
        box-shadow: 0 10px 26px rgba(22, 163, 74, 0.3);
    }

    .verdict-flag {
        border-radius: 24px;
        padding: 28px;
        text-align: center;
        color: #ffffff;
        background: linear-gradient(120deg, #f43f5e 0%, #db2777 50%, #7c3aed 100%);
        box-shadow: 0 10px 26px rgba(219, 39, 119, 0.3);
    }

    .verdict-safe h2, .verdict-flag h2 {
        margin: 0 0 6px 0;
        font-weight: 900;
    }

    .verdict-safe p, .verdict-flag p {
        margin: 0;
        font-weight: 600;
        opacity: 0.95;
    }

    div[data-testid="stFileUploaderDropzone"] {
        border-radius: 18px;
        border: 2px dashed #8b5cf6;
        background: linear-gradient(120deg, rgba(139,92,246,0.06), rgba(236,72,153,0.06));
    }

    .stButton > button {
        background: linear-gradient(120deg, #ff5ea8 0%, #8b5cf6 60%, #6366f1 100%);
        color: #ffffff;
        font-weight: 800;
        border: none;
        border-radius: 999px;
        padding: 0.7em 1.4em;
        box-shadow: 0 8px 20px rgba(139, 92, 246, 0.35);
        transition: transform 0.15s ease;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        color: #ffffff;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero">'
    '<div class="title">🛡️ SafeVision</div>'
    '<div class="subtitle">✨ Check your video for blood &amp; violence before you post ✨</div>'
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
# MODEL LOADING
# ============================================================

violence_exists = os.path.isfile(VIOLENCE_MODEL_PATH)
blood_exists = os.path.isfile(BLOOD_MODEL_PATH)


@st.cache_resource
def load_violence_model():
    if not os.path.isfile(VIOLENCE_MODEL_PATH):
        raise FileNotFoundError(f"Violence model not found:\n{VIOLENCE_MODEL_PATH}")
    return tf.keras.models.load_model(VIOLENCE_MODEL_PATH, compile=False)


@st.cache_resource
def load_blood_model():
    if not os.path.isfile(BLOOD_MODEL_PATH):
        raise FileNotFoundError(f"Blood TFLite model not found:\n{BLOOD_MODEL_PATH}")
    interpreter = tf.lite.Interpreter(model_path=BLOOD_MODEL_PATH)
    interpreter.allocate_tensors()
    return interpreter


def get_tflite_info(interpreter):
    return interpreter.get_input_details()[0], interpreter.get_output_details()[0]


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess_violence(frame):
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = image.astype(np.float32)
    # Model was trained with 0-255 input values.
    return np.expand_dims(image, axis=0)


def preprocess_blood(frame, input_detail):
    shape = input_detail["shape"]

    if len(shape) != 4:
        raise RuntimeError(f"Unsupported TFLite input shape: {shape}")

    if shape[3] == 3:
        height, width, layout = int(shape[1]), int(shape[2]), "NHWC"
    elif shape[1] == 3:
        height, width, layout = int(shape[2]), int(shape[3]), "NCHW"
    else:
        raise RuntimeError(f"Could not determine image layout from TFLite shape: {shape}")

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (width, height))

    dtype = input_detail["dtype"]

    if dtype == np.float32:
        image = image.astype(np.float32)
        scale, zero_point = input_detail.get("quantization", (0.0, 0))
        if scale is not None and scale > 0:
            image = (image / scale) + zero_point

    elif dtype == np.uint8:
        image = image.astype(np.uint8)

    elif dtype == np.int8:
        scale, zero_point = input_detail.get("quantization", (0.0, 0))
        if scale is None or scale == 0:
            raise RuntimeError("INT8 TFLite model has invalid quantization parameters.")
        image = image.astype(np.float32) / scale + zero_point
        image = np.round(image).astype(np.int8)

    else:
        raise RuntimeError(f"Unsupported TFLite dtype: {dtype}")

    image = np.expand_dims(image, axis=0)

    if layout == "NCHW":
        image = np.transpose(image, (0, 3, 1, 2))

    return image


# ============================================================
# PREDICTION
# ============================================================

def predict_violence(model, frame):
    image = preprocess_violence(frame)
    prediction = model.predict(image, verbose=0)
    probability = float(np.squeeze(prediction))
    return float(np.clip(probability, 0.0, 1.0))


def convert_tflite_output(output, output_detail):
    output = np.asarray(output).astype(np.float32)
    output = np.squeeze(output)

    if output.size == 1:
        value = float(output.reshape(-1)[0])
        if 0.0 <= value <= 1.0:
            return value
        value = np.clip(value, -50, 50)
        return float(1.0 / (1.0 + np.exp(-value)))

    values = output.reshape(-1)

    if values.size == 2:
        if np.all(values >= 0) and np.all(values <= 1) and abs(float(np.sum(values)) - 1.0) < 0.05:
            return float(values[1])  # already probabilities; index 1 = positive/blood
        values = values - np.max(values)
        exp_values = np.exp(values)
        probabilities = exp_values / np.sum(exp_values)
        return float(probabilities[1])

    # Multi-class fallback
    values = values - np.max(values)
    exp_values = np.exp(values)
    probabilities = exp_values / np.sum(exp_values)
    return float(probabilities[-1])


def predict_blood(interpreter, frame):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_detail = input_details[0]
    output_detail = output_details[0]

    image = preprocess_blood(frame, input_detail)

    if list(image.shape) != list(input_detail["shape"]):
        try:
            interpreter.resize_tensor_input(input_detail["index"], image.shape, strict=False)
            interpreter.allocate_tensors()
            input_detail = interpreter.get_input_details()[0]
            output_detail = interpreter.get_output_details()[0]
        except Exception:
            pass

    interpreter.set_tensor(input_detail["index"], image)
    interpreter.invoke()
    output = interpreter.get_tensor(output_detail["index"])

    if output_detail["dtype"] in (np.uint8, np.int8):
        scale, zero_point = output_detail.get("quantization", (0.0, 0))
        if scale is not None and scale > 0:
            output = (output.astype(np.float32) - zero_point) * scale

    probability = convert_tflite_output(output, output_detail)
    return float(np.clip(probability, 0.0, 1.0))


# ============================================================
# VIDEO ANALYSIS
# ============================================================

def analyze_video(video_path, violence_model, blood_model):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    duration = (total_frames / fps) if total_frames > 0 else 0.0

    if total_frames <= MAX_FRAMES:
        positions = np.arange(total_frames)
    else:
        positions = np.linspace(0, total_frames - 1, MAX_FRAMES, dtype=np.int32)

    violence_scores, blood_scores = [], []
    progress = st.progress(0)
    status = st.empty()

    for i, position in enumerate(positions):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(position))
        success, frame = cap.read()
        if not success:
            continue

        violence_scores.append(predict_violence(violence_model, frame))
        blood_scores.append(predict_blood(blood_model, frame))

        progress.progress(int(((i + 1) / len(positions)) * 100))
        status.write(f"Analyzing frame {i + 1} / {len(positions)}")

    cap.release()
    progress.empty()
    status.empty()

    if len(violence_scores) == 0:
        raise RuntimeError("No valid frames could be analyzed.")

    return {
        "violence_probability": float(np.mean(violence_scores)),
        "blood_probability": float(np.mean(blood_scores)),
        "frames_analyzed": len(violence_scores),
        "total_frames": total_frames,
        "fps": fps,
        "duration": duration,
    }


# ============================================================
# SIDEBAR (kept minimal — advanced/debug info only)
# ============================================================

with st.sidebar:
    st.markdown("### ⚙️ Status")
    st.write("🟢 Violence model loaded" if violence_exists else "🔴 Violence model missing")
    st.write("🟢 Blood model loaded" if blood_exists else "🔴 Blood model missing")
    st.divider()
    st.caption(f"🎯 Violence threshold: {VIOLENCE_THRESHOLD * 100:.0f}%")
    st.caption(f"🎯 Blood threshold: {BLOOD_THRESHOLD * 100:.0f}%")
    st.caption(f"🎞️ Frames sampled per video: up to {MAX_FRAMES}")

if not violence_exists or not blood_exists:
    st.error("❌ One or more required models are missing. Check the sidebar for details.")
    st.stop()


# ============================================================
# UPLOAD
# ============================================================

IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp"]
VIDEO_EXTENSIONS = ["mp4", "avi", "mov", "mkv", "webm"]

uploaded_file = st.file_uploader(
    "📤 Upload the video or image you're about to post",
    type=VIDEO_EXTENSIONS + IMAGE_EXTENSIONS,
)

if uploaded_file is None:
    st.info("👆 Upload a video or image to check it for blood and violence before posting.")
    st.stop()

video_bytes = uploaded_file.getvalue()
is_image = os.path.splitext(uploaded_file.name)[1].lower().lstrip(".") in IMAGE_EXTENSIONS

if is_image:
    st.image(video_bytes)
else:
    st.video(video_bytes)

file_size_mb = len(video_bytes) / (1024 * 1024)
st.caption(f"🎬 {uploaded_file.name} · {file_size_mb:.2f} MB")


# ============================================================
# ANALYZE
# ============================================================

if st.button("🔍 Check before posting", type="primary", use_container_width=True):

    temp_path = None

    try:
        extension = os.path.splitext(uploaded_file.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as temp:
            temp.write(video_bytes)
            temp_path = temp.name

        with st.spinner("Loading models..."):
            violence_model = load_violence_model()
            blood_model = load_blood_model()

        if is_image:
            st.subheader("Analyzing your image")
            frame = cv2.imdecode(np.frombuffer(video_bytes, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError("Could not read the uploaded image.")
            results = {
                "violence_probability": predict_violence(violence_model, frame),
                "blood_probability": predict_blood(blood_model, frame),
                "frames_analyzed": 1,
                "total_frames": 1,
                "fps": 0.0,
                "duration": 0.0,
            }
        else:
            st.subheader("Analyzing your video")
            results = analyze_video(temp_path, violence_model, blood_model)

        violence_probability = results["violence_probability"]
        blood_probability = results["blood_probability"]
        violence_percentage = violence_probability * 100
        blood_percentage = blood_probability * 100

        violence_detected = violence_probability >= VIOLENCE_THRESHOLD
        blood_detected = blood_probability >= BLOOD_THRESHOLD
        flagged = violence_detected or blood_detected

        # --------------------------------------------------
        # Top-line verdict — the thing a poster actually needs
        # --------------------------------------------------
        st.divider()

        if flagged:
            reasons = []
            if violence_detected:
                reasons.append("violence")
            if blood_detected:
                reasons.append("blood")
            st.markdown(
                f'<div class="verdict-flag">'
                f'<h2>⚠️ Review before posting</h2>'
                f'<p>Detected: {" and ".join(reasons)}</p>'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="verdict-safe">'
                "<h2>✅ Safe to post</h2>"
                "<p>No blood or violence detected — you're good to go 🎉</p>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.balloons()

        # --------------------------------------------------
        # Breakdown
        # --------------------------------------------------
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="result-card card-violence">', unsafe_allow_html=True)
            st.markdown("#### ⚠️ Violence")
            st.markdown(f'<div class="percentage">{violence_percentage:.1f}%</div>', unsafe_allow_html=True)
            st.progress(violence_probability)
            badge = "🚩 Flagged" if violence_detected else "✅ Clear"
            st.markdown(f'<span class="badge">{badge}</span>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="result-card card-blood">', unsafe_allow_html=True)
            st.markdown("#### 🩸 Blood")
            st.markdown(f'<div class="percentage">{blood_percentage:.1f}%</div>', unsafe_allow_html=True)
            st.progress(blood_probability)
            badge = "🚩 Flagged" if blood_detected else "✅ Clear"
            st.markdown(f'<span class="badge">{badge}</span>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # --------------------------------------------------
        # Details (collapsed — advanced info, not front and center)
        # --------------------------------------------------
        with st.expander("Analysis details"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Frames analyzed", results["frames_analyzed"])
            c2.metric("Total frames", results["total_frames"])
            c3.metric("FPS", f'{results["fps"]:.1f}')
            c4.metric("Duration", f'{results["duration"]:.2f}s')

            st.write(f"Violence threshold: **{VIOLENCE_THRESHOLD * 100:.1f}%**")
            st.write(f"Blood threshold: **{BLOOD_THRESHOLD * 100:.1f}%**")

            blood_input, blood_output = get_tflite_info(blood_model)
            st.caption(f"Violence model input shape: {violence_model.input_shape}")
            st.caption(f"Blood model input shape: {blood_input['shape']} ({blood_input['dtype']})")

        st.info(
            "These percentages are model estimates based on sampled frames, "
            "not a guaranteed measurement of real-world content — use your own judgment too."
        )

    except Exception as e:
        st.error("❌ Analysis failed.")
        st.exception(e)

    finally:
        if temp_path is not None and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass