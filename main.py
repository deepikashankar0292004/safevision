import os
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Violence Detection",
    page_icon="🎥",
    layout="centered"
)

st.title("🎥 Violence Detection")
st.write(
    "Upload a video and test the trained violence detection model."
)


# ============================================================
# MODEL
# ============================================================

MODEL_PATH = (
    r"C:\Users\balaj\OneDrive\Desktop\set"
    r"\violence_detection_model.h5"
)


@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    size = os.path.getsize(MODEL_PATH)

    if size < 1_000_000:
        raise ValueError(
            f"Model file is only {size} bytes."
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


# ============================================================
# LOAD MODEL
# ============================================================

try:

    with st.spinner("Loading model..."):
        model = load_model()

    st.success("✅ Model loaded successfully")

except Exception as e:

    st.error("❌ Model loading failed")

    st.code(str(e))

    st.stop()


# ============================================================
# MODEL INFORMATION
# ============================================================

st.subheader("Model Information")

st.write(
    "**Input shape:**",
    model.input_shape
)

st.write(
    "**Output shape:**",
    model.output_shape
)


# ============================================================
# VERIFY INPUT SHAPE
# ============================================================

input_shape = model.input_shape

if isinstance(input_shape, list):
    input_shape = input_shape[0]

try:

    FRAMES = int(input_shape[1])
    HEIGHT = int(input_shape[2])
    WIDTH = int(input_shape[3])
    CHANNELS = int(input_shape[4])

except Exception:

    st.error(
        f"Unsupported model input shape: {input_shape}"
    )

    st.stop()


if CHANNELS != 3:

    st.error(
        f"Expected RGB model, but channels = {CHANNELS}"
    )

    st.stop()


st.info(
    f"Model expects {FRAMES} frames "
    f"of {WIDTH} × {HEIGHT} RGB images."
)


# ============================================================
# VIDEO UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload a video",
    type=[
        "mp4",
        "avi",
        "mov",
        "mkv"
    ]
)


# ============================================================
# EXTRACT FRAMES
# ============================================================

def extract_frames(video_path, num_frames):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(
            "Could not open video."
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if total_frames <= 0:
        cap.release()

        raise ValueError(
            "Could not determine video frame count."
        )

    # Select frames evenly throughout video
    frame_indices = np.linspace(
        0,
        total_frames - 1,
        num_frames
    ).astype(int)

    frames = []

    for frame_index in frame_indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = cap.read()

        if not success:
            continue

        # OpenCV BGR -> RGB
        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Resize to model input
        frame = cv2.resize(
            frame,
            (WIDTH, HEIGHT)
        )

        frame = frame.astype(
            np.float32
        )

        # Normalize
        frame = frame / 255.0

        frames.append(frame)

    cap.release()

    if len(frames) == 0:

        raise ValueError(
            "No frames could be extracted."
        )

    # If fewer frames were successfully read,
    # duplicate the last frame.
    while len(frames) < num_frames:

        frames.append(
            frames[-1].copy()
        )

    # Keep exactly num_frames
    frames = frames[:num_frames]

    return np.array(
        frames,
        dtype=np.float32
    ), total_frames, fps


# ============================================================
# DISPLAY VIDEO
# ============================================================

if uploaded_file is not None:

    # Create temp folder
    os.makedirs(
        "temp",
        exist_ok=True
    )

    video_path = os.path.join(
        "temp",
        uploaded_file.name
    )

    with open(
        video_path,
        "wb"
    ) as f:

        f.write(
            uploaded_file.getbuffer()
        )

    st.video(
        video_path
    )

    # ========================================================
    # TEST BUTTON
    # ========================================================

    if st.button(
        "🚀 TEST VIDEO",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Extracting video frames..."
            ):

                frames, total_frames, fps = (
                    extract_frames(
                        video_path,
                        FRAMES
                    )
                )

            st.success(
                f"Extracted {len(frames)} frames"
            )

            # ====================================================
            # SHOW SHAPE
            # ====================================================

            st.write(
                "**Prepared input shape:**",
                frames.shape
            )

            # Add batch dimension
            input_data = np.expand_dims(
                frames,
                axis=0
            )

            st.write(
                "**Final model input shape:**",
                input_data.shape
            )

            # Expected:
            #
            # (1, 16, 120, 120, 3)

            # ====================================================
            # PREDICT
            # ====================================================

            with st.spinner(
                "Running violence detection..."
            ):

                prediction = model.predict(
                    input_data,
                    verbose=0
                )

            prediction = np.asarray(
                prediction
            )

            # ====================================================
            # RAW OUTPUT
            # ====================================================

            st.subheader(
                "Raw Model Output"
            )

            st.code(
                str(prediction)
            )

            scores = prediction.reshape(-1)

            st.write(
                "Output values:",
                scores.tolist()
            )

            # ====================================================
            # PROCESS OUTPUT
            # ====================================================

            if len(scores) == 1:

                raw = float(
                    scores[0]
                )

                # Sigmoid output
                if raw < 0 or raw > 1:

                    probability = float(
                        tf.sigmoid(
                            raw
                        ).numpy()
                    )

                else:

                    probability = raw

                violence = probability

                non_violence = (
                    1.0 - probability
                )

            elif len(scores) == 2:

                # Already probabilities?
                if (
                    np.all(scores >= 0)
                    and
                    np.all(scores <= 1)
                    and
                    abs(
                        float(
                            np.sum(scores)
                        ) - 1.0
                    ) < 0.05
                ):

                    probabilities = scores

                else:

                    probabilities = (
                        tf.nn.softmax(
                            scores
                        ).numpy()
                    )

                # Assumption:
                #
                # class 0 = Non-Violence
                # class 1 = Violence

                non_violence = float(
                    probabilities[0]
                )

                violence = float(
                    probabilities[1]
                )

            else:

                st.error(
                    f"Unexpected output size: "
                    f"{len(scores)}"
                )

                st.stop()

            # ====================================================
            # PERCENTAGES
            # ====================================================

            violence_percent = (
                violence * 100
            )

            non_violence_percent = (
                non_violence * 100
            )

            # Clamp
            violence_percent = min(
                max(
                    violence_percent,
                    0
                ),
                100
            )

            non_violence_percent = min(
                max(
                    non_violence_percent,
                    0
                ),
                100
            )

            # ====================================================
            # RESULT
            # ====================================================

            st.divider()

            st.subheader(
                "Prediction"
            )

            if violence_percent >= 50:

                st.error(
                    f"🚨 VIOLENCE"
                )

                confidence = (
                    violence_percent
                )

            else:

                st.success(
                    f"✅ NON-VIOLENCE"
                )

                confidence = (
                    non_violence_percent
                )

            # ====================================================
            # CONFIDENCE
            # ====================================================

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            # ====================================================
            # VIOLENCE SCORE
            # ====================================================

            st.write(
                f"### 🔴 Violence "
                f"{violence_percent:.2f}%"
            )

            st.progress(
                int(
                    violence_percent
                )
            )

            # ====================================================
            # NON-VIOLENCE SCORE
            # ====================================================

            st.write(
                f"### 🟢 Non-Violence "
                f"{non_violence_percent:.2f}%"
            )

            st.progress(
                int(
                    non_violence_percent
                )
            )

            # ====================================================
            # VIDEO INFORMATION
            # ====================================================

            st.divider()

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Frames Used",
                    FRAMES
                )

            with col2:

                st.metric(
                    "Frame Size",
                    f"{WIDTH}×{HEIGHT}"
                )

            with col3:

                st.metric(
                    "FPS",
                    f"{fps:.1f}"
                )

        except Exception as e:

            st.error(
                "❌ Prediction failed"
            )

            st.code(
                str(e)
            )