import os
import tempfile

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# PyTorch is optional: it is only needed for the .pth blood model.
try:
    import torch
    import torchvision

    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


# ============================================================
# CONFIGURATION
# ============================================================

APP_DIR = os.path.dirname(os.path.abspath(__file__))

VIOLENCE_MODEL_PATH = os.path.join(APP_DIR, "violence_model_final.keras")
WEAPON_MODEL_PATH = os.path.join(APP_DIR, "weapon_detectorm.tflite")
BLOOD_PTH_PATH = os.path.join(APP_DIR, "best_blood_mobilenetv3.pth")
BLOOD_TFLITE_FALLBACK = os.path.join(APP_DIR, "blood_mobilenetv3.tflite")

VIOLENCE_IMAGE_SIZE = 160
BLOOD_IMAGE_SIZE = 160  # matches training resolution reported in the paper
BLOOD_CLASS_INDEX = 1  # dataset: 0 = non_blood, 1 = blood

MAX_FRAMES = 80

THRESHOLDS = {
    "Violence": 0.48,
    "Weapon": 0.50,
    "Blood": 0.50,
}

COLORS = {
    "Violence": "#D9534F",
    "Weapon": "#E08E2B",
    "Blood": "#8E2A2A",
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp"]
VIDEO_EXTENSIONS = ["mp4", "avi", "mov", "mkv", "webm"]


# ============================================================
# PAGE CONFIG + STYLE (clean, neutral)
# ============================================================

st.set_page_config(page_title="SafeVision", page_icon="🛡️", layout="centered")

st.markdown(
    """
    <style>
    .stApp { background: #F7F7F5; }
    .block-container { padding-top: 2.2rem; max-width: 860px; }

    h1, h2, h3, h4 { color: #1F2328; letter-spacing: -0.01em; }

    .app-header { margin-bottom: 1.4rem; }
    .app-title { font-size: 30px; font-weight: 700; color: #1F2328; margin: 0; }
    .app-sub { font-size: 15px; color: #5F6368; margin-top: 4px; }

    .verdict {
        border-radius: 10px;
        padding: 16px 20px;
        border: 1px solid;
        margin: 6px 0 18px 0;
    }
    .verdict h3 { margin: 0 0 2px 0; font-size: 19px; }
    .verdict p { margin: 0; color: #3C4043; font-size: 14px; }
    .verdict-safe { background: #F0F7F1; border-color: #B9DBC0; }
    .verdict-safe h3 { color: #1E6B34; }
    .verdict-flag { background: #FBF1F0; border-color: #EDC3BF; }
    .verdict-flag h3 { color: #A1312A; }

    .status-row { display: flex; gap: 10px; margin-bottom: 18px; }
    .status {
        flex: 1;
        background: #FFFFFF;
        border: 1px solid #E3E3E0;
        border-radius: 10px;
        padding: 12px 14px;
    }
    .status .name { font-size: 13px; color: #5F6368; }
    .status .state { font-size: 16px; font-weight: 600; margin-top: 2px; }
    .state-ok { color: #1E6B34; }
    .state-hit { color: #A1312A; }

    div[data-testid="stFileUploaderDropzone"] {
        background: #FFFFFF;
        border: 1px dashed #C7C7C2;
        border-radius: 10px;
    }

    .stButton > button {
        background: #1F2328;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.6em 1.2em;
    }
    .stButton > button:hover { background: #3A3F45; color: #FFFFFF; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="app-header">'
    '<p class="app-title">🛡️ SafeVision</p>'
    '<p class="app-sub">Check a video or image for violence, weapons and blood before you post it.</p>'
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_violence_model():
    return tf.keras.models.load_model(VIOLENCE_MODEL_PATH, compile=False)


@st.cache_resource
def load_tflite(path):
    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    return interpreter


@st.cache_resource
def load_blood_pth():
    model = torchvision.models.mobilenet_v3_small(weights=None, num_classes=2)
    state = torch.load(BLOOD_PTH_PATH, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def blood_backend():
    """Use the .pth model when PyTorch is installed, otherwise the TFLite copy."""
    if TORCH_AVAILABLE and os.path.isfile(BLOOD_PTH_PATH):
        return "pth"
    if os.path.isfile(BLOOD_TFLITE_FALLBACK):
        return "tflite"
    return None


# ============================================================
# PREPROCESSING + PREDICTION
# ============================================================

def to_probability(output):
    values = np.squeeze(np.asarray(output, dtype=np.float32)).reshape(-1)
    if values.size == 1:
        v = float(values[0])
        return v if 0.0 <= v <= 1.0 else float(1.0 / (1.0 + np.exp(-np.clip(v, -50, 50))))
    if np.all(values >= 0) and np.all(values <= 1) and abs(float(values.sum()) - 1.0) < 0.05:
        probs = values
    else:
        e = np.exp(values - values.max())
        probs = e / e.sum()
    return float(probs[1] if probs.size == 2 else probs[-1])


def predict_violence_batch(model, frames):
    batch = np.stack(
        [
            cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (VIOLENCE_IMAGE_SIZE, VIOLENCE_IMAGE_SIZE))
            for f in frames
        ]
    ).astype(np.float32)  # model trained on 0-255 input
    preds = model.predict(batch, verbose=0)
    return [float(np.clip(to_probability(p), 0, 1)) for p in preds]


def predict_tflite(interpreter, frame, imagenet_norm=False):
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    shape = inp["shape"]

    if shape[-1] == 3:
        h, w, layout = int(shape[1]), int(shape[2]), "NHWC"
    else:
        h, w, layout = int(shape[2]), int(shape[3]), "NCHW"

    image = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (w, h))
    dtype = inp["dtype"]

    if dtype == np.float32:
        image = image.astype(np.float32)
        if imagenet_norm:
            image = (image / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    elif dtype == np.uint8:
        image = image.astype(np.uint8)
    elif dtype == np.int8:
        scale, zero = inp["quantization"]
        image = np.round(image.astype(np.float32) / scale + zero).astype(np.int8)

    image = np.expand_dims(image, 0)
    if layout == "NCHW":
        image = np.transpose(image, (0, 3, 1, 2))

    interpreter.set_tensor(inp["index"], image.astype(dtype))
    interpreter.invoke()
    output = interpreter.get_tensor(out["index"])

    if out["dtype"] in (np.uint8, np.int8):
        scale, zero = out["quantization"]
        if scale:
            output = (output.astype(np.float32) - zero) * scale

    return float(np.clip(to_probability(output), 0, 1))


def predict_blood_pth_batch(model, frames):
    batch = []
    for f in frames:
        img = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (BLOOD_IMAGE_SIZE, BLOOD_IMAGE_SIZE))
        img = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        batch.append(img.transpose(2, 0, 1))
    with torch.no_grad():
        logits = model(torch.from_numpy(np.stack(batch)))
        probs = torch.softmax(logits, dim=1)[:, BLOOD_CLASS_INDEX]
    return [float(p) for p in probs.numpy()]


# ============================================================
# FRAME EXTRACTION
# ============================================================

def read_video_frames(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video.")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0

    positions = np.arange(total) if total <= MAX_FRAMES else np.linspace(0, total - 1, MAX_FRAMES, dtype=np.int32)

    frames, times = [], []
    for pos in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
            times.append(pos / fps)
    cap.release()

    if not frames:
        raise RuntimeError("No frames could be read from the video.")
    return frames, times


def score_frames(frames):
    progress = st.progress(0.0, text="Loading models…")

    violence_model = load_violence_model()
    weapon_model = load_tflite(WEAPON_MODEL_PATH)
    backend = blood_backend()

    progress.progress(0.1, text="Checking for violence…")
    violence = predict_violence_batch(violence_model, frames)

    weapon = []
    for i, f in enumerate(frames):
        weapon.append(predict_tflite(weapon_model, f))
        progress.progress(0.1 + 0.45 * (i + 1) / len(frames), text="Checking for weapons…")

    progress.progress(0.6, text="Checking for blood…")
    if backend == "pth":
        blood = predict_blood_pth_batch(load_blood_pth(), frames)
    else:
        blood_model = load_tflite(BLOOD_TFLITE_FALLBACK)
        blood = [predict_tflite(blood_model, f, imagenet_norm=True) for f in frames]

    progress.empty()
    return {"Violence": violence, "Weapon": weapon, "Blood": blood}


# ============================================================
# CHARTS
# ============================================================

def frame_chart(times, scores):
    rows = []
    for name, values in scores.items():
        for frame_no, (t, v) in enumerate(zip(times, values), start=1):
            rows.append({"Frame": frame_no, "Time (s)": round(t, 2), "Model": name, "Score": v})
    df = pd.DataFrame(rows)

    charts = []
    for name in scores:
        sub = df[df["Model"] == name]
        y_enc = alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), axis=None)
        base = alt.Chart(sub).encode(
            x=alt.X("Time (s):Q", title="Time (seconds)"),
            y=y_enc,
            tooltip=["Frame", "Time (s)"],
        )
        area = base.mark_area(opacity=0.18, color=COLORS[name])
        line = base.mark_line(color=COLORS[name], strokeWidth=2)
        hits = base.transform_filter(alt.datum.Score >= THRESHOLDS[name]).mark_circle(
            size=45, color=COLORS[name], opacity=1
        )
        rule = alt.Chart(pd.DataFrame({"y": [THRESHOLDS[name]]})).mark_rule(
            strokeDash=[4, 4], color="#9AA0A6"
        ).encode(y=alt.Y("y:Q", scale=alt.Scale(domain=[0, 1]), axis=None))

        charts.append(
            (area + line + hits + rule).properties(height=110, width=700, title=name)
        )

    return (
        alt.vconcat(*charts, spacing=14)
        .resolve_scale(x="shared")
        .configure_view(stroke=None)
        .configure_axis(grid=False, labelColor="#5F6368", titleColor="#5F6368", domainColor="#D0D0CC")
        .configure_title(anchor="start", fontSize=13, color="#1F2328", fontWeight=600)
    )


def image_chart(scores):
    df = pd.DataFrame({"Model": list(scores), "Score": [v[0] for v in scores.values()]})
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=22).encode(
        y=alt.Y("Model:N", title=None, sort=list(scores)),
        x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), axis=None),
        color=alt.Color("Model:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())), legend=None),
    )
    ticks = alt.Chart(
        pd.DataFrame({"Model": list(THRESHOLDS), "t": list(THRESHOLDS.values())})
    ).mark_tick(color="#5F6368", thickness=2, size=28).encode(y="Model:N", x="t:Q")
    return (bars + ticks).properties(height=150, width="container").configure_view(stroke=None).configure_axis(
        grid=False, labelColor="#1F2328", domain=False, ticks=False
    )


# ============================================================
# SIDEBAR
# ============================================================

backend = blood_backend()

with st.sidebar:
    st.markdown("### Models")
    st.write(("✅" if os.path.isfile(VIOLENCE_MODEL_PATH) else "❌") + " Violence")
    st.write(("✅" if os.path.isfile(WEAPON_MODEL_PATH) else "❌") + " Weapon")
    if backend == "pth":
        st.write("✅ Blood (PyTorch .pth)")
    elif backend == "tflite":
        st.write("⚠️ Blood (TFLite copy)")
        st.caption("PyTorch isn't installed, so the .tflite copy of the blood model is used instead of the .pth.")
    else:
        st.write("❌ Blood")
    st.divider()
    st.caption(f"Up to {MAX_FRAMES} frames are sampled per video. The dashed line on each graph is the detection threshold.")

if not os.path.isfile(VIOLENCE_MODEL_PATH) or not os.path.isfile(WEAPON_MODEL_PATH) or backend is None:
    st.error("One or more model files are missing. See the sidebar.")
    st.stop()


# ============================================================
# UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload a video or image",
    type=VIDEO_EXTENSIONS + IMAGE_EXTENSIONS,
)

if uploaded_file is None:
    st.stop()

data = uploaded_file.getvalue()
is_image = os.path.splitext(uploaded_file.name)[1].lower().lstrip(".") in IMAGE_EXTENSIONS

if is_image:
    st.image(data)
else:
    st.video(data)

if not st.button("Check before posting", use_container_width=True):
    st.stop()


# ============================================================
# ANALYZE
# ============================================================

temp_path = None
try:
    if is_image:
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Could not read the uploaded image.")
        frames, times = [frame], [0.0]
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(data)
            temp_path = tmp.name
        frames, times = read_video_frames(temp_path)

    scores = score_frames(frames)

    # A category is flagged if any sampled frame crosses its threshold.
    detected = {name: any(v >= THRESHOLDS[name] for v in values) for name, values in scores.items()}
    hits = [name for name, d in detected.items() if d]

    if hits:
        st.markdown(
            '<div class="verdict verdict-flag"><h3>Review before posting</h3>'
            f"<p>Detected: {', '.join(h.lower() for h in hits)}.</p></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="verdict verdict-safe"><h3>Looks safe to post</h3>'
            "<p>No violence, weapons or blood were detected.</p></div>",
            unsafe_allow_html=True,
        )

    status_html = "".join(
        f'<div class="status"><div class="name">{name}</div>'
        f'<div class="state {"state-hit" if detected[name] else "state-ok"}">'
        f'{"Detected" if detected[name] else "Not detected"}</div></div>'
        for name in scores
    )
    st.markdown(f'<div class="status-row">{status_html}</div>', unsafe_allow_html=True)

    if is_image:
        st.markdown("#### Model scores")
        st.altair_chart(image_chart(scores))
        st.caption("The grey mark on each bar is the detection threshold.")
    else:
        st.markdown("#### Frame-by-frame")
        st.altair_chart(frame_chart(times, scores))
        st.caption(
            f"{len(frames)} frames sampled. Dots mark frames above the threshold (dashed line)."
        )

        # Thumbnails of the frames that crossed a threshold
        flagged_idx = [
            i for i in range(len(frames)) if any(scores[n][i] >= THRESHOLDS[n] for n in scores)
        ]
        if flagged_idx:
            st.markdown("#### Flagged frames")
            step = max(1, len(flagged_idx) // 8)
            picks = flagged_idx[::step][:8]
            cols = st.columns(4)
            for k, i in enumerate(picks):
                labels = [n for n in scores if scores[n][i] >= THRESHOLDS[n]]
                cols[k % 4].image(
                    cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB),
                    caption=f"{times[i]:.1f}s · {', '.join(labels)}",
                )

    st.caption("These are model estimates, not a guarantee. Use your own judgment too.")

except Exception as e:
    st.error("Analysis failed.")
    st.exception(e)

finally:
    if temp_path and os.path.exists(temp_path):
        try:
            os.remove(temp_path)
        except Exception:
            pass
