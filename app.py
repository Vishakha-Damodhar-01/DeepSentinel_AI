import os
import tempfile
import threading
from pathlib import Path

import av
import cv2a
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration


# ---------------- CONFIG ----------------
st.set_page_config(page_title="DeepSentinel | Cyber Intelligence", layout="wide")

# ---------------- PREMIUM WHITE & TEAL UI ----------------
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top right, #f0fdfa, #f8fafc);
    color: #0f172a;
    font-family: 'Inter', system-ui, sans-serif;
}
.title {
    text-align: center;
    font-size: 64px;
    font-weight: 900;
    background: linear-gradient(90deg, #0d9488, #06b6d4, #0284c7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-shadow: 0 10px 30px rgba(6, 182, 212, 0.15);
    margin-bottom: 5px;
    letter-spacing: -2px;
}
.subtitle {
    text-align: center;
    font-size: 14px;
    font-weight: 700;
    color: #64748b;
    letter-spacing: 0.3em;
    margin-bottom: 40px;
    text-transform: uppercase;
}
.card {
    background: rgba(255, 255, 255, 0.8);
    border-radius: 24px;
    padding: 24px;
    backdrop-filter: blur(20px);
    border: 1px solid rgba(13, 148, 136, 0.12);
    box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.04),
                0 1px 3px rgba(0, 0, 0, 0.02);
    margin-bottom: 20px;
}
.stButton > button {
    background: linear-gradient(90deg, #0d9488, #06b6d4);
    color: white !important;
    border-radius: 14px;
    border: none;
    padding: 12px 28px;
    font-weight: 700;
    letter-spacing: 0.05em;
    box-shadow: 0 4px 14px rgba(6, 182, 212, 0.3);
}
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid rgba(13, 148, 136, 0.1);
}
.metric-title {
    font-size: 11px;
    font-weight: 700;
    color: #64748b;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.metric-value {
    font-size: 28px;
    font-weight: 800;
    color: #0f172a;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<p class="title">DEEP<span style="color:#06b6d4;">SENTINEL</span></p>',
    unsafe_allow_html=True
)
st.markdown(
    '<p class="subtitle">Streamlit Cyber Intelligence Node</p>',
    unsafe_allow_html=True
)


# ---------------- MODEL CORE ----------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "deepfake_model_v2.keras"
CUSTOM_CASCADE_PATH = BASE_DIR / "haarcascade.xml"


@st.cache_resource
def load_deepfake_engine():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Make sure it is included in your GitHub repository."
        )
    return load_model(str(MODEL_PATH), compile=False)


@st.cache_resource
def load_face_detector():
    cascade_path = (
        str(CUSTOM_CASCADE_PATH)
        if CUSTOM_CASCADE_PATH.exists()
        else cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("Could not load the Haar face-detection cascade.")
    return detector


model = load_deepfake_engine()
face_cascade = load_face_detector()

if "history" not in st.session_state:
    st.session_state.history = []


# ---------------- PREPROCESSING & PREDICTION ----------------
def preprocess_face(face_bgr):
    """Prepare a BGR face crop in the same RGB/normalization format as training."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (128, 128))
    face_normalized = face_resized.astype("float32") / 255.0
    return np.expand_dims(face_normalized, axis=0)


def evaluate_frame(processed_patch):
    prediction = float(model.predict(processed_patch, verbose=0)[0][0])
    label = "FAKE" if prediction > 0.5 else "REAL"
    confidence = prediction if label == "FAKE" else 1.0 - prediction
    return label, float(confidence)


def add_history(scan_type, result, confidence):
    st.session_state.history.append({
        "Timestamp": pd.Timestamp.now().strftime("%H:%M:%S"),
        "Type": scan_type,
        "Result": result,
        "Confidence": f"{confidence * 100:.1f}%"
    })


# ---------------- WEBRTC LIVE WEBCAM PROCESSOR ----------------
class DeepSentinelVideoProcessor(VideoProcessorBase):
    """
    Runs on frames sent by the visitor's browser through WebRTC.
    It does not try to open webcam device 0 on the Streamlit server.
    """

    def __init__(self):
        self.detector = load_face_detector()
        self.lock = threading.Lock()
        self.latest_results = []

    def recv(self, video_frame):
        frame = video_frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5, minSize=(50, 50)
        )

        current_results = []

        for (x, y, w, h) in faces:
            face_crop = frame[y:y + h, x:x + w]
            if face_crop.size == 0:
                continue

            label, confidence = evaluate_frame(preprocess_face(face_crop))
            current_results.append((label, confidence))

            # OpenCV uses BGR colors.
            color = (60, 60, 235) if label == "FAKE" else (50, 190, 130)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)

            text = f"{label} | {confidence * 100:.1f}%"
            text_y = max(y - 12, 25)
            cv2.putText(
                frame, text, (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
                cv2.LINE_AA
            )

        if len(faces) == 0:
            cv2.putText(
                frame, "No face detected", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 120), 2
            )

        with self.lock:
            self.latest_results = current_results

        return av.VideoFrame.from_ndarray(frame, format="bgr24")


# ---------------- SIDEBAR ----------------
st.sidebar.markdown(
    "<h3 style='color:#0d9488; font-weight:800;'>TACTICAL INTERFACE</h3>",
    unsafe_allow_html=True
)
mode = st.sidebar.radio(
    "Analysis Spectrum",
    ["Image Patch", "Video Stream", "Live Webcam"]
)


# ---------------- STATUS SUMMARY ----------------
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        "<div class='card'><p class='metric-title'>Core Architecture</p>"
        "<p class='metric-value' style='color:#0d9488;'>CNN Engine</p></div>",
        unsafe_allow_html=True
    )
with c2:
    st.markdown(
        "<div class='card'><p class='metric-title'>Mission Profile</p>"
        "<p class='metric-value' style='color:#06b6d4;'>Active Node</p></div>",
        unsafe_allow_html=True
    )
with c3:
    st.markdown(
        f"<div class='card'><p class='metric-title'>Target Input</p>"
        f"<p class='metric-value'>{mode}</p></div>",
        unsafe_allow_html=True
    )


# ---------------- MAIN PANELS ----------------
left, right = st.columns([2, 1])

with left:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🎯 Neural Analysis Terminal")

    # -------- IMAGE ANALYSIS --------
    if mode == "Image Patch":
        uploaded_image = st.file_uploader(
            "Inject High-Resolution Target Image",
            type=["jpg", "jpeg", "png"],
            key="image_upload"
        )

        if uploaded_image:
            pil_image = Image.open(uploaded_image).convert("RGB")
            image_rgb = np.array(pil_image)
            st.image(pil_image, caption="Uploaded target image",
                     use_container_width=True)

            if st.button("EXECUTE NEURAL SCAN", key="scan_image"):
                image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.3, minNeighbors=5
                )

                if len(faces) == 0:
                    st.warning("No face detected. Try a clearer image.")
                else:
                    results = []
                    for (x, y, w, h) in faces:
                        face_crop = image_bgr[y:y + h, x:x + w]
                        label, confidence = evaluate_frame(
                            preprocess_face(face_crop)
                        )
                        results.append((label, confidence))
                        add_history("Image Scan", label, confidence)

                        color = (60, 60, 235) if label == "FAKE" else (50, 190, 130)
                        cv2.rectangle(
                            image_bgr, (x, y), (x + w, y + h), color, 3
                        )
                        cv2.putText(
                            image_bgr, f"{label} {confidence * 100:.0f}%",
                            (x, max(y - 10, 25)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
                        )

                    st.image(
                        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                        caption="Neural Mapping Analytics",
                        use_container_width=True
                    )
                    for index, (label, confidence) in enumerate(results, 1):
                        if label == "FAKE":
                            st.error(
                                f"Face {index}: Potentially manipulated "
                                f"({confidence * 100:.1f}% model confidence)"
                            )
                        else:
                            st.success(
                                f"Face {index}: Classified as REAL "
                                f"({confidence * 100:.1f}% model confidence)"
                            )

    # -------- VIDEO FILE ANALYSIS --------
    elif mode == "Video Stream":
        uploaded_video = st.file_uploader(
            "Inject Verification Stream (MP4)",
            type=["mp4", "mov", "avi"],
            key="video_upload"
        )

        if uploaded_video:
            video_bytes = uploaded_video.read()
            st.video(video_bytes)

            if st.button("RUN STREAM ANALYSIS", key="scan_video"):
                temp_path = None
                cap = None
                try:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".mp4"
                    ) as temp_file:
                        temp_file.write(video_bytes)
                        temp_path = temp_file.name

                    cap = cv2.VideoCapture(temp_path)
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if total_frames <= 0:
                        st.error("The uploaded video could not be read.")
                    else:
                        step = max(1, total_frames // 30)
                        confidence_values = []
                        verdicts = []
                        frame_id = 0
                        progress = st.progress(0)

                        while cap.isOpened():
                            ret, frame = cap.read()
                            if not ret:
                                break

                            if frame_id % step == 0:
                                gray = cv2.cvtColor(
                                    frame, cv2.COLOR_BGR2GRAY
                                )
                                faces = face_cascade.detectMultiScale(
                                    gray, 1.3, 5
                                )

                                for (x, y, w, h) in faces:
                                    face_crop = frame[y:y + h, x:x + w]
                                    label, confidence = evaluate_frame(
                                        preprocess_face(face_crop)
                                    )
                                    confidence_values.append(confidence)
                                    verdicts.append(label)

                            frame_id += 1
                            progress.progress(
                                min(frame_id / total_frames, 1.0)
                            )

                        progress.empty()

                        if confidence_values:
                            average_confidence = float(
                                np.mean(confidence_values)
                            )
                            fake_ratio = verdicts.count("FAKE") / len(verdicts)
                            final_verdict = (
                                "FAKE" if fake_ratio > 0.2 else "REAL"
                            )
                            add_history(
                                "Video Analysis",
                                final_verdict,
                                average_confidence
                            )

                            if final_verdict == "FAKE":
                                st.error(
                                    "Potential manipulation detected. "
                                    f"Average model confidence: "
                                    f"{average_confidence * 100:.1f}%"
                                )
                            else:
                                st.success(
                                    "Video classified as REAL by the model. "
                                    f"Average model confidence: "
                                    f"{average_confidence * 100:.1f}%"
                                )
                        else:
                            st.warning(
                                "Analysis complete: no face detected "
                                "in the sampled video frames."
                            )
                finally:
                    if cap is not None:
                        cap.release()
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)

    # -------- LIVE BROWSER WEBCAM --------
    elif mode == "Live Webcam":
        st.info(
            "Allow camera access in your browser, then press START. "
            "Your browser sends live frames to the app for analysis."
        )
        st.caption(
            "For privacy, camera access starts only after you press START. "
            "Press STOP when you finish."
        )

        webrtc_ctx = webrtc_streamer(
            key="deepsentinel-live-webcam",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=DeepSentinelVideoProcessor,
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 640},
                    "height": {"ideal": 480},
                    "frameRate": {"ideal": 15}
                },
                "audio": False
            },
            rtc_configuration=RTCConfiguration(
                {
                    "iceServers": [
                        {"urls": ["stun:stun.l.google.com:19302"]}
                    ]
                }
            ),
            async_processing=True
        )

        if webrtc_ctx.state.playing:
            st.success("Live webcam analysis is running.")
        else:
            st.caption("Webcam is stopped.")

        st.warning(
            "Predictions are model estimates, not forensic proof. "
            "Lighting, camera quality, face angle and model limitations "
            "can affect results."
        )

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------- TELEMETRY & AUDIT PANEL ----------------
with right:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📊 Intelligence Analytics")

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        total_scans = len(history_df)
        fake_count = int((history_df["Result"] == "FAKE").sum())
        real_count = int((history_df["Result"] == "REAL").sum())

        metric1, metric2 = st.columns(2)
        metric1.metric("Analyzed Assets", total_scans)
        metric2.metric("Threat Vectors", fake_count)

        fig, ax = plt.subplots(figsize=(4, 4))
        fig.patch.set_facecolor("none")
        ax.set_facecolor("none")
        counts = [fake_count, real_count]

        if sum(counts) > 0:
            ax.pie(
                counts,
                labels=["Manipulated", "Authentic"],
                colors=["#f43f5e", "#0d9488"],
                autopct="%1.1f%%",
                textprops={
                    "color": "#0f172a",
                    "weight": "bold",
                    "size": 11
                },
                startangle=90
            )
            ax.axis("equal")
            st.pyplot(fig)
            plt.close(fig)
    else:
        st.info("Awaiting analysis data.")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🧾 Secure Audit Logs")

    if st.session_state.history:
        for audit in st.session_state.history[-4:][::-1]:
            marker = "🔴" if audit["Result"] == "FAKE" else "🟢"
            st.write(
                f"`{audit['Timestamp']}` {marker} **{audit['Type']}** "
                f"➜ {audit['Result']} ({audit['Confidence']})"
            )
    else:
        st.caption("Logs clear. No audit signals detected.")

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------- HISTORICAL ANALYSIS LOGS ----------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("📁 Historical Analysis Logs Database")

if st.session_state.history:
    st.dataframe(
        pd.DataFrame(st.session_state.history),
        use_container_width=True,
        hide_index=True
    )
else:
    st.caption("No historical analysis records yet.")

st.markdown("</div>", unsafe_allow_html=True)
