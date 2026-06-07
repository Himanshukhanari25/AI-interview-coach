import hashlib
import os
import random
import re
import sqlite3
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from gemini_evaluation import evaluate_answer
from speech_analysis import analyze_speech, record_audio, speech_to_text

try:
    import av
    from streamlit_webrtc import VideoProcessorBase, VideoTransformerBase, webrtc_streamer
    WEBRTC_IMPORT_ERROR = None
except Exception as exc:
    av = None
    VideoProcessorBase = object
    VideoTransformerBase = object
    webrtc_streamer = None
    WEBRTC_IMPORT_ERROR = str(exc)

try:
    from tensorflow.keras.models import load_model
    TENSORFLOW_IMPORT_ERROR = None
except Exception as exc:
    load_model = None
    TENSORFLOW_IMPORT_ERROR = str(exc)


APP_TITLE = "AI Interview Coach"
DB_PATH = "users.db"
QUESTION_PATH = "interview_questions.csv"
EMOTION_MODEL_PATH = "emotion_model.h5"
AUDIO_PATH = "audio.wav"

EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
POSITIVE_EMOTIONS = {"Happy", "Neutral", "Surprise"}
EMOTION_COLORS = {
    "Angry": "#ef4444",
    "Disgust": "#16a34a",
    "Fear": "#9333ea",
    "Happy": "#f59e0b",
    "Sad": "#2563eb",
    "Surprise": "#ec4899",
    "Neutral": "#64748b",
    "Not captured": "#94a3b8",
}
RTC_CONFIGURATION = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}


st.set_page_config(page_title=APP_TITLE, page_icon="AI", layout="wide")
load_dotenv("gemini_api_key.env")
load_dotenv()


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT NOT NULL,
            name TEXT NOT NULL,
            email TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def hash_password(password):
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def create_user(username, password, name, email):
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO users (username, password, name, email) VALUES (?, ?, ?, ?)",
            (username.strip(), hash_password(password), name.strip(), email.strip()),
        )
        conn.commit()
        return True, "Account created. Please login."
    except sqlite3.IntegrityError:
        return False, "Username already exists."
    finally:
        conn.close()


def authenticate_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT username, name, email FROM users WHERE username = ? AND password = ?",
        (username.strip(), hash_password(password)),
    )
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    return {"username": row[0], "name": row[1], "email": row[2]}


@st.cache_data
def load_questions():
    fallback = pd.DataFrame(
        [
            {"type": "HR", "question": "Tell me about yourself"},
            {"type": "HR", "question": "Why should we hire you?"},
            {"type": "HR", "question": "What are your strengths?"},
            {"type": "Technical", "question": "What is machine learning?"},
            {"type": "Technical", "question": "Explain the working of a CNN."},
            {"type": "Technical", "question": "What is object-oriented programming?"},
        ]
    )
    if not os.path.exists(QUESTION_PATH):
        return fallback

    try:
        data = pd.read_csv(QUESTION_PATH)
        if {"type", "question"}.issubset(data.columns):
            return data.dropna(subset=["type", "question"])
    except Exception:
        pass
    return fallback


@st.cache_resource
def load_emotion_assets():
    if load_model is None or not os.path.exists(EMOTION_MODEL_PATH):
        if load_model is None:
            return None, None, f"TensorFlow/Keras could not be imported: {TENSORFLOW_IMPORT_ERROR}"
        return None, None, f"Missing emotion model file: {EMOTION_MODEL_PATH}"
    try:
        model = load_model(EMOTION_MODEL_PATH)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if cascade.empty():
            return None, None, "OpenCV could not load the frontal face cascade."
        return model, cascade, None
    except Exception as exc:
        return None, None, str(exc)


def parse_score(feedback):
    match = re.search(r"Score:\s*(\d+)\s*/\s*10", feedback or "", re.IGNORECASE)
    return max(1, min(10, int(match.group(1)))) if match else 5


def get_question_set(question_type, count):
    data = load_questions()
    filtered = data[data["type"].str.lower() == question_type.lower()]["question"].tolist()
    if not filtered:
        filtered = data["question"].tolist()
    if count <= len(filtered):
        return random.sample(filtered, count)
    questions = filtered.copy()
    questions.extend(random.choices(filtered, k=count - len(filtered)))
    random.shuffle(questions)
    return questions


def detect_emotion_from_image(image):
    model, cascade, _ = load_emotion_assets()
    if model is None or cascade is None:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    if len(faces) == 0:
        return {"emotion": "Neutral", "confidence": 0.0, "face_count": 0}

    results = []
    for x, y, w, h in faces:
        face = gray[y : y + h, x : x + w]
        face = cv2.resize(face, (48, 48))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=(0, -1))
        prediction = model.predict(face, verbose=0)[0]
        index = int(np.argmax(prediction))
        results.append((EMOTION_LABELS[index], float(prediction[index]) * 100))

    emotion, confidence = max(results, key=lambda item: item[1])
    return {"emotion": emotion, "confidence": round(confidence, 2), "face_count": len(faces)}


class LiveEmotionProcessor(VideoProcessorBase):
    def __init__(self):
        self.model, self.cascade, self.asset_error = load_emotion_assets()
        self.reset_summary()

    def reset_summary(self):
        self.frame_count = 0
        self.current_emotion = "Neutral"
        self.current_confidence = 0.0
        self.emotion_counts = {emotion: 0 for emotion in EMOTION_LABELS}
        self.timeline = []

    def _predict_faces(self, image):
        if self.model is None or self.cascade is None:
            return []

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        predictions = []

        for x, y, w, h in faces:
            face = gray[y : y + h, x : x + w]
            face = cv2.resize(face, (48, 48))
            face = face.astype("float32") / 255.0
            face = np.expand_dims(face, axis=(0, -1))
            scores = self.model.predict(face, verbose=0)[0]
            index = int(np.argmax(scores))
            emotion = EMOTION_LABELS[index]
            confidence = float(scores[index]) * 100
            predictions.append((emotion, confidence, (x, y, w, h)))

        return predictions

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        self.frame_count += 1

        predictions = self._predict_faces(image) if self.frame_count % 6 == 0 else []
        if predictions:
            emotion, confidence, _ = max(predictions, key=lambda item: item[1])
            self.current_emotion = emotion
            self.current_confidence = round(confidence, 2)
            self.emotion_counts[emotion] += 1
            self.timeline.append(
                {
                    "frame": self.frame_count,
                    "emotion": emotion,
                    "confidence": round(confidence, 2),
                }
            )
            self.timeline = self.timeline[-120:]

        for emotion, confidence, (x, y, w, h) in predictions:
            color_hex = EMOTION_COLORS.get(emotion, "#22c55e").lstrip("#")
            color = tuple(int(color_hex[i : i + 2], 16) for i in (4, 2, 0))
            label = f"{emotion} {confidence:.0f}%"
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            cv2.putText(image, label, (x, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if av is None:
            return frame
        return av.VideoFrame.from_ndarray(image, format="bgr24")

    def get_summary(self):
        total = sum(self.emotion_counts.values())
        if total == 0:
            return None

        emotion, count = max(self.emotion_counts.items(), key=lambda item: item[1])
        confidence_values = [item["confidence"] for item in self.timeline if item["emotion"] == emotion]
        avg_confidence = round(sum(confidence_values) / len(confidence_values), 2) if confidence_values else 0.0
        distribution = {
            key: round((value / total) * 100, 2)
            for key, value in self.emotion_counts.items()
            if value > 0
        }
        return {
            "emotion": emotion,
            "confidence": avg_confidence,
            "face_count": total,
            "distribution": distribution,
            "timeline": list(self.timeline),
        }


def get_live_emotion_summary(ctx):
    processor = getattr(ctx, "video_processor", None)
    if processor is None:
        processor = getattr(ctx, "video_transformer", None)
    if processor is None or not hasattr(processor, "get_summary"):
        return None
    return processor.get_summary()


def reset_live_emotion_summary(ctx):
    processor = getattr(ctx, "video_processor", None)
    if processor is None:
        processor = getattr(ctx, "video_transformer", None)
    if processor is not None and hasattr(processor, "reset_summary"):
        processor.reset_summary()


def quality_suggestions(answer_score, speech, emotion_result):
    tips = []
    if answer_score < 7:
        tips.append("Use the STAR method: Situation, Task, Action, Result.")
        tips.append("Add one specific example instead of giving only a general statement.")
    if speech["speed"] > 3.2:
        tips.append("Speak a little slower so the interviewer can follow your points.")
    elif speech["speed"] < 1.0 and speech["words"] > 0:
        tips.append("Increase speaking energy and avoid very long pauses.")
    if speech["filler_words"] > 2:
        tips.append("Reduce filler words such as um, uh, like, basically, and actually.")
    if emotion_result and emotion_result["emotion"] not in POSITIVE_EMOTIONS:
        tips.append("Maintain eye contact, relax your shoulders, and keep a neutral smile.")
    if not tips:
        tips.append("Good attempt. Keep practicing with longer answers and measurable examples.")
    return tips


def final_score(answer_score, speech_confidence, emotion_result):
    emotion_score = 70
    if emotion_result:
        emotion_score = 85 if emotion_result["emotion"] in POSITIVE_EMOTIONS else 55
        emotion_score = round((emotion_score + emotion_result["confidence"]) / 2)
    return round((answer_score * 10 * 0.55) + (speech_confidence * 0.30) + (emotion_score * 0.15), 2)


def init_session():
    defaults = {
        "user": None,
        "interview_started": False,
        "questions": [],
        "current_index": 0,
        "answers": [],
        "last_report": None,
        "interview_completed": False,
        "interview_camera_key": "live-emotion-interview",
        "camera_restart_nonce": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def render_styles():
    st.markdown(
        """
        <style>
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(16px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes softPulse {
            0%, 100% { transform: scale(1); box-shadow: 0 16px 42px rgba(15, 23, 42, 0.10); }
            50% { transform: scale(1.015); box-shadow: 0 22px 58px rgba(14, 116, 144, 0.18); }
        }
        @keyframes progressSweep {
            from { background-position: 0% 50%; }
            to { background-position: 100% 50%; }
        }
        .stApp {
            background:
                radial-gradient(circle at 8% 12%, rgba(20, 184, 166, 0.16), transparent 28%),
                radial-gradient(circle at 92% 6%, rgba(249, 115, 22, 0.14), transparent 26%),
                linear-gradient(180deg, #f8fbff 0%, #eef5ff 48%, #f7fafc 100%);
        }
        .main .block-container { padding-top: 1.5rem; max-width: 1180px; }
        h1, h2, h3 { color: #102033; letter-spacing: 0; }
        .status-pill {
            display: inline-block;
            padding: 0.25rem 0.65rem;
            border: 1px solid #d7dde8;
            border-radius: 999px;
            color: #30445f;
            background: #f7f9fc;
            font-size: 0.86rem;
            margin-right: 0.4rem;
        }
        .section-note { color: #5b6675; font-size: 0.95rem; }
        .login-shell {
            padding: 1.25rem 0 0.5rem;
            animation: fadeUp 0.55s ease-out both;
        }
        .login-hero {
            min-height: 560px;
            color: white;
            border-radius: 8px;
            padding: 2.25rem;
            background:
                linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 64, 175, 0.76)),
                url("https://images.unsplash.com/photo-1552664730-d307ca884978?auto=format&fit=crop&w=1200&q=80");
            background-size: cover;
            background-position: center;
            box-shadow: 0 20px 55px rgba(15, 23, 42, 0.22);
            overflow: hidden;
            animation: softPulse 7s ease-in-out infinite;
        }
        .login-hero h1 {
            color: white;
            font-size: 3rem;
            line-height: 1.02;
            margin: 0.75rem 0 0.65rem;
        }
        .login-hero p {
            color: #dbeafe;
            max-width: 620px;
            font-size: 1.02rem;
        }
        .hero-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #ecfeff;
            font-weight: 700;
            font-size: 0.86rem;
        }
        .hero-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.85rem;
            margin-top: 2.25rem;
        }
        .hero-tile {
            background: rgba(255, 255, 255, 0.13);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 8px;
            padding: 1rem;
            backdrop-filter: blur(8px);
            transition: transform 180ms ease, background 180ms ease;
        }
        .hero-tile:hover {
            transform: translateY(-3px);
            background: rgba(255, 255, 255, 0.19);
        }
        .hero-tile strong {
            display: block;
            color: #ffffff;
            font-size: 1.18rem;
        }
        .hero-tile span { color: #dbeafe; font-size: 0.9rem; }
        .login-form-card {
            padding: 0.4rem 0.25rem;
            animation: fadeUp 0.7s ease-out both;
        }
        .dashboard-banner {
            border-radius: 8px;
            padding: 1.2rem 1.35rem;
            margin: 0 0 1rem;
            color: white;
            background:
                linear-gradient(120deg, rgba(14, 116, 144, 0.94), rgba(79, 70, 229, 0.88)),
                url("https://images.unsplash.com/photo-1551836022-d5d88e9218df?auto=format&fit=crop&w=1200&q=80");
            background-size: cover;
            background-position: center;
            box-shadow: 0 16px 40px rgba(30, 64, 175, 0.18);
            animation: fadeUp 0.45s ease-out both;
        }
        .dashboard-banner h2 { color: white; margin: 0 0 0.25rem; }
        .dashboard-banner p { color: #e0f2fe; margin: 0; }
        .dashboard-photo-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.9rem 0 1.05rem;
        }
        .photo-card {
            min-height: 150px;
            border-radius: 8px;
            padding: 1rem;
            color: white;
            background-size: cover;
            background-position: center;
            box-shadow: 0 14px 34px rgba(15, 23, 42, 0.14);
            overflow: hidden;
            animation: fadeUp 0.5s ease-out both;
        }
        .photo-card strong {
            display: block;
            color: white;
            font-size: 1.15rem;
            margin-bottom: 0.25rem;
        }
        .photo-card span { color: #e0f2fe; font-size: 0.92rem; }
        .photo-score {
            background-image:
                linear-gradient(135deg, rgba(2, 132, 199, 0.86), rgba(15, 23, 42, 0.52)),
                url("https://images.unsplash.com/photo-1551434678-e076c223a692?auto=format&fit=crop&w=900&q=80");
        }
        .photo-emotion {
            background-image:
                linear-gradient(135deg, rgba(13, 148, 136, 0.88), rgba(15, 23, 42, 0.50)),
                url("https://images.unsplash.com/photo-1551836022-4c4c79ecde51?auto=format&fit=crop&w=900&q=80");
        }
        .photo-speech {
            background-image:
                linear-gradient(135deg, rgba(234, 88, 12, 0.82), rgba(15, 23, 42, 0.54)),
                url("https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=900&q=80");
        }
        .metric-card {
            border-radius: 8px;
            padding: 1rem;
            background: white;
            border: 1px solid #e2e8f0;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.07);
            transition: transform 180ms ease, border-color 180ms ease;
            animation: fadeUp 0.45s ease-out both;
        }
        .metric-card:hover {
            transform: translateY(-4px);
            border-color: #38bdf8;
        }
        .metric-card span {
            color: #64748b;
            font-size: 0.83rem;
            font-weight: 700;
            text-transform: uppercase;
        }
        .metric-card strong {
            display: block;
            margin-top: 0.35rem;
            color: #0f172a;
            font-size: 1.75rem;
        }
        .metric-card small { color: #0f766e; font-weight: 700; }
        .setup-card {
            border-radius: 8px;
            padding: 1.1rem;
            background: rgba(255, 255, 255, 0.84);
            border: 1px solid #e2e8f0;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
            animation: fadeUp 0.45s ease-out both;
        }
        .app-hero {
            border-radius: 8px;
            padding: 1.25rem 1.35rem;
            margin-bottom: 1rem;
            color: white;
            background:
                linear-gradient(125deg, rgba(15, 23, 42, 0.94), rgba(20, 184, 166, 0.76), rgba(79, 70, 229, 0.82)),
                url("https://images.unsplash.com/photo-1556761175-b413da4baf72?auto=format&fit=crop&w=1400&q=80");
            background-size: 160% 160%, cover;
            background-position: center;
            box-shadow: 0 18px 48px rgba(15, 23, 42, 0.16);
            animation: progressSweep 12s ease-in-out infinite alternate, fadeUp 0.45s ease-out both;
        }
        .app-hero h1 {
            color: white;
            margin: 0 0 0.35rem;
        }
        .app-hero p {
            color: #e0f2fe;
            margin: 0;
            max-width: 760px;
        }
        .workflow-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.85rem 0 1.1rem;
        }
        .workflow-card {
            border-radius: 8px;
            padding: 0.9rem;
            background: rgba(255, 255, 255, 0.86);
            border: 1px solid #dbeafe;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
            animation: fadeUp 0.55s ease-out both;
        }
        .workflow-card strong {
            display: block;
            color: #0f172a;
            margin-bottom: 0.2rem;
        }
        .workflow-card span {
            color: #64748b;
            font-size: 0.9rem;
        }
        .report-hero {
            border-radius: 8px;
            padding: 1.4rem;
            margin: 1rem 0;
            color: white;
            background:
                linear-gradient(120deg, rgba(15, 23, 42, 0.92), rgba(20, 184, 166, 0.80)),
                url("https://images.unsplash.com/photo-1542744173-8e7e53415bb0?auto=format&fit=crop&w=1300&q=80");
            background-size: cover;
            background-position: center;
            box-shadow: 0 18px 48px rgba(15, 23, 42, 0.18);
            animation: fadeUp 0.45s ease-out both;
        }
        .report-hero h2 { color: white; margin: 0 0 0.25rem; }
        .report-hero p { color: #e0f2fe; margin: 0; max-width: 760px; }
        .feedback-card {
            border-radius: 8px;
            padding: 1rem;
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid #dbeafe;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.06);
            animation: fadeUp 0.45s ease-out both;
        }
        .score-chip {
            display: inline-block;
            padding: 0.35rem 0.65rem;
            border-radius: 999px;
            background: #ecfeff;
            color: #0f766e;
            border: 1px solid #99f6e4;
            font-weight: 800;
            margin: 0.2rem 0.25rem 0.2rem 0;
        }
        @media (max-width: 900px) {
            .hero-grid, .workflow-strip, .dashboard-photo-grid { grid-template-columns: 1fr; }
            .login-hero { min-height: auto; }
        }
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.86);
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.85rem;
            box-shadow: 0 8px 26px rgba(15, 23, 42, 0.05);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def login_screen():
    st.markdown('<div class="login-shell">', unsafe_allow_html=True)
    hero_col, form_col = st.columns([1.25, 0.95], gap="large")

    with hero_col:
        st.markdown(
            """
            <div class="login-hero">
                <div class="hero-kicker">AI Final Year Project</div>
                <h1>AI Interview Coach</h1>
                <p>
                    Practice interviews with live emotion analysis, speech confidence tracking,
                    NLP answer evaluation, and a visual performance dashboard.
                </p>
                <div class="hero-grid">
                    <div class="hero-tile"><strong>Live Video</strong><span>Emotion tracking while answering</span></div>
                    <div class="hero-tile"><strong>Speech AI</strong><span>Speed, fillers, confidence</span></div>
                    <div class="hero-tile"><strong>NLP Score</strong><span>Answer quality and suggestions</span></div>
                    <div class="hero-tile"><strong>30 Questions</strong><span>Long practice sessions</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with form_col:
        st.markdown('<div class="login-form-card">', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("### Welcome Back")
            st.caption("Use your account to continue interview practice.")
            login_tab, register_tab = st.tabs(["Login", "Register"])

            with login_tab:
                with st.form("login_form"):
                    username = st.text_input("Username")
                    password = st.text_input("Password", type="password")
                    submitted = st.form_submit_button("Login", use_container_width=True)
                if submitted:
                    user = authenticate_user(username, password)
                    if user:
                        st.session_state.user = user
                        st.rerun()
                    st.error("Invalid username or password.")

            with register_tab:
                with st.form("register_form"):
                    name = st.text_input("Full name")
                    email = st.text_input("Email")
                    username = st.text_input("Choose username")
                    password = st.text_input("Choose password", type="password")
                    submitted = st.form_submit_button("Create account", use_container_width=True)
                if submitted:
                    if not all([name.strip(), username.strip(), password.strip()]):
                        st.error("Name, username, and password are required.")
                    else:
                        ok, message = create_user(username, password, name, email)
                        st.success(message) if ok else st.error(message)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def sidebar():
    user = st.session_state.user
    st.sidebar.title(APP_TITLE)
    st.sidebar.write(f"Logged in as **{user['name']}**")
    st.sidebar.markdown(
        """
        <span class="status-pill">Python</span>
        <span class="status-pill">OpenCV</span>
        <span class="status-pill">Whisper</span>
        <span class="status-pill">Gemini/NLP</span>
        """,
        unsafe_allow_html=True,
    )
    if st.sidebar.button("Logout", use_container_width=True):
        st.session_state.user = None
        st.session_state.interview_started = False
        st.rerun()


def render_app_intro():
    st.markdown(
        """
        <div class="app-hero">
            <h1>AI Interview Coach</h1>
            <p>
                A complete mock interview studio with live facial emotion analysis, speech scoring,
                NLP feedback, and visual performance intelligence.
            </p>
        </div>
        <div class="workflow-strip">
            <div class="workflow-card"><strong>1. Prepare</strong><span>Select HR or CSE technical rounds up to 30 questions.</span></div>
            <div class="workflow-card"><strong>2. Answer</strong><span>Record voice or type while live video tracks expressions.</span></div>
            <div class="workflow-card"><strong>3. Evaluate</strong><span>AI grades clarity, structure, confidence, and answer quality.</span></div>
            <div class="workflow-card"><strong>4. Improve</strong><span>Use charts and suggestions to practice better next time.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def interview_setup():
    if st.session_state.interview_completed and st.session_state.answers:
        render_final_report()
        col_a, col_b = st.columns(2)
        if col_a.button("Start New Interview", type="primary", use_container_width=True):
            st.session_state.interview_completed = False
            st.session_state.answers = []
            st.session_state.questions = []
            st.session_state.current_index = 0
            st.session_state.last_report = None
            st.rerun()
        if col_b.button("Keep Report and Practice Again", use_container_width=True):
            st.session_state.interview_completed = False
            st.rerun()
        return

    st.subheader("Mock Interview Setup")
    st.markdown(
        """
        <div class="setup-card">
            <strong>Configure your practice round</strong>
            <p class="section-note">
                Choose HR or technical questions, set a longer question set, and keep live video enabled
                for emotion analytics during your answers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2, col3 = st.columns(3)
    question_type = col1.selectbox("Question type", ["HR", "Technical"])
    field = col2.selectbox("Field", ["CSE", "General"])
    count = col3.slider("Number of questions", 1, 30, 10)
    duration = st.slider("Recording duration per answer", 5, 60, 20, step=5)
    emotion_enabled = st.checkbox("Analyze facial emotions with live video", value=True)

    st.caption(f"Selected field: {field}. Technical questions are loaded from the local question dataset.")
    if st.button("Start Mock Interview", type="primary"):
        st.session_state.questions = get_question_set(question_type, count)
        st.session_state.current_index = 0
        st.session_state.answers = []
        st.session_state.interview_started = True
        st.session_state.interview_completed = False
        st.session_state.duration = duration
        st.session_state.emotion_enabled = emotion_enabled
        st.session_state.interview_camera_key = f"live-emotion-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        st.session_state.camera_restart_nonce = 0
        st.rerun()


def active_interview():
    questions = st.session_state.questions
    index = st.session_state.current_index
    if not questions:
        st.session_state.interview_started = False
        st.session_state.current_index = 0
        st.session_state.last_report = None
        st.warning("No interview questions were loaded. Please start a new mock interview.")
        return

    if index < 0:
        index = 0
        st.session_state.current_index = index
    elif index >= len(questions):
        index = len(questions) - 1
        st.session_state.current_index = index

    question = questions[index]
    duration = st.session_state.get("duration", 20)

    st.subheader(f"Question {index + 1} of {len(questions)}")
    st.info(question)

    left, right = st.columns([1.1, 0.9])

    with left:
        mode = st.radio("Answer input", ["Record microphone", "Type answer"], horizontal=True)
        typed_answer = ""
        if mode == "Type answer":
            typed_answer = st.text_area("Your answer", height=180)
        else:
            st.write(f"Click evaluate to record {duration} seconds of audio and transcribe it.")

    with right:
        emotion_ctx = None
        live_camera_key = (
            f"{st.session_state.interview_camera_key}-"
            f"q{index}-r{st.session_state.camera_restart_nonce}"
        )
        st.write("**Live Emotion Analysis**")
        if st.session_state.emotion_enabled:
            model, _, asset_error = load_emotion_assets()
            if webrtc_streamer is None or av is None:
                st.warning("Live video needs streamlit-webrtc and av. Install requirements and restart the app.")
                if WEBRTC_IMPORT_ERROR:
                    st.caption(f"Camera dependency error: {WEBRTC_IMPORT_ERROR}")
            elif model is None:
                st.warning("Emotion model not available. Check emotion_model.h5.")
                if asset_error:
                    st.caption(f"Model error: {asset_error}")
            else:
                st.caption("Start the camera for this question. It restarts cleanly when you move to another question.")
                emotion_ctx = webrtc_streamer(
                    key=live_camera_key,
                    video_processor_factory=LiveEmotionProcessor,
                    rtc_configuration=RTC_CONFIGURATION,
                    media_stream_constraints={"video": True, "audio": False},
                    desired_playing_state=True,
                    async_processing=True,
                    video_html_attrs={
                        "autoPlay": True,
                        "controls": True,
                        "muted": True,
                        "playsInline": True,
                    },
                )
                summary = get_live_emotion_summary(emotion_ctx)
                if summary:
                    st.metric("Current dominant emotion", summary["emotion"], f"{summary['confidence']}% avg")
                    st.caption(f"Video samples captured: {summary['face_count']}")
                else:
                    st.info("Start the camera and face it clearly to collect emotion samples.")
        else:
            st.caption("Emotion detection disabled for this session.")

    if st.button("Evaluate Answer", type="primary", use_container_width=True):
        answer = typed_answer.strip()
        if mode == "Record microphone":
            with st.spinner("Recording audio..."):
                recorded = record_audio(AUDIO_PATH, duration=duration)
            if recorded:
                with st.spinner("Transcribing speech..."):
                    answer = speech_to_text(AUDIO_PATH)

        if not answer:
            st.error("No answer detected. Please type an answer or record again.")
            return

        emotion_result = get_live_emotion_summary(emotion_ctx) if emotion_ctx is not None else None

        with st.spinner("Evaluating answer quality..."):
            feedback = evaluate_answer(question, answer)

        answer_score = parse_score(feedback)
        speech = analyze_speech(answer, duration)
        score = final_score(answer_score, speech["confidence"], emotion_result)
        tips = quality_suggestions(answer_score, speech, emotion_result)

        result = {
            "question": question,
            "answer": answer,
            "feedback": feedback,
            "answer_score": answer_score,
            "speech": speech,
            "emotion": emotion_result,
            "final_score": score,
            "suggestions": tips,
            "time": datetime.now().strftime("%d-%m-%Y %H:%M"),
        }
        st.session_state.answers.append(result)
        st.session_state.last_report = result
        if emotion_ctx is not None:
            reset_live_emotion_summary(emotion_ctx)

    if st.session_state.last_report:
        render_single_report(st.session_state.last_report)

    nav1, nav2, nav3 = st.columns(3)
    if nav1.button("Previous", disabled=index == 0):
        st.session_state.current_index -= 1
        st.session_state.camera_restart_nonce += 1
        st.session_state.last_report = None
        st.rerun()
    if nav2.button("Next", disabled=index >= len(questions) - 1):
        st.session_state.current_index += 1
        st.session_state.camera_restart_nonce += 1
        st.session_state.last_report = None
        st.rerun()
    if nav3.button("Finish Interview", use_container_width=True):
        st.session_state.interview_started = False
        st.session_state.interview_completed = True
        st.session_state.last_report = None
        st.rerun()


def render_single_report(report, key_prefix=None):
    if key_prefix is None:
        key_source = f"{report.get('question', '')}-{report.get('time', '')}-{report.get('final_score', '')}"
        key_prefix = hashlib.md5(key_source.encode("utf-8")).hexdigest()[:10]

    st.divider()
    st.markdown(
        f"""
        <div class="feedback-card">
            <h3>AI Answer Evaluation</h3>
            <span class="score-chip">Answer {report['answer_score']}/10</span>
            <span class="score-chip">Speech {report['speech']['confidence']}%</span>
            <span class="score-chip">Final {report['final_score']}/100</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    score_col, detail_col = st.columns([0.8, 1.2])
    with score_col:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=report["final_score"],
                number={"suffix": "/100"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#0f766e"},
                    "steps": [
                        {"range": [0, 50], "color": "#fee2e2"},
                        {"range": [50, 75], "color": "#fef3c7"},
                        {"range": [75, 100], "color": "#dcfce7"},
                    ],
                },
                title={"text": "Interview Score"},
            )
        )
        gauge.update_layout(height=260, margin={"l": 20, "r": 20, "t": 45, "b": 10})
        st.plotly_chart(gauge, use_container_width=True, key=f"{key_prefix}_answer_gauge")

    with detail_col:
        evaluation_tabs = st.tabs(["Answer", "AI Feedback", "Voice & Emotion", "Suggestions"])
        with evaluation_tabs[0]:
            st.write(report["answer"])
        with evaluation_tabs[1]:
            st.text(report["feedback"])
        with evaluation_tabs[2]:
            emotion = report["emotion"]
            if emotion:
                samples = emotion.get("face_count", 0)
                st.write(
                    f"Dominant emotion: **{emotion['emotion']}** "
                    f"({emotion['confidence']}% average confidence, {samples} video samples)"
                )
                distribution = emotion.get("distribution", {})
                if distribution:
                    emotion_df = pd.DataFrame(distribution.items(), columns=["Emotion", "Percentage"])
                    fig = px.bar(
                        emotion_df,
                        x="Emotion",
                        y="Percentage",
                        color="Emotion",
                        color_discrete_map=EMOTION_COLORS,
                        title="Emotion Distribution During Answer",
                    )
                    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_answer_emotion")
            else:
                st.write("Emotion analysis was not captured for this answer.")

            speech_df = pd.DataFrame(
                [
                    {"Metric": "Words", "Value": report["speech"]["words"]},
                    {"Metric": "Speaking Speed", "Value": report["speech"]["speed"]},
                    {"Metric": "Filler Words", "Value": report["speech"]["filler_words"]},
                    {"Metric": "Speech Confidence", "Value": report["speech"]["confidence"]},
                ]
            )
            st.dataframe(speech_df, use_container_width=True, hide_index=True)
        with evaluation_tabs[3]:
            for tip in report["suggestions"]:
                st.write(f"- {tip}")


def build_dashboard_frame(answers):
    rows = []
    for i, item in enumerate(answers, start=1):
        emotion = item["emotion"]["emotion"] if item["emotion"] else "Not captured"
        emotion_confidence = item["emotion"]["confidence"] if item["emotion"] else 0
        rows.append(
            {
                "Question No": i,
                "Question": item["question"],
                "Final Score": item["final_score"],
                "Answer Quality": item["answer_score"] * 10,
                "Speech Confidence": item["speech"]["confidence"],
                "Speaking Speed": item["speech"]["speed"],
                "Words": item["speech"]["words"],
                "Filler Words": item["speech"]["filler_words"],
                "Dominant Emotion": emotion,
                "Emotion Confidence": emotion_confidence,
                "Time": item["time"],
            }
        )
    return pd.DataFrame(rows)


def render_final_report():
    answers = st.session_state.answers
    if not answers:
        return

    df = build_dashboard_frame(answers)
    avg_score = round(df["Final Score"].mean(), 2)
    avg_answer = round(df["Answer Quality"].mean() / 10, 2)
    avg_speech = round(df["Speech Confidence"].mean(), 2)
    dominant_emotion = df["Dominant Emotion"].mode().iloc[0]
    completed = len(answers)
    total_questions = len(st.session_state.questions) or completed

    if avg_score >= 80:
        verdict = "Excellent interview readiness"
        focus = "Keep practicing with harder technical examples and sharper project stories."
    elif avg_score >= 65:
        verdict = "Good progress"
        focus = "Improve answer structure, reduce hesitation, and add measurable examples."
    else:
        verdict = "Needs more practice"
        focus = "Start with short STAR answers, slow down, and practice confidence-building rounds."

    st.markdown(
        f"""
        <div class="report-hero">
            <h2>Final AI Evaluation Report</h2>
            <p>{verdict}. Completed {completed} of {total_questions} questions with an overall score of {avg_score}/100.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    for column, label, value, caption in [
        (col1, "Overall", f"{avg_score}/100", verdict),
        (col2, "Answer Quality", f"{avg_answer}/10", "NLP evaluation"),
        (col3, "Speech Confidence", f"{avg_speech}%", "voice analysis"),
        (col4, "Main Emotion", dominant_emotion, "video analysis"),
    ]:
        column.markdown(
            f"""
            <div class="metric-card">
                <span>{label}</span>
                <strong>{value}</strong>
                <small>{caption}</small>
            </div>
            """,
            unsafe_allow_html=True,
        )

    report_tabs = st.tabs(["Summary", "Score Journey", "Emotion & Speech", "Question Review"])
    with report_tabs[0]:
        left, right = st.columns([0.9, 1.1])
        with left:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=avg_score,
                    number={"suffix": "/100"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#2563eb"},
                        "steps": [
                            {"range": [0, 50], "color": "#fee2e2"},
                            {"range": [50, 75], "color": "#fef3c7"},
                            {"range": [75, 100], "color": "#dcfce7"},
                        ],
                    },
                    title={"text": "Overall Readiness"},
                )
            )
            gauge.update_layout(height=300, margin={"l": 25, "r": 25, "t": 50, "b": 20})
            st.plotly_chart(gauge, use_container_width=True, key="final_report_overall_gauge")
        with right:
            st.markdown('<div class="feedback-card">', unsafe_allow_html=True)
            st.write(f"**AI Verdict:** {verdict}")
            st.write(f"**Priority Focus:** {focus}")
            st.write("**Recommended next practice:**")
            st.write("- Repeat weak questions and aim for answers above 70 seconds.")
            st.write("- Use STAR format for HR answers and definition-example-use-case format for technical answers.")
            st.write("- Record another session after improving the lowest scoring answer.")
            st.markdown("</div>", unsafe_allow_html=True)

    with report_tabs[1]:
        score_long = df.melt(
            id_vars=["Question No"],
            value_vars=["Final Score", "Answer Quality", "Speech Confidence"],
            var_name="Metric",
            value_name="Score",
        )
        fig = px.area(
            score_long,
            x="Question No",
            y="Score",
            color="Metric",
            line_group="Metric",
            title="Interactive AI Score Journey",
        )
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig, use_container_width=True, key="final_report_score_journey")

    with report_tabs[2]:
        c1, c2 = st.columns(2)
        emotion_counts = df["Dominant Emotion"].value_counts().reset_index()
        emotion_counts.columns = ["Emotion", "Count"]
        fig = px.pie(
            emotion_counts,
            values="Count",
            names="Emotion",
            hole=0.45,
            color="Emotion",
            color_discrete_map=EMOTION_COLORS,
            title="Overall Emotion Pattern",
        )
        c1.plotly_chart(fig, use_container_width=True, key="final_report_emotion_pattern")
        fig = px.scatter(
            df,
            x="Speaking Speed",
            y="Speech Confidence",
            size="Words",
            color="Final Score",
            hover_data=["Question No", "Dominant Emotion"],
            color_continuous_scale="Viridis",
            title="Speech Confidence vs Speaking Speed",
        )
        c2.plotly_chart(fig, use_container_width=True, key="final_report_speech_scatter")

    with report_tabs[3]:
        weakest = df.sort_values("Final Score").head(3)
        st.write("**Questions to revise first**")
        st.dataframe(
            weakest[["Question No", "Question", "Final Score", "Answer Quality", "Speech Confidence", "Dominant Emotion"]],
            use_container_width=True,
            hide_index=True,
        )
        for i, item in enumerate(answers, start=1):
            with st.expander(f"Q{i}: {item['question']}"):
                render_single_report(item, key_prefix=f"final_q{i}")


def dashboard():
    st.markdown(
        """
        <div class="dashboard-banner">
            <h2>Performance Dashboard</h2>
            <p>Explore interview score trends, emotion behavior, speech confidence, and answer quality.</p>
        </div>
        <div class="dashboard-photo-grid">
            <div class="photo-card photo-score"><strong>AI Score Intelligence</strong><span>Track readiness question by question with animated visual charts.</span></div>
            <div class="photo-card photo-emotion"><strong>Live Emotion Insights</strong><span>Understand confidence, nervousness, and neutral response patterns.</span></div>
            <div class="photo-card photo-speech"><strong>Speech Coaching</strong><span>Review speaking speed, filler words, and confidence signals.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    answers = st.session_state.answers
    if not answers:
        st.markdown('<p class="section-note">Complete at least one answer to generate the dashboard.</p>', unsafe_allow_html=True)
        return

    df = build_dashboard_frame(answers)

    with st.expander("Dashboard Controls", expanded=True):
        col_a, col_b, col_c = st.columns(3)
        selected_questions = col_a.multiselect(
            "Questions",
            options=df["Question No"].tolist(),
            default=df["Question No"].tolist(),
            format_func=lambda number: f"Q{number}",
        )
        selected_emotions = col_b.multiselect(
            "Emotions",
            options=sorted(df["Dominant Emotion"].unique().tolist()),
            default=sorted(df["Dominant Emotion"].unique().tolist()),
        )
        min_score = col_c.slider("Minimum final score", 0, 100, 0)

    filtered = df[
        df["Question No"].isin(selected_questions)
        & df["Dominant Emotion"].isin(selected_emotions)
        & (df["Final Score"] >= min_score)
    ]
    if filtered.empty:
        st.warning("No dashboard data matches the selected filters.")
        return

    avg_score = round(filtered["Final Score"].mean(), 2)
    avg_answer = round(filtered["Answer Quality"].mean() / 10, 2)
    avg_speech = round(filtered["Speech Confidence"].mean(), 2)
    best_score = round(filtered["Final Score"].max(), 2)

    col1, col2, col3, col4 = st.columns(4)
    metric_data = [
        (col1, "Overall Score", f"{avg_score}/100", "weighted interview result"),
        (col2, "Best Score", f"{best_score}/100", "highest question score"),
        (col3, "Answer Quality", f"{avg_answer}/10", "average NLP score"),
        (col4, "Speech Confidence", f"{avg_speech}%", "voice clarity estimate"),
    ]
    for column, label, value, caption in metric_data:
        column.markdown(
            f"""
            <div class="metric-card">
                <span>{label}</span>
                <strong>{value}</strong>
                <small>{caption}</small>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab_scores, tab_emotions, tab_speech, tab_reports = st.tabs(
        ["Score Trends", "Emotion Analysis", "Speech Analysis", "Answer Reports"]
    )

    with tab_scores:
        score_long = filtered.melt(
            id_vars=["Question No"],
            value_vars=["Final Score", "Answer Quality", "Speech Confidence"],
            var_name="Metric",
            value_name="Score",
        )
        fig = px.line(
            score_long,
            x="Question No",
            y="Score",
            color="Metric",
            markers=True,
            title="Performance Trend Across Questions",
        )
        fig.update_yaxes(range=[0, 100])
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True, key="dashboard_score_trend")

        radar_values = [
            avg_score,
            round(filtered["Answer Quality"].mean(), 2),
            avg_speech,
            round(filtered["Emotion Confidence"].mean(), 2),
        ]
        radar_labels = ["Final Score", "Answer Quality", "Speech Confidence", "Emotion Confidence"]
        radar = go.Figure()
        radar.add_trace(
            go.Scatterpolar(
                r=radar_values + [radar_values[0]],
                theta=radar_labels + [radar_labels[0]],
                fill="toself",
                name="Average Profile",
            )
        )
        radar.update_layout(
            polar={"radialaxis": {"visible": True, "range": [0, 100]}},
            title="Candidate Performance Profile",
            showlegend=False,
        )
        st.plotly_chart(radar, use_container_width=True, key="dashboard_radar")

    with tab_emotions:
        emotion_counts = filtered["Dominant Emotion"].value_counts().reset_index()
        emotion_counts.columns = ["Emotion", "Count"]
        fig = px.pie(
            emotion_counts,
            values="Count",
            names="Emotion",
            title="Dominant Emotion Distribution",
            color="Emotion",
            color_discrete_map=EMOTION_COLORS,
            hole=0.42,
        )
        st.plotly_chart(fig, use_container_width=True, key="dashboard_emotion_pie")

        expanded_rows = []
        for item_index, item in enumerate(answers, start=1):
            if item_index not in selected_questions:
                continue
            emotion_data = item.get("emotion") or {}
            for emotion, percentage in emotion_data.get("distribution", {}).items():
                if emotion in selected_emotions:
                    expanded_rows.append({"Question No": item_index, "Emotion": emotion, "Percentage": percentage})
        if expanded_rows:
            emotion_df = pd.DataFrame(expanded_rows)
            fig = px.bar(
                emotion_df,
                x="Question No",
                y="Percentage",
                color="Emotion",
                color_discrete_map=EMOTION_COLORS,
                title="Live Video Emotion Percentages by Question",
                barmode="stack",
            )
            st.plotly_chart(fig, use_container_width=True, key="dashboard_emotion_stack")
        else:
            st.info("Detailed live video distribution will appear after video samples are captured.")

    with tab_speech:
        col_a, col_b = st.columns(2)
        fig_speed = px.bar(
            filtered,
            x="Question No",
            y="Speaking Speed",
            color="Speaking Speed",
            title="Speaking Speed by Question",
            color_continuous_scale="Teal",
        )
        col_a.plotly_chart(fig_speed, use_container_width=True, key="dashboard_speed_bar")

        fig_fillers = px.bar(
            filtered,
            x="Question No",
            y="Filler Words",
            color="Filler Words",
            title="Filler Words by Question",
            color_continuous_scale="Reds",
        )
        col_b.plotly_chart(fig_fillers, use_container_width=True, key="dashboard_fillers_bar")

        st.dataframe(
            filtered[
                [
                    "Question No",
                    "Words",
                    "Speaking Speed",
                    "Filler Words",
                    "Speech Confidence",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    with tab_reports:
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        for i, item in enumerate(answers, start=1):
            if i not in filtered["Question No"].tolist():
                continue
            with st.expander(f"Question {i}: {item['question']}"):
                render_single_report(item, key_prefix=f"dashboard_q{i}")


def main():
    init_db()
    init_session()
    render_styles()

    if st.session_state.user is None:
        login_screen()
        return

    sidebar()
    render_app_intro()

    tab1, tab2, tab3, tab4 = st.tabs(["Interview", "Dashboard", "Profile", "Project Info"])
    with tab1:
        active_interview() if st.session_state.interview_started else interview_setup()
    with tab2:
        dashboard()
    with tab3:
        user = st.session_state.user
        st.subheader("Profile")
        st.write(f"**Name:** {user['name']}")
        st.write(f"**Username:** {user['username']}")
        st.write(f"**Email:** {user['email'] or 'Not provided'}")
    with tab4:
        st.subheader("AI-Based Interview Preparation and Evaluation System")
        st.write(
            "Input is collected from webcam, microphone, or typed answers. The system processes "
            "facial emotion, speech confidence, and answer quality, then produces a final score "
            "and improvement suggestions."
        )
        st.write("**Modules:** Login, question generator, emotion detection, speech analysis, NLP evaluation, dashboard.")
        st.write("**Datasets:** FER2013 emotion model and custom HR/technical interview question dataset.")
        st.write("**Technologies:** Python, Streamlit, TensorFlow, OpenCV, Whisper, Gemini/NLP, SQLite.")


if __name__ == "__main__":
    main()
