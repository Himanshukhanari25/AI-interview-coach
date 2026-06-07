import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from datetime import datetime, timedelta
import time
import random
import threading
from queue import Queue

# RTC Configuration for WebRTC
RTC_CONFIGURATION = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}

# Set environment variable to suppress TensorFlow warnings
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Page configuration with enhanced styling
st.set_page_config(
    page_title="🎭 Advanced Emotion Detection",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for animations and styling
st.markdown("""
<style>
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes pulse {
    0% { transform: scale(1); }
    50% { transform: scale(1.05); }
    100% { transform: scale(1); }
}

@keyframes slideInLeft {
    from { transform: translateX(-100px); opacity: 0; }
    to { transform: translateX(0); opacity: 1; }
}

@keyframes slideInRight {
    from { transform: translateX(100px); opacity: 0; }
    to { transform: translateX(0); opacity: 1; }
}

.fade-in {
    animation: fadeIn 0.8s ease-out;
}

.pulse {
    animation: pulse 2s infinite;
}

.slide-left {
    animation: slideInLeft 0.6s ease-out;
}

.slide-right {
    animation: slideInRight 0.6s ease-out;
}

.glass-card {
    background: rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(10px);
    border-radius: 15px;
    border: 1px solid rgba(255, 255, 255, 0.2);
    padding: 20px;
    margin: 10px 0;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
}

.gradient-bg {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 15px;
    padding: 2px;
}

.gradient-text {
    background: linear-gradient(45deg, #FF6B6B, #4ECDC4, #45B7D1, #96CEB4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: bold;
    font-size: 2.5em;
}

.emotion-badge {
    display: inline-block;
    padding: 8px 16px;
    border-radius: 20px;
    font-weight: bold;
    text-align: center;
    margin: 5px;
    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
}

.happy { background: linear-gradient(45deg, #FFD700, #FFA500); color: white; }
.sad { background: linear-gradient(45deg, #4169E1, #000080); color: white; }
.angry { background: linear-gradient(45deg, #FF4500, #DC143C); color: white; }
.fear { background: linear-gradient(45deg, #800080, #4B0082); color: white; }
.surprise { background: linear-gradient(45deg, #FF1493, #FF69B4); color: white; }
.disgust { background: linear-gradient(45deg, #228B22, #006400); color: white; }
.neutral { background: linear-gradient(45deg, #708090, #2F4F4F); color: white; }

.progress-bar {
    width: 100%;
    height: 20px;
    background-color: #f0f0f0;
    border-radius: 10px;
    overflow: hidden;
    margin: 10px 0;
}

.progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #4CAF50, #45a049);
    border-radius: 10px;
    transition: width 0.3s ease;
}

.achievement-card {
    background: linear-gradient(135deg, #FFD700, #FFA500);
    border-radius: 15px;
    padding: 15px;
    margin: 10px 0;
    color: white;
    text-align: center;
    box-shadow: 0 4px 15px rgba(255, 215, 0, 0.3);
}

.stats-card {
    background: rgba(255, 255, 255, 0.9);
    border-radius: 10px;
    padding: 15px;
    margin: 10px 0;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 2px;
}

.stTabs [data-baseweb="tab"] {
    background-color: rgba(255, 255, 255, 0.1);
    border-radius: 5px 5px 0 0;
    padding: 10px 20px;
    border: none;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background-color: rgba(255, 255, 255, 0.2);
    border-bottom: 2px solid #4CAF50;
}

.sidebar .sidebar-content {
    background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
}

.main-header {
    text-align: center;
    margin-bottom: 30px;
}

.emotion-emoji {
    font-size: 3em;
    margin: 10px;
}

.metric-container {
    display: flex;
    justify-content: space-around;
    flex-wrap: wrap;
    margin: 20px 0;
}

.metric-item {
    text-align: center;
    margin: 10px;
    padding: 15px;
    background: rgba(255, 255, 255, 0.1);
    border-radius: 10px;
    backdrop-filter: blur(10px);
}
</style>
""", unsafe_allow_html=True)

# Global queue for thread-safe communication between video processing and main thread
emotion_queue = Queue(maxsize=10)

# Initialize session state
if 'emotion_history' not in st.session_state:
    st.session_state.emotion_history = []
if 'start_time' not in st.session_state:
    st.session_state.start_time = datetime.now()
if 'current_emotion' not in st.session_state:
    st.session_state.current_emotion = "Neutral"
if 'emotion_counts' not in st.session_state:
    st.session_state.emotion_counts = {emotion: 0 for emotion in ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]}
if 'achievements' not in st.session_state:
    st.session_state.achievements = []
if 'session_duration' not in st.session_state:
    st.session_state.session_duration = 0

# UI placeholders for dynamic updates
if 'current_emotion_placeholder' not in st.session_state:
    st.session_state.current_emotion_placeholder = st.empty()
if 'confidence_placeholder' not in st.session_state:
    st.session_state.confidence_placeholder = st.empty()
if 'most_common_placeholder' not in st.session_state:
    st.session_state.most_common_placeholder = st.empty()
if 'achievement_placeholder' not in st.session_state:
    st.session_state.achievement_placeholder = st.empty()
if 'session_time_placeholder' not in st.session_state:
    st.session_state.session_time_placeholder = st.empty()
if 'total_detections_placeholder' not in st.session_state:
    st.session_state.total_detections_placeholder = st.empty()

# Emotion labels and emojis
emotion_data = {
    "Angry": {"emoji": "😠", "color": "#FF4500"},
    "Disgust": {"emoji": "🤢", "color": "#228B22"},
    "Fear": {"emoji": "😨", "color": "#800080"},
    "Happy": {"emoji": "😊", "color": "#FFD700"},
    "Sad": {"emoji": "😢", "color": "#4169E1"},
    "Surprise": {"emoji": "😲", "color": "#FF1493"},
    "Neutral": {"emoji": "😐", "color": "#708090"}
}

emotion_labels = list(emotion_data.keys())

# Load face detector
@st.cache_resource
def load_face_cascade():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

face_cascade = load_face_cascade()

# Load emotion model
@st.cache_resource
def load_emotion_model():
    model = load_model("emotion_model.h5")
    return model

model = load_emotion_model()

# Achievement system
def check_achievements():
    achievements = []

    # Time-based achievements
    session_time = (datetime.now() - st.session_state.start_time).seconds
    if session_time > 300 and "Long Session" not in [a['title'] for a in st.session_state.achievements]:
        achievements.append({
            'title': 'Long Session',
            'description': 'Used emotion detection for 5+ minutes!',
            'icon': '⏰'
        })

    # Emotion-based achievements
    total_emotions = sum(st.session_state.emotion_counts.values())
    if total_emotions > 50 and "Emotion Explorer" not in [a['title'] for a in st.session_state.achievements]:
        achievements.append({
            'title': 'Emotion Explorer',
            'description': 'Detected 50+ emotions!',
            'icon': '🔍'
        })

    if st.session_state.emotion_counts.get("Happy", 0) > 20 and "Joy Master" not in [a['title'] for a in st.session_state.achievements]:
        achievements.append({
            'title': 'Joy Master',
            'description': 'Detected happiness 20+ times!',
            'icon': '😄'
        })

    return achievements

# Function to process emotion data from queue (thread-safe)
def process_emotion_queue():
    """Process emotion data from the queue and update session state"""
    updated = False
    processed_count = 0

    while not emotion_queue.empty():
        try:
            emotion_data_packet = emotion_queue.get_nowait()
            emotion = emotion_data_packet['emotion']
            confidence = emotion_data_packet['confidence']
            timestamp = emotion_data_packet['timestamp']

            # Update session state
            st.session_state.current_emotion = emotion
            st.session_state.emotion_history.append({
                'emotion': emotion,
                'confidence': confidence,
                'timestamp': timestamp
            })

            # Update counts
            st.session_state.emotion_counts[emotion] += 1

            # Keep only last 100 entries
            if len(st.session_state.emotion_history) > 100:
                st.session_state.emotion_history.pop(0)

            # Check for achievements
            new_achievements = check_achievements()
            for achievement in new_achievements:
                if achievement not in st.session_state.achievements:
                    st.session_state.achievements.append(achievement)

            updated = True
            processed_count += 1

        except Exception as e:
            print(f"Queue processing error: {e}")
            break  # Exit if there's any issue with queue processing

    # Update UI placeholders if we have new data
    if updated:
        update_ui_placeholders()
        print(f"Processed {processed_count} emotion updates")

    return updated

# Function to update UI placeholders with current data
def update_ui_placeholders():
    """Update all UI placeholders with current session state data"""
    try:
        # Update current emotion display
        current_emotion = st.session_state.current_emotion
        emoji = emotion_data[current_emotion]["emoji"]
        st.session_state.current_emotion_placeholder.markdown(
            f"<div style='text-align: center; font-size: 4em;'>{emoji}</div><h3 style='text-align: center;'>{current_emotion}</h3>",
            unsafe_allow_html=True
        )

        # Update confidence meter
        if st.session_state.emotion_history:
            latest = st.session_state.emotion_history[-1]
            confidence = latest['confidence']
            # Create a container for progress and caption
            with st.session_state.confidence_placeholder.container():
                st.progress(confidence / 100)
                st.caption(f"Confidence: {confidence:.1f}%")

        # Update most common emotion
        total = sum(st.session_state.emotion_counts.values())
        if total > 0:
            most_common = max(st.session_state.emotion_counts.items(), key=lambda x: x[1])
            st.session_state.most_common_placeholder.metric(
                "Most Detected",
                f"{emotion_data[most_common[0]]['emoji']} {most_common[0]}",
                most_common[1]
            )

        # Update session time
        session_time = datetime.now() - st.session_state.start_time
        hours, remainder = divmod(session_time.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        st.session_state.session_time_placeholder.metric("Session Time", f"{hours:02d}:{minutes:02d}:{seconds:02d}")

        # Update total detections
        total_detections = sum(st.session_state.emotion_counts.values())
        st.session_state.total_detections_placeholder.metric("Total Detections", total_detections)

        # Update achievements
        if st.session_state.achievements:
            achievement_html = "### 🏆 Achievements\n"
            for achievement in st.session_state.achievements[-3:]:  # Show last 3
                achievement_html += f"{achievement['icon']} **{achievement['title']}**\n"
            st.session_state.achievement_placeholder.markdown(achievement_html)

    except Exception as e:
        # Silently handle any UI update errors
        pass

# Video processing class with enhanced features
class EmotionDetector(VideoTransformerBase):
    def __init__(self):
        self.last_emotion = "Neutral"
        self.frame_count = 0
        self.confidence_history = []

    def transform(self, frame):
        self.frame_count += 1

        img = frame.to_ndarray(format="bgr24")
        display_img = img.copy()

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        current_emotions = []

        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (48, 48))
            roi = roi / 255.0
            roi = np.reshape(roi, (1, 48, 48, 1))

            prediction = model.predict(roi, verbose=0)
            emotion_index = np.argmax(prediction)
            emotion = emotion_labels[emotion_index]
            confidence = np.max(prediction) * 100

            current_emotions.append((emotion, confidence))

            # Enhanced face rectangle with emotion-based colors
            color = tuple(int(emotion_data[emotion]["color"][i:i+2], 16) for i in (1, 3, 5))
            cv2.rectangle(display_img, (x, y), (x+w, y+h), color, 3)

            # Enhanced text display
            label = f"{emotion_data[emotion]['emoji']} {emotion} ({confidence:.1f}%)"
            cv2.putText(display_img, label, (x, y-15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Add confidence bar
            bar_width = int(w * (confidence / 100))
            cv2.rectangle(display_img, (x, y+h+5), (x+bar_width, y+h+15), color, -1)
            cv2.rectangle(display_img, (x, y+h+5), (x+w, y+h+15), (255, 255, 255), 1)

        # Send emotion data to main thread via queue (every 10 frames)
        if self.frame_count % 10 == 0 and current_emotions:
            # Use the emotion with highest confidence
            best_emotion, best_confidence = max(current_emotions, key=lambda x: x[1])

            if best_emotion != self.last_emotion:
                self.last_emotion = best_emotion

                # Put emotion data in queue for main thread to process
                try:
                    emotion_data_packet = {
                        'emotion': best_emotion,
                        'confidence': best_confidence,
                        'timestamp': datetime.now()
                    }
                    # Clear queue if full to avoid blocking
                    if emotion_queue.full():
                        try:
                            emotion_queue.get_nowait()
                        except:
                            pass
                    emotion_queue.put_nowait(emotion_data_packet)
                except:
                    pass  # Silently ignore if queue operations fail

        return display_img

# Main UI
def main():
    # Animated header
    st.markdown('<div class="main-header fade-in">', unsafe_allow_html=True)
    st.markdown('<h1 class="gradient-text">🎭 Advanced Emotion Detection</h1>', unsafe_allow_html=True)
    st.markdown('<p style="font-size: 1.2em; color: #666;">Real-time facial emotion analysis with interactive insights</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Process any pending emotion data from the queue
    process_emotion_queue()

    # Sidebar with stats
    with st.sidebar:
        st.markdown('<div class="glass-card slide-left">', unsafe_allow_html=True)
        st.markdown("### 📊 Session Statistics")

        # Manual refresh button for better responsiveness
        if st.button("🔄 Refresh Stats", key="refresh_btn"):
            process_emotion_queue()
            update_ui_placeholders()

        # Session time placeholder
        st.session_state.session_time_placeholder = st.empty()
        session_time = datetime.now() - st.session_state.start_time
        hours, remainder = divmod(session_time.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        st.session_state.session_time_placeholder.metric("Session Time", f"{hours:02d}:{minutes:02d}:{seconds:02d}")

        # Total detections placeholder
        st.session_state.total_detections_placeholder = st.empty()
        total_detections = sum(st.session_state.emotion_counts.values())
        st.session_state.total_detections_placeholder.metric("Total Detections", total_detections)

        # Current emotion
        current_emoji = emotion_data[st.session_state.current_emotion]["emoji"]
        st.markdown(f"### Current Emotion: {current_emoji} {st.session_state.current_emotion}")

        # Achievement placeholder
        st.session_state.achievement_placeholder = st.empty()
        if st.session_state.achievements:
            achievement_html = "### 🏆 Achievements\n"
            for achievement in st.session_state.achievements[-3:]:  # Show last 3
                achievement_html += f"{achievement['icon']} **{achievement['title']}**\n"
            st.session_state.achievement_placeholder.markdown(achievement_html)

        st.markdown('</div>', unsafe_allow_html=True)

    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🎥 Live Detection", "📈 Analytics", "🏆 Achievements", "ℹ️ About"])

    with tab1:
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
            st.subheader("📹 Real-Time Emotion Detection")
            st.write("Click *START* to activate your webcam for emotion analysis.")

            if model is not None:
                emotion_detector = webrtc_streamer(
                    key="emotion-detection",
                    video_processor_factory=EmotionDetector,  # Using newer API
                    rtc_configuration=RTC_CONFIGURATION,
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )
            else:
                st.error("❌ Emotion model not loaded. Please check if 'emotion_model.h5' exists.")

            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="glass-card slide-right">', unsafe_allow_html=True)
            st.subheader("🎯 Current Status")

            # Current emotion display with placeholder
            st.session_state.current_emotion_placeholder = st.empty()
            current_emotion = st.session_state.current_emotion
            emoji = emotion_data[current_emotion]["emoji"]
            st.session_state.current_emotion_placeholder.markdown(
                f"<div style='text-align: center; font-size: 4em;'>{emoji}</div><h3 style='text-align: center;'>{current_emotion}</h3>",
                unsafe_allow_html=True
            )

            # Emotion confidence meter with placeholder
            st.session_state.confidence_placeholder = st.empty()
            if st.session_state.emotion_history:
                latest = st.session_state.emotion_history[-1]
                confidence = latest['confidence']
                with st.session_state.confidence_placeholder.container():
                    st.progress(confidence / 100)
                    st.caption(f"Confidence: {confidence:.1f}%")

            # Quick stats with placeholder
            st.session_state.most_common_placeholder = st.empty()
            total = sum(st.session_state.emotion_counts.values())
            if total > 0:
                most_common = max(st.session_state.emotion_counts.items(), key=lambda x: x[1])
                st.session_state.most_common_placeholder.metric(
                    "Most Detected",
                    f"{emotion_data[most_common[0]]['emoji']} {most_common[0]}",
                    most_common[1]
                )

            st.markdown('</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="fade-in">', unsafe_allow_html=True)

        if not st.session_state.emotion_history:
            st.info("🎥 Start the webcam to begin collecting emotion data for analytics!")
        else:
            # Emotion distribution chart
            st.subheader("📊 Emotion Distribution")

            # Filter out zero counts
            emotion_counts = {k: v for k, v in st.session_state.emotion_counts.items() if v > 0}

            if emotion_counts:
                fig = px.pie(
                    values=list(emotion_counts.values()),
                    names=[f"{emotion_data[k]['emoji']} {k}" for k in emotion_counts.keys()],
                    title="Emotion Distribution",
                    color_discrete_sequence=[emotion_data[k]["color"] for k in emotion_counts.keys()]
                )
                fig.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig, use_container_width=True)

            # Emotion timeline
            st.subheader("📈 Emotion Timeline")

            if len(st.session_state.emotion_history) > 1:
                df = pd.DataFrame(st.session_state.emotion_history[-50:])  # Last 50 detections

                fig = px.line(
                    df,
                    x='timestamp',
                    y='confidence',
                    color='emotion',
                    color_discrete_map={k: v["color"] for k, v in emotion_data.items()},
                    title="Emotion Confidence Over Time",
                    markers=True
                )
                fig.update_layout(xaxis_title="Time", yaxis_title="Confidence (%)")
                st.plotly_chart(fig, use_container_width=True)

            # Emotion frequency chart
            st.subheader("📋 Emotion Frequency")

            emotions = list(emotion_counts.keys())
            counts = list(emotion_counts.values())

            fig = go.Figure(data=[
                go.Bar(
                    x=emotions,
                    y=counts,
                    marker_color=[emotion_data[e]["color"] for e in emotions],
                    text=[f"{emotion_data[e]['emoji']} {c}" for e, c in zip(emotions, counts)],
                    textposition='auto',
                )
            ])
            fig.update_layout(
                title="Emotion Detection Frequency",
                xaxis_title="Emotion",
                yaxis_title="Count"
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="fade-in">', unsafe_allow_html=True)
        st.subheader("🏆 Achievement System")

        if not st.session_state.achievements:
            st.info("🎯 Start using the emotion detector to unlock achievements!")
            st.markdown("""
            **Available Achievements:**
            - ⏰ **Long Session**: Use emotion detection for 5+ minutes
            - 🔍 **Emotion Explorer**: Detect 50+ emotions
            - 😄 **Joy Master**: Detect happiness 20+ times
            """)
        else:
            # Display achievements in a grid
            cols = st.columns(3)
            for i, achievement in enumerate(st.session_state.achievements):
                with cols[i % 3]:
                    st.markdown(f"""
                    <div class="achievement-card pulse">
                        <div style="font-size: 2em;">{achievement['icon']}</div>
                        <h4>{achievement['title']}</h4>
                        <p>{achievement['description']}</p>
                    </div>
                    """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with tab4:
        st.markdown('<div class="fade-in">', unsafe_allow_html=True)
        st.subheader("ℹ️ About This App")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            ### 🎭 What is Emotion Detection?
            This advanced emotion detection system uses computer vision and deep learning to analyze facial expressions in real-time through your webcam.

            **Key Features:**
            - 🎥 Real-time video processing
            - 🧠 Deep learning emotion classification
            - 📊 Interactive analytics and charts
            - 🏆 Achievement system
            - 🎨 Beautiful, animated UI

            ### 🛠️ Technology Stack
            - **Computer Vision**: OpenCV
            - **Deep Learning**: TensorFlow/Keras
            - **Web Interface**: Streamlit
            - **Real-time Video**: WebRTC
            - **Data Visualization**: Plotly
            """)

        with col2:
            st.markdown("""
            ### 🎯 Supported Emotions
            """)

            for emotion, data in emotion_data.items():
                st.markdown(f"{data['emoji']} **{emotion}**")

            st.markdown("""
            ### 📈 Analytics Features
            - Real-time emotion tracking
            - Confidence scoring
            - Historical data visualization
            - Session statistics
            - Achievement progress
            """)

        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()