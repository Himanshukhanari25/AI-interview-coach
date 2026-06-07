import whisper
import sounddevice as sd
from scipy.io.wavfile import write
import warnings
import os

warnings.filterwarnings("ignore")

_whisper_model = None

def load_whisper_model(model_name="base"):
    """Load Whisper model with caching"""
    global _whisper_model
    if _whisper_model is None:
        try:
            _whisper_model = whisper.load_model(model_name)
        except Exception as e:
            print(f"Warning: Failed to load Whisper: {e}")
            return None
    return _whisper_model

def check_audio_devices():
    """Check if audio input devices are available"""
    try:
        devices = sd.query_devices()
        input_devices = [d for d in devices if d['max_input_channels'] > 0]
        return len(input_devices) > 0
    except Exception:
        return False

def record_audio(filename="audio.wav", duration=5, fs=44100):
    """Record audio from microphone"""
    try:
        if not check_audio_devices():
            raise RuntimeError("No audio input device found")
        
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
        sd.wait()
        
        if recording.max() == 0:
            raise RuntimeError("No audio detected")
        
        write(filename, fs, recording)
        return True
    except Exception as e:
        print(f"Recording error: {e}")
        return False

def speech_to_text(audio_path, model=None):
    """Convert speech to text using Whisper"""
    try:
        if not os.path.exists(audio_path):
            return ""
        
        if model is None:
            model = load_whisper_model()
        
        if model is None:
            return ""
        
        result = model.transcribe(audio_path)
        text = result.get("text", "").strip()
        return text
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""

def analyze_speech(text, duration):
    """Analyze speech characteristics"""
    if not text:
        return {
            "words": 0,
            "speed": 0,
            "confidence": 50,
            "filler_words": 0
        }
    
    words = len(text.split())
    speed = words / duration if duration > 0 else 0
    
    filler_words = ["um", "uh", "like", "you know", "basically", "actually"]
    filler_count = sum(text.lower().count(f) for f in filler_words)
    
    confidence = max(40, min(100, 80 - (filler_count * 3)))
    
    return {
        "words": words,
        "speed": round(speed, 2),
        "confidence": round(confidence),
        "filler_words": filler_count
    }