import streamlit as st
from transformers import BlipProcessor, BlipForConditionalGeneration, WhisperProcessor, WhisperForConditionalGeneration
from PIL import Image
import requests
from io import BytesIO
import torch
import soundfile as sf
import numpy as np
from streamlit_mic_recorder import mic_recorder
import tempfile
import os
import io

# Page configuration
st.set_page_config(
    page_title="Multi-Modal AI Assistant",
    page_icon="🤖",
    layout="wide"
)

# Title and description
st.title("🤖 Multi-Modal AI Assistant")
st.markdown("""
Experience AI-powered image captioning and speech-to-text transcription!
""")

# Cache model loading
@st.cache_resource
def load_image_caption_model():
    """Load BLIP model for image captioning"""
    try:
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        return processor, model
    except Exception as e:
        st.error(f"Error loading image captioning model: {str(e)}")
        return None, None

@st.cache_resource
def load_speech_to_text_model():
    """Load Whisper model for speech-to-text"""
    try:
        processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
        model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")
        model.config.forced_decoder_ids = None
        return processor, model
    except Exception as e:
        st.error(f"Error loading speech-to-text model: {str(e)}")
        return None, None

def generate_caption(image, processor, model):
    """Generate caption for the given image"""
    try:
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        inputs = processor(image, return_tensors="pt")
        
        with torch.no_grad():
            out = model.generate(**inputs, max_length=50)
        
        caption = processor.decode(out[0], skip_special_tokens=True)
        return caption
    except Exception as e:
        return f"Error generating caption: {str(e)}"

def load_image_from_url(url):
    """Load image from URL"""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content))
        return image, None
    except requests.exceptions.RequestException as e:
        return None, f"Error fetching image: {str(e)}"
    except Exception as e:
        return None, f"Error opening image: {str(e)}"

def transcribe_audio(audio_data, sample_rate, processor, model):
    """Transcribe audio to text"""
    try:
        # Ensure audio is float32
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32768.0
        elif audio_data.dtype == np.int32:
            audio_data = audio_data.astype(np.float32) / 2147483648.0
        elif audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        
        # Convert stereo to mono if needed
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        # Normalize
        if np.abs(audio_data).max() > 1.0:
            audio_data = audio_data / np.abs(audio_data).max()
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            duration = len(audio_data) / sample_rate
            target_length = int(duration * 16000)
            audio_data = np.interp(
                np.linspace(0, len(audio_data), target_length),
                np.arange(len(audio_data)),
                audio_data
            )
            sample_rate = 16000
        
        # Process audio
        inputs = processor(audio_data, sampling_rate=sample_rate, return_tensors="pt")
        
        with torch.no_grad():
            predicted_ids = model.generate(inputs["input_features"])
        
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        return transcription
    except Exception as e:
        return f"Error transcribing audio: {str(e)}"

def load_audio_from_bytes(audio_bytes):
    """Load audio from bytes (for mic recorder)"""
    try:
        # Try to read directly from bytes
        audio_data, sample_rate = sf.read(io.BytesIO(audio_bytes))
        return audio_data, sample_rate, None
    except Exception as e:
        # If that fails, try saving to temp file with different extensions
        for ext in ['.wav', '.webm', '.ogg']:
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_file:
                    tmp_file.write(audio_bytes)
                    tmp_path = tmp_file.name
                
                audio_data, sample_rate = sf.read(tmp_path)
                os.unlink(tmp_path)
                return audio_data, sample_rate, None
            except:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                continue
        
        return None, None, f"Error loading audio: {str(e)}"

def load_audio_from_file(uploaded_file):
    """Load audio from uploaded file"""
    try:
        audio_bytes = uploaded_file.read()
        audio_data, sample_rate = sf.read(io.BytesIO(audio_bytes))
        return audio_data, sample_rate, None
    except Exception as e:
        # Fallback: save to temp file
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                uploaded_file.seek(0)
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name
            
            audio_data, sample_rate = sf.read(tmp_path)
            os.unlink(tmp_path)
            return audio_data, sample_rate, None
        except Exception as e2:
            return None, None, f"Error loading audio: {str(e2)}"

def load_audio_from_url(url):
    """Load audio from URL"""
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        
        audio_bytes = response.content
        audio_data, sample_rate = sf.read(io.BytesIO(audio_bytes))
        
        return audio_data, sample_rate, None
    except Exception as e:
        return None, None, f"Error loading audio from URL: {str(e)}"

def process_voice_command(transcription, img_processor, img_model):
    """Process voice commands for image captioning"""
    transcription_lower = transcription.lower()
    
    # Check for URL in transcription
    words = transcription.split()
    for word in words:
        if word.startswith('http://') or word.startswith('https://'):
            st.info(f"🔍 Detected URL in voice command: {word}")
            image, error = load_image_from_url(word)
            if error:
                st.error(error)
            else:
                col1, col2 = st.columns(2)
                with col1:
                    st.image(image, caption="Image from Voice Command", use_container_width=True)
                with col2:
                    with st.spinner("Generating caption..."):
                        caption = generate_caption(image, img_processor, img_model)
                    st.success("Caption Generated!")
                    st.markdown("### 💬 Caption:")
                    st.info(caption)
            return True
    
    # Check for camera command
    if 'camera' in transcription_lower or 'photo' in transcription_lower or 'picture' in transcription_lower:
        st.info("📷 Camera command detected! Please use the Camera Capture tab to take a photo.")
        return True
    
    return False

# Load models
with st.spinner("🔄 Loading AI models... This may take a moment on first run."):
    img_processor, img_model = load_image_caption_model()
    speech_processor, speech_model = load_speech_to_text_model()

if img_processor is None or img_model is None:
    st.error("❌ Failed to load image captioning model.")
    st.stop()

if speech_processor is None or speech_model is None:
    st.error("❌ Failed to load speech-to-text model.")
    st.stop()

st.success("✅ All models loaded successfully!")

# Initialize session state
if 'last_transcription' not in st.session_state:
    st.session_state.last_transcription = ""

# Main tabs
main_tab1, main_tab2 = st.tabs(["📸 Image Captioning", "🎤 Speech-to-Text"])

# ========== IMAGE CAPTIONING TAB ==========
with main_tab1:
    st.header("📸 Image Captioning")
    st.markdown("Generate AI-powered captions for your images using three methods:")
    
    img_tab1, img_tab2, img_tab3 = st.tabs(["📁 Upload Image", "🔗 Image URL", "📷 Camera Capture"])
    
    # Upload Image
    with img_tab1:
        st.subheader("Upload an Image File")
        uploaded_file = st.file_uploader(
            "Choose an image...", 
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="img_upload"
        )
        
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file)
                col1, col2 = st.columns(2)
                
                with col1:
                    st.image(image, caption="Uploaded Image", use_container_width=True)
                
                with col2:
                    with st.spinner("Generating caption..."):
                        caption = generate_caption(image, img_processor, img_model)
                    st.success("Caption Generated!")
                    st.markdown("### 💬 Caption:")
                    st.info(caption)
            except Exception as e:
                st.error(f"Error processing uploaded file: {str(e)}")
    
    # Image URL
    with img_tab2:
        st.subheader("Enter Image URL")
        url_input = st.text_input(
            "Paste image URL here:",
            placeholder="https://example.com/image.jpg",
            key="img_url"
        )
        
        if st.button("Generate Caption from URL", key="img_url_button"):
            if url_input:
                with st.spinner("Fetching and processing image..."):
                    image, error = load_image_from_url(url_input)
                
                if error:
                    st.error(error)
                else:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.image(image, caption="Image from URL", use_container_width=True)
                    
                    with col2:
                        with st.spinner("Generating caption..."):
                            caption = generate_caption(image, img_processor, img_model)
                        st.success("Caption Generated!")
                        st.markdown("### 💬 Caption:")
                        st.info(caption)
            else:
                st.warning("Please enter a valid URL.")
    
    # Camera Capture
    with img_tab3:
        st.subheader("Capture Photo with Camera")
        st.markdown("Click below to open your camera and take a photo.")
        
        camera_photo = st.camera_input("Take a picture", key="camera")
        
        if camera_photo is not None:
            try:
                image = Image.open(camera_photo)
                col1, col2 = st.columns(2)
                
                with col1:
                    st.image(image, caption="Captured Photo", use_container_width=True)
                
                with col2:
                    with st.spinner("Generating caption..."):
                        caption = generate_caption(image, img_processor, img_model)
                    st.success("Caption Generated!")
                    st.markdown("### 💬 Caption:")
                    st.info(caption)
            except Exception as e:
                st.error(f"Error processing camera photo: {str(e)}")

# ========== SPEECH-TO-TEXT TAB ==========
with main_tab2:
    st.header("🎤 Speech-to-Text Transcription")
    st.markdown("Convert speech to text using three methods:")
    
    speech_tab1, speech_tab2, speech_tab3 = st.tabs(["🎙️ Record Audio", "📁 Upload Audio", "🔗 Audio URL"])
    
    # Record Audio
    with speech_tab1:
        st.subheader("Record Audio from Microphone")
        st.markdown("Click the microphone button to start recording. Click again to stop.")
        
        audio = mic_recorder(
            start_prompt="🎙️ Start Recording",
            stop_prompt="⏹️ Stop Recording",
            just_once=False,
            use_container_width=True,
            key="mic_recorder"
        )
        
        if audio:
            try:
                # Display audio player
                st.audio(audio['bytes'], format='audio/wav')
                
                # Load audio from bytes
                with st.spinner("Loading audio..."):
                    audio_data, sample_rate, error = load_audio_from_bytes(audio['bytes'])
                
                if error:
                    st.error(error)
                else:
                    with st.spinner("Transcribing audio..."):
                        transcription = transcribe_audio(audio_data, sample_rate, speech_processor, speech_model)
                    
                    st.success("Transcription Complete!")
                    st.markdown("### 📝 Transcription:")
                    st.info(transcription)
                    
                    st.session_state.last_transcription = transcription
                    
                    # Check for voice commands
                    st.markdown("---")
                    st.markdown("#### 🎯 Smart Features")
                    if st.button("Process as Voice Command", key="voice_cmd_mic"):
                        process_voice_command(transcription, img_processor, img_model)
                
            except Exception as e:
                st.error(f"Error processing recorded audio: {str(e)}")
    
    # Upload Audio
    with speech_tab2:
        st.subheader("Upload an Audio File")
        uploaded_audio = st.file_uploader(
            "Choose an audio file...",
            type=["wav", "mp3", "m4a", "flac", "ogg"],
            key="audio_upload"
        )
        
        if uploaded_audio is not None:
            try:
                # Display audio player
                st.audio(uploaded_audio)
                
                # Load audio
                with st.spinner("Loading audio..."):
                    audio_data, sample_rate, error = load_audio_from_file(uploaded_audio)
                
                if error:
                    st.error(error)
                else:
                    with st.spinner("Transcribing audio..."):
                        transcription = transcribe_audio(audio_data, sample_rate, speech_processor, speech_model)
                    
                    st.success("Transcription Complete!")
                    st.markdown("### 📝 Transcription:")
                    st.info(transcription)
                    
                    st.session_state.last_transcription = transcription
                    
                    # Check for voice commands
                    st.markdown("---")
                    st.markdown("#### 🎯 Smart Features")
                    if st.button("Process as Voice Command", key="voice_cmd_upload"):
                        process_voice_command(transcription, img_processor, img_model)
                
            except Exception as e:
                st.error(f"Error processing uploaded audio: {str(e)}")
    
    # Audio URL
    with speech_tab3:
        st.subheader("Enter Audio URL")
        audio_url_input = st.text_input(
            "Paste audio URL here:",
            placeholder="https://example.com/audio.wav",
            key="audio_url"
        )
        
        if st.button("Transcribe Audio from URL", key="audio_url_button"):
            if audio_url_input:
                with st.spinner("Fetching and processing audio..."):
                    audio_data, sample_rate, error = load_audio_from_url(audio_url_input)
                
                if error:
                    st.error(error)
                else:
                    st.success("Audio loaded successfully!")
                    
                    with st.spinner("Transcribing audio..."):
                        transcription = transcribe_audio(audio_data, sample_rate, speech_processor, speech_model)
                    
                    st.success("Transcription Complete!")
                    st.markdown("### 📝 Transcription:")
                    st.info(transcription)
                    
                    st.session_state.last_transcription = transcription
                    
                    # Check for voice commands
                    st.markdown("---")
                    st.markdown("#### 🎯 Smart Features")
                    if st.button("Process as Voice Command", key="voice_cmd_url"):
                        process_voice_command(transcription, img_processor, img_model)
            else:
                st.warning("Please enter a valid URL.")

# Footer
st.markdown("---")
st.markdown("""
**About this app:** This multi-modal AI assistant combines:
- **BLIP** (Salesforce) for image captioning
- **Whisper Tiny** (OpenAI) for speech-to-text transcription

All models run locally without requiring API keys or external services. The app supports voice commands 
that can trigger image captioning automatically!
""")
