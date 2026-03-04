import streamlit as st
import av
import cv2
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

st.set_page_config(page_title="Real-Time Defect Detection", layout="wide")
st.title("Real-Time Object & Defect Detection")

# Load your custom trained model
@st.cache_resource
def load_model():
    # Make sure 'best.pt' is in the same directory as this script
    return YOLO('yolov8n.pt') 

model = load_model()

# Configure STUN servers for WebRTC connection routing
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    # Convert WebRTC frame to numpy array for OpenCV/YOLO
    img = frame.to_ndarray(format="bgr24")
    
    # Run YOLO inference (conf=0.5 sets a 50% confidence threshold)
    results = model.predict(img, conf=0.5)
    
    # Plot bounding boxes on the image
    res_plotted = results[0].plot()
    
    # Return processed frame to the browser
    return av.VideoFrame.from_ndarray(res_plotted, format="bgr24")

st.write("Click 'Start' to allow browser webcam access and run live inference.")

# Launch the WebRTC streamer
webrtc_streamer(
    key="yolo-inference",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=RTC_CONFIGURATION,
    video_frame_callback=video_frame_callback,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True
)