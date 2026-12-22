import os
import tempfile
import threading
from pathlib import Path

import av
import cv2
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
