import cv2
import time
import threading
import pyaudio
import numpy as np
import sys

from fer1 import analyze_fer
from bld import analyze_bld
from vf1 import analyze_vf1
from vta import analyze_vta

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
DURATION = 15
RATE = 16000
CHANNELS = 1
CHUNK = 1024

# UPDATED FUSION WEIGHTS (Text priority increased)
FUSION_WEIGHTS = {
    "FER": 0.30,
    "VF1": 0.20,
    "BLD": 0.10,
    "VTA": 0.40
}

EMOTIONS = ["happy", "sad", "angry", "stressed", "tired", "neutral"]

# ---------------------------------------------------------
# CAPTURE FUNCTIONS
# ---------------------------------------------------------

def capture_video(frames_list, duration):
    cap = cv2.VideoCapture(0)
    start = time.time()

    while time.time() - start < duration:
        ret, frame = cap.read()
        if not ret:
            break

        frames_list.append(frame)

        # SHOW LIVE CAMERA
        cv2.imshow("Emotion Capture (Press Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def capture_audio(frames_list, duration):
    p = pyaudio.PyAudio()
    try:
        stream = p.open(format=pyaudio.paInt16,
                        channels=CHANNELS,
                        rate=RATE,
                        input=True,
                        frames_per_buffer=CHUNK)

        start = time.time()
        while time.time() - start < duration:
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames_list.append(data)

        stream.stop_stream()
        stream.close()
    except:
        pass

    p.terminate()


def fuse_scores(s_fer, s_bld, s_vf1, s_vta):
    final = {}
    for e in EMOTIONS:
        final[e] = (
            s_fer.get(e, 0) * FUSION_WEIGHTS["FER"] +
            s_bld.get(e, 0) * FUSION_WEIGHTS["BLD"] +
            s_vf1.get(e, 0) * FUSION_WEIGHTS["VF1"] +
            s_vta.get(e, 0) * FUSION_WEIGHTS["VTA"]
        )
    return final


# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------

def start_analysis_pipeline():
    print("\n[MMFCM] Starting Multimodal Capture (15s)...")

    video_frames = []
    audio_chunks = []

    t_vid = threading.Thread(target=capture_video, args=(video_frames, DURATION))
    t_aud = threading.Thread(target=capture_audio, args=(audio_chunks, DURATION))

    t_vid.start()
    t_aud.start()

    t_vid.join()
    t_aud.join()

    print("[MMFCM] Capture Complete. Processing...")

    if audio_chunks:
        audio_bytes = b"".join(audio_chunks)
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        audio_np = np.array([], dtype=np.float32)

    neutral = {e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS}

    s_fer = analyze_fer(video_frames) if video_frames else neutral
    s_bld = analyze_bld(video_frames) if video_frames else neutral
    s_vf1 = analyze_vf1(audio_np, RATE) if len(audio_np) > 0 else neutral

    if len(audio_np) > 0:
        s_vta, _ = analyze_vta(audio_np, RATE)
    else:
        s_vta = neutral

    fused = fuse_scores(s_fer, s_bld, s_vf1, s_vta)
    dominant_emotion = max(fused, key=fused.get)

    print("[MMFCM] Final Scores:", fused)
    print("[MMFCM] Result:", dominant_emotion.upper())

    return fused, dominant_emotion


if __name__ == "__main__":
    start_analysis_pipeline()