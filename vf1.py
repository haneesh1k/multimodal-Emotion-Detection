import numpy as np
from scipy.fft import rfft, rfftfreq

EMOTIONS = ["happy", "sad", "angry", "stressed", "tired", "neutral"]


def analyze_vf1(audio, sample_rate):

    if audio is None or len(audio) == 0:
        return {e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS}

    x = np.asarray(audio, dtype=np.float32)
    x = x - np.mean(x)

    max_abs = float(np.max(np.abs(x))) if len(x) > 0 else 0.0
    if max_abs > 0:
        x = x / max_abs

    energy = float(np.mean(x**2))

    if len(x) > 1:
        zcr = float(((x[:-1] * x[1:]) < 0).mean())
    else:
        zcr = 0.0

    N = len(x)
    if N == 0:
        return {e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS}

    yf = np.abs(rfft(x))
    xf = rfftfreq(N, 1.0 / sample_rate)

    if np.sum(yf) == 0:
        centroid = 0.0
    else:
        centroid = float(np.sum(xf * yf) / np.sum(yf))

    # Updated balanced mapping

    if energy < 0.001:
        scores = {
            "happy": 0.05,
            "sad": 0.30,
            "angry": 0.05,
            "stressed": 0.10,
            "tired": 0.40,
            "neutral": 0.10,
        }

    elif energy > 0.01 and centroid > 1500:
        scores = {
            "happy": 0.25,
            "sad": 0.10,
            "angry": 0.35,
            "stressed": 0.20,
            "tired": 0.05,
            "neutral": 0.05,
        }

    elif energy > 0.008:
        scores = {
            "happy": 0.25,
            "sad": 0.15,
            "angry": 0.15,
            "stressed": 0.25,
            "tired": 0.10,
            "neutral": 0.10,
        }

    else:
        scores = {
            "happy": 0.15,
            "sad": 0.25,
            "angry": 0.05,
            "stressed": 0.20,
            "tired": 0.25,
            "neutral": 0.10,
        }

    total = sum(scores.values())
    return {k: v / total for k, v in scores.items()}