import cv2
import mediapipe as mp
import numpy as np

EMOTIONS = ["happy", "sad", "angry", "stressed", "tired", "neutral"]
mp_pose = mp.solutions.pose


def analyze_bld(frames):
    """
    Body-language emotion using MediaPipe Pose.

    Heuristic:
      - Compute wrist movement magnitude across frames.
      - Low motion  → tired / sad / stressed
      - High motion → happy / angry
      - Medium      → stressed / neutral mix.

    Output: dict emotion -> probability over EMOTIONS.
    """
    if not frames:
        return {e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS}

    movement_vals = []
    prev_left = None
    prev_right = None

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        for frame in frames:
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)

            if not result.pose_landmarks:
                continue

            lm = result.pose_landmarks.landmark

            # 15 = left wrist, 16 = right wrist in MediaPipe Pose
            left = np.array([lm[15].x * w, lm[15].y * h], dtype=np.float32)
            right = np.array([lm[16].x * w, lm[16].y * h], dtype=np.float32)

            if prev_left is not None and prev_right is not None:
                v = float(
                    np.linalg.norm(left - prev_left) + np.linalg.norm(right - prev_right)
                )
                movement_vals.append(v)

            prev_left = left
            prev_right = right

    if not movement_vals:
        # No pose detected → neutral fallback
        return {e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS}

    movement_vals = np.array(movement_vals, dtype=np.float32)
    avg_move = float(np.mean(movement_vals))
    low = float(np.percentile(movement_vals, 40))
    high = float(np.percentile(movement_vals, 80))

    # Basic heuristic mapping
    if avg_move < low:
        # Very calm body
        scores = {
            "happy": 0.05,
            "sad": 0.15,
            "angry": 0.05,
            "stressed": 0.20,
            "tired": 0.45,
            "neutral": 0.10,
        }
    elif avg_move > high:
        # Very energetic body
        scores = {
            "happy": 0.50,
            "sad": 0.05,
            "angry": 0.25,
            "stressed": 0.15,
            "tired": 0.03,
            "neutral": 0.02,
        }
    else:
        # Medium movement → more stress/neutral mix
        scores = {
            "happy": 0.20,
            "sad": 0.10,
            "angry": 0.10,
            "stressed": 0.30,
            "tired": 0.20,
            "neutral": 0.10,
        }

    total = sum(scores.values())
    for k in scores:
        scores[k] /= total

    return scores
