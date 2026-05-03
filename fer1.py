import cv2
import mediapipe as mp
import numpy as np

EMOTIONS = ["happy", "sad", "angry", "stressed", "tired", "neutral"]

mp_face_mesh = mp.solutions.face_mesh

LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318,
    402, 317, 14, 87, 178, 88, 95, 185, 40, 39, 37, 0, 267, 269, 270,
    409, 415, 310, 311, 312, 13, 82, 81, 42, 183, 78
]

NOSE_IDX = 1


def _neutral_scores():
    return {e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS}


def _map_features_to_emotion(avg_mouth_open, avg_face_move):

    if avg_face_move < 2.0 and avg_mouth_open < 0.18:
        scores = {
            "happy": 0.05,
            "sad": 0.25,
            "angry": 0.05,
            "stressed": 0.10,
            "tired": 0.40,
            "neutral": 0.15,
        }

    elif avg_face_move > 6.0 and avg_mouth_open > 0.28:
        scores = {
            "happy": 0.35,
            "sad": 0.05,
            "angry": 0.30,
            "stressed": 0.20,
            "tired": 0.05,
            "neutral": 0.05,
        }

    elif avg_mouth_open > 0.28:
        scores = {
            "happy": 0.20,
            "sad": 0.20,
            "angry": 0.10,
            "stressed": 0.30,
            "tired": 0.10,
            "neutral": 0.10,
        }

    elif avg_face_move >= 2.0:
        scores = {
            "happy": 0.20,
            "sad": 0.20,
            "angry": 0.10,
            "stressed": 0.25,
            "tired": 0.10,
            "neutral": 0.15,
        }

    else:
        scores = {
            "happy": 0.15,
            "sad": 0.25,
            "angry": 0.05,
            "stressed": 0.20,
            "tired": 0.15,
            "neutral": 0.20,
        }

    total = sum(scores.values())
    return {k: v / total for k, v in scores.items()}


def analyze_fer(frames):

    if not frames:
        return _neutral_scores()

    mouth_open_vals = []
    face_move_vals = []
    prev_nose = None

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        for i in range(0, len(frames), 3):
            frame = frames[i]
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            if not result.multi_face_landmarks:
                continue

            face_landmarks = result.multi_face_landmarks[0].landmark

            lip_points = []
            for idx in LIPS:
                if idx < len(face_landmarks):
                    lm = face_landmarks[idx]
                    lip_points.append((lm.x * w, lm.y * h))

            if len(lip_points) >= 4:
                xs = [p[0] for p in lip_points]
                ys = [p[1] for p in lip_points]
                mouth_width = max(xs) - min(xs) + 1e-6
                mouth_height = max(ys) - min(ys)
                mouth_open_ratio = float(mouth_height / mouth_width)
                mouth_open_vals.append(mouth_open_ratio)

            if NOSE_IDX < len(face_landmarks):
                nose_lm = face_landmarks[NOSE_IDX]
                nose_xy = np.array([nose_lm.x * w, nose_lm.y * h], dtype=np.float32)

                if prev_nose is not None:
                    move = float(np.linalg.norm(nose_xy - prev_nose))
                    face_move_vals.append(move)

                prev_nose = nose_xy

    if not mouth_open_vals and not face_move_vals:
        return _neutral_scores()

    avg_mouth_open = float(np.mean(mouth_open_vals)) if mouth_open_vals else 0.0
    avg_face_move = float(np.mean(face_move_vals)) if face_move_vals else 0.0

    return _map_features_to_emotion(avg_mouth_open, avg_face_move)