import numpy as np
import speech_recognition as sr

try:
    from transformers import pipeline
    _HAS_TRANSFORMERS = True
except:
    _HAS_TRANSFORMERS = False

# Six emotion classes
EMOTIONS = ["happy", "sad", "angry", "stressed", "tired", "neutral"]
_text_classifier = None


# ----------------- LOAD TRANSFORMERS MODEL -----------------
def _load_pipeline():
    global _text_classifier
    if _text_classifier is None and _HAS_TRANSFORMERS:
        try:
            _text_classifier = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                top_k=None,
            )
            print("[VTA] HF model loaded")
        except Exception as e:
            print("[VTA] HF load error:", e)
            _text_classifier = None


# ------------------- RULE-BASED ENGINE ---------------------
def _rule_based(text: str):
    t = text.lower()

    if any(w in t for w in ["stress", "stressed", "pressure", "tension", "anxious", "anxiety"]):
        return {"happy": 0.03, "sad": 0.10, "angry": 0.02, "stressed": 0.70, "tired": 0.10, "neutral": 0.05}

    if any(w in t for w in ["happy", "great", "awesome", "good", "love", "excited"]):
        return {"happy": 0.70, "sad": 0.05, "angry": 0.05, "stressed": 0.05, "tired": 0.05, "neutral": 0.10}

    if any(w in t for w in ["sad", "upset", "cry", "depressed", "lonely", "unhappy"]):
        return {"happy": 0.05, "sad": 0.70, "angry": 0.05, "stressed": 0.10, "tired": 0.05, "neutral": 0.05}

    if any(w in t for w in ["angry", "mad", "furious", "frustrated", "irritated"]):
        return {"happy": 0.05, "sad": 0.05, "angry": 0.70, "stressed": 0.15, "tired": 0.02, "neutral": 0.03}

    if any(w in t for w in ["tired", "exhausted", "sleepy", "fatigued"]):
        return {"happy": 0.05, "sad": 0.20, "angry": 0.02, "stressed": 0.10, "tired": 0.55, "neutral": 0.08}

    return {"happy": 0.10, "sad": 0.15, "angry": 0.05, "stressed": 0.20, "tired": 0.20, "neutral": 0.30}


# ----------------- MAP HF MODEL TO 6 CLASSES ----------------
def _map_hf(outputs):
    base = {e: 0.0 for e in EMOTIONS}
    for item in outputs:
        label = item["label"].lower()
        score = float(item["score"])

        if "joy" in label:
            base["happy"] += score
        elif "sad" in label:
            base["sad"] += score
        elif "anger" in label:
            base["angry"] += score
        elif "fear" in label:
            base["stressed"] += score
        elif "surprise" in label:
            base["tired"] += score * 0.3
            base["happy"] += score * 0.7
        elif "neutral" in label:
            base["neutral"] += score

    total = sum(base.values())
    if total == 0:
        return {"happy": 0, "sad": 0, "angry": 0, "stressed": 0, "tired": 0, "neutral": 1.0}

    return {k: v / total for k, v in base.items()}


# ------------------- FUSION LOGIC --------------------------
def _fuse(rule, hf, text):
    t = text.lower()
    w_rule = 0.5
    w_hf = 0.5

    if any(w in t for w in ["stress", "anxious", "pressure", "tension"]):
        w_rule = 0.7
        w_hf  = 0.3
    if any(w in t for w in ["angry", "furious", "mad"]):
        w_rule = 0.7
        w_hf  = 0.3
    if any(w in t for w in ["happy", "love", "excited"]):
        w_rule = 0.7
        w_hf  = 0.3

    fused = {e: w_rule * rule[e] + w_hf * hf[e] for e in EMOTIONS}
    total = sum(fused.values())
    return {e: fused[e] / total for e in EMOTIONS}


# ------------------- MAIN VTA FUNCTION ----------------------
def analyze_vta(audio_np, sample_rate):
    """
    VTA entry function used by run_all.py
    audio_np: float32 PCM [-1,1]
    returns: (emotion_scores, recognized_text)
    """

    if audio_np is None or len(audio_np) == 0:
        return {e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS}, ""

    # convert float32 to PCM 16 for SpeechRecognition
    pcm16 = np.clip(audio_np * 32768.0, -32768, 32767).astype(np.int16)
    raw = pcm16.tobytes()

    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 100
    recognizer.dynamic_energy_threshold = True
    audio_data = sr.AudioData(raw, sample_rate, 2)

    try:
        text = recognizer.recognize_google(audio_data)
        print("[VTA] Recognized:", text)
    except Exception as e:
        print("[VTA] No speech detected:", e)
        return {"happy": 0, "sad": 0, "angry": 0, "stressed": 0, "tired": 0, "neutral": 1}, ""

    # rule-based
    rule_scores = _rule_based(text)

    # HF model
    _load_pipeline()
    if _text_classifier is None:
        return rule_scores, text

    try:
        outputs = _text_classifier(text)[0]
        hf_scores = _map_hf(outputs)
        final_scores = _fuse(rule_scores, hf_scores, text)
    except Exception:
        final_scores = rule_scores

    return final_scores, text
