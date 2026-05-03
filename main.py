import tkinter as tk
from PIL import Image, ImageTk
import cv2
import json
import os
import sys
import mediapipe as mp

import matplotlib.pyplot as plt

try:
    import pygame
    pygame.mixer.init()
    HAS_AUDIO = True
except:
    HAS_AUDIO = False

import mmfcm

# ---------------------------------------------------------
# ABSOLUTE PATH SETUP
# ---------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(BASE_DIR, "defaults")
CONFIG_FILE = os.path.join(BASE_DIR, "user_config.json")

EMOTIONS = ["happy", "sad", "angry", "stressed", "tired", "neutral"]

# ---------------------------------------------------------

def load_user_config():
    if not os.path.exists(CONFIG_FILE):
        return {}
    try:
        with open(CONFIG_FILE, "r") as f:
            return json.load(f)
    except:
        return {}

# ---------------------------------------------------------

def get_asset_path(emotion, key, config):

    # Try config
    if emotion in config and key in config[emotion]:
        path = config[emotion][key]
        if path and os.path.exists(path):
            return path

    # Try defaults
    if key == "music":
        for name in [f"{emotion}m.mp3", f"{emotion}.mp3"]:
            path = os.path.join(DEFAULT_DIR, name)
            if os.path.exists(path):
                return path

    if key == "visual":
        for name in [
            f"{emotion}.jpg",
            f"{emotion}.png",
            f"{emotion}.jpeg"
        ]:
            path = os.path.join(DEFAULT_DIR, name)
            if os.path.exists(path):
                return path

    return None

# ---------------------------------------------------------

class EmotionInterface:

    def __init__(self, root, emotion, config):

        self.root = root
        self.root.title(f"Detected Emotion: {emotion.upper()}")
        self.root.geometry("1000x700")
        self.root.configure(bg="black")

        self.emotion = emotion
        self.config = config

        self.slogan_text = "Embrace the moment."
        if emotion in config and "slogan" in config[emotion]:
            self.slogan_text = config[emotion]["slogan"]

        self.music_path = get_asset_path(emotion, "music", config)
        self.visual_path = get_asset_path(emotion, "visual", config)

        print("Emotion:", emotion)
        print("Music:", self.music_path)
        print("Visual:", self.visual_path)

        self.build_layout()

        self.play_music()
        self.show_image()

    # ---------------------------------------------------------

    def build_layout(self):

        # TOP SLOGAN BAR
        top = tk.Frame(self.root, bg="#222")
        top.place(relx=0, rely=0, relwidth=1.0, relheight=0.1)

        tk.Label(
            top,
            text=self.slogan_text.upper(),
            font=("Helvetica", 22, "bold"),
            fg="white",
            bg="#222"
        ).pack(expand=True, fill="both")

        # VISUAL FRAME
        self.frame_visual = tk.Frame(self.root, bg="black")
        self.frame_visual.place(relx=0, rely=0.1, relwidth=0.95, relheight=0.9)

        self.lbl_visual = tk.Label(self.frame_visual, bg="black")
        self.lbl_visual.pack(expand=True)

        # SIDE CONTROLS
        controls = tk.Frame(self.root, bg="#333")
        controls.place(relx=0.95, rely=0.1, relwidth=0.05, relheight=0.9)

        self.create_button(controls, "PLAY", "#2ecc71", self.play_music)
        self.create_button(controls, "PAUSE", "#f1c40f", self.pause_music)
        self.create_button(controls, "STOP", "#e74c3c", self.stop_music)
        self.create_button(controls, "EXIT", "#95a5a6", self.close_app)

    # ---------------------------------------------------------

    def create_button(self, parent, text, color, command):
        btn = tk.Button(parent, text=text, bg=color, fg="white",
                        font=("Arial", 8, "bold"), command=command)
        btn.pack(fill="x", pady=5, padx=2)

    # ---------------------------------------------------------

    def show_image(self):
        if not self.visual_path:
            self.lbl_visual.config(text="IMAGE NOT FOUND", fg="red")
            return

        try:
            img = Image.open(self.visual_path)
            img = img.resize((900, 600))
            self.tk_img = ImageTk.PhotoImage(img)
            self.lbl_visual.config(image=self.tk_img)
        except Exception as e:
            print("Image load error:", e)
            self.lbl_visual.config(text="IMAGE LOAD ERROR", fg="red")

    # ---------------------------------------------------------

    def play_music(self):
        if HAS_AUDIO and self.music_path:
            pygame.mixer.music.load(self.music_path)
            pygame.mixer.music.play(-1)

    def pause_music(self):
        if HAS_AUDIO:
            pygame.mixer.music.pause()

    def stop_music(self):
        if HAS_AUDIO:
            pygame.mixer.music.stop()

    def close_app(self):
        if HAS_AUDIO:
            pygame.mixer.music.stop()
        self.root.destroy()
        sys.exit(0)

# ---------------------------------------------------------

def wait_for_body():
    mp_pose = mp.solutions.pose
    cap = cv2.VideoCapture(0)

    with mp_pose.Pose(min_detection_confidence=0.5) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)

            if res.pose_landmarks:
                break

            cv2.imshow("Show Body To Start", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

# ---------------------------------------------------------
# ---------------------------------------------------------
# EMOTION SCORE GRAPH
# ---------------------------------------------------------

def show_emotion_graph(scores):

    emotions = list(scores.keys())
    values = list(scores.values())

    # Convert to percentage
    values = [v * 100 for v in values]

    plt.figure(figsize=(8,5))
    plt.bar(emotions, values)

    plt.title("Emotion Analysis Scores")
    plt.xlabel("Emotion")
    plt.ylabel("Confidence (%)")

    # Save to Downloads
    downloads = os.path.join(os.path.expanduser("~"), "Downloads")
    save_path = os.path.join(downloads, "emotion_scores.png")

    plt.savefig(save_path)

    print("Graph saved to:", save_path)

    # Popup window
    plt.show()
    #____________

if __name__ == "__main__":

    wait_for_body()

    scores, detected_emotion = mmfcm.start_analysis_pipeline()

    show_emotion_graph(scores)

    config = load_user_config()

    root = tk.Tk()
    EmotionInterface(root, detected_emotion, config)
    root.mainloop()