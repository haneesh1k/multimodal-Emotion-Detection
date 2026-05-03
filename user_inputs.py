import tkinter as tk
from tkinter import messagebox
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "user_config.json")
DEFAULT_DIR = os.path.join(BASE_DIR, "defaults")

EMOTIONS = ["happy", "sad", "angry", "stressed", "tired", "neutral"]

DEFAULT_ASSETS = {
    emo: {
        "music": os.path.join(DEFAULT_DIR, f"{emo}m.mp3"),
        "visual": os.path.join(DEFAULT_DIR, f"{emo}.jpg"),
        "slogan": ""
    }
    for emo in EMOTIONS
}

class ConfigApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Emotion Config")
        self.geometry("400x400")

        self.data = DEFAULT_ASSETS

        tk.Button(self, text="Save Config", command=self.save).pack(pady=20)

    def save(self):
        with open(CONFIG_FILE, "w") as f:
            json.dump(self.data, f, indent=4)
        messagebox.showinfo("Saved", "Configuration Saved")
        self.destroy()

if __name__ == "__main__":
    app = ConfigApp()
    app.mainloop()