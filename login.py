import tkinter as tk
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_SCRIPT = os.path.join(BASE_DIR, "main.py")

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Login")
        self.geometry("300x200")

        tk.Button(self, text="Start AI", command=self.launch_main).pack(pady=50)

    def launch_main(self):
        os.system(f'start cmd /k "python \"{MAIN_SCRIPT}\""')

if __name__ == "__main__":
    app = App()
    app.mainloop()