import re
import threading
import time
import winsound

import numpy as np
import pyperclip
import pystray
import sounddevice as sd
from faster_whisper import WhisperModel
from PIL import Image, ImageDraw
from pynput import keyboard

SAMPLE_RATE = 16000
HOTKEY = keyboard.Key.f9
COLORS = {
    "ready": "#22c55e",
    "listening": "#ef4444",
    "transcribing": "#eab308",
}

print("Loading Whisper model (base.en)...")
model = WhisperModel("base.en", device="cpu", compute_type="int8")

recording = False
transcribing = False
audio_chunks = []
stream = None
kb = keyboard.Controller()
tray_icon = None
listener = None


def make_icon_image(color: str) -> Image.Image:
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((8, 8, 56, 56), fill=color)
    return img


def set_state(state: str, tooltip: str):
    if tray_icon:
        tray_icon.icon = make_icon_image(COLORS[state])
        tray_icon.title = tooltip


def beep(freq: int, duration_ms: int = 80):
    try:
        winsound.Beep(freq, duration_ms)
    except RuntimeError:
        pass


def audio_callback(indata, frames, time_info, status):
    if recording:
        audio_chunks.append(indata[:, 0].copy())


def paste_text(text: str):
    old_clipboard = pyperclip.paste()
    pyperclip.copy(text)
    time.sleep(0.05)
    with kb.pressed(keyboard.Key.ctrl_l):
        kb.press("v")
        kb.release("v")
    time.sleep(0.3)
    pyperclip.copy(old_clipboard)

NUMBERS = {
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
NUMBER_WORDS = re.compile(r"\b(" + "|".join(NUMBERS) + r")\b", re.IGNORECASE)


def use_digits(text: str) -> str:
    return NUMBER_WORDS.sub(lambda m: NUMBERS[m.group().lower()], text)

def transcribe_and_paste(chunks):
    global transcribing
    transcribing = True
    set_state("transcribing", "Speakwriter: Transcribing...")
    try:
        audio = np.concatenate(chunks)
        segments, _ = model.transcribe(audio, vad_filter=True)
        text = " ".join(seg.text for seg in segments).strip()
        text = use_digits(text)
        print(f"📝 {text}")
        if text:
            paste_text(text)
    finally:
        transcribing = False
        set_state("ready", "Speakwriter: Ready (F9)")


def toggle_recording():
    global recording, audio_chunks, stream
    if transcribing:
        return
    if not recording:
        audio_chunks = []
        recording = True
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=audio_callback,
        )
        stream.start()
        beep(880)
        set_state("listening", "Speakwriter: Listening... (F9 to stop)")
        print("🎙️ Listening... (press F9 to stop)")
    else:
        recording = False
        stream.stop()
        stream.close()
        beep(520)
        if not audio_chunks:
            print("No audio captured.")
            set_state("ready", "Speakwriter: Ready (F9)")
            return
        print("🧠 Transcribing...")
        chunks = audio_chunks.copy()
        audio_chunks = []
        threading.Thread(
            target=transcribe_and_paste, args=(chunks,), daemon=True
        ).start()


def on_press(key):
    if key == HOTKEY:
        toggle_recording()


def on_quit(icon, item):
    if listener:
        listener.stop()
    icon.stop()

listener = keyboard.Listener(on_press=on_press)
listener.start()

tray_icon = pystray.Icon(
    "speakwriter",
    make_icon_image(COLORS["ready"]),
    "Speakwriter: Ready (F9)",
    menu=pystray.Menu(pystray.MenuItem("Quit", on_quit)),
)
print("Ready! Look for the green dot in your system tray (or ^ overflow).")
tray_icon.run()