import time

import numpy as np
import pyperclip
import sounddevice as sd
from faster_whisper import WhisperModel
from pynput import keyboard

SAMPLE_RATE = 16000
HOTKEY = keyboard.Key.f9

print("Loading Whisper model (first run downloads ~140MB base.en)...")
model = WhisperModel("base.en", device="cpu", compute_type="int8")
print("Ready! Press F9 to start/stop dictation. Ctrl+C to quit.")

recording = False
audio_chunks = []
stream = None
kb = keyboard.Controller()


def audio_callback(indata, frames, time_info, status):
    if recording:
        # TODO 1: append a copy of indata[:, 0] to audio_chunks
        audio_chunks.append(indata[:, 0].copy())


def paste_text(text: str):
    old_clipboard = pyperclip.paste()
    pyperclip.copy(text)
    time.sleep(0.05)
    with kb.pressed(keyboard.Key.ctrl_l):
        kb.press("v")
        kb.release("v")
    time.sleep(0.3)
    # TODO 2: restore old_clipboard back to the clipboard
    pyperclip.copy(old_clipboard)


def toggle_recording():
    global recording, audio_chunks, stream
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
        print("🎙️ Listening... (press F9 to stop)")
    else:
        recording = False
        stream.stop()
        stream.close()
        if not audio_chunks:
            print("No audio captured.")
            return

        print("🧠 Transcribing...")
        audio = np.concatenate(audio_chunks)
        segments, _ = model.transcribe(audio, vad_filter=True)
        # TODO 3: join each seg.text from segments with a space, .strip() it,
        #         print it, and if non-empty call paste_text(text)
        text = " ".join(seg.text for seg in segments).strip()
        print(f"📝 {text}")
        if text:
            paste_text(text)


def on_press(key):
    if key == HOTKEY:
        toggle_recording()


with keyboard.Listener(on_press=on_press) as listener:
    listener.join()