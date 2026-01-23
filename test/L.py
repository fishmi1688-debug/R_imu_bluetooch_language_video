import json
import os
import queue
import threading
import time

import cv2
import numpy as np
import sounddevice as sd
from vosk import Model, KaldiRecognizer
try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

MODEL_PATH = "model/vosk-model-small-cn-0.22"
model = Model(MODEL_PATH)

INPUT_DEVICE_HINT = "hw:1,7"
INPUT_DEVICE_INDEX = 5
FONT_PATHS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/arphic/ukai.ttc",
]
FONT_PATH = None
FONT_CACHE = {}

def find_input_device(hint, index=None):
    if index is not None:
        return index
    devices = sd.query_devices()
    if hint:
        for idx, dev in enumerate(devices):
            if dev["max_input_channels"] > 0 and hint in dev["name"]:
                return idx
    default_input = sd.default.device[0]
    if default_input is not None and default_input >= 0:
        return default_input
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            return idx
    raise RuntimeError("No input device found")

input_device = find_input_device(INPUT_DEVICE_HINT, INPUT_DEVICE_INDEX)
device_info = sd.query_devices(input_device, kind="input")
samplerate = int(device_info["default_samplerate"])
rec = KaldiRecognizer(model, samplerate)
result_queue = queue.Queue()
last_sent = ""
state_lock = threading.Lock()
latest_partial = ""
latest_level = 0
last_command = ""
last_command_ts = 0.0
DISPLAY_HOLD_SECONDS = 2.0

print(f"Input device: {input_device} {device_info['name']} @ {samplerate}Hz")
if PIL_AVAILABLE:
    for path in FONT_PATHS:
        if os.path.exists(path):
            FONT_PATH = path
            break
    if FONT_PATH:
        print(f"Using font: {FONT_PATH}")
    else:
        print("No CJK font found. Chinese text may show as ???")
else:
    print("Pillow not installed. Chinese text may show as ???")

def handle_text(text):
    global last_sent
    text_nospace = text.replace(" ", "")
    if text_nospace == "助力增加":
        value = "1"
    elif text_nospace == "助力减小":
        value = "2"
    else:
        return False
    if value != last_sent:
        result_queue.put(value)
        last_sent = value
    return True

def callback(indata, frames, time, status):
    global latest_level, latest_partial
    data = bytes(indata)
    samples = np.frombuffer(data, dtype=np.int16)
    level = int(np.max(np.abs(samples))) if samples.size else 0
    with state_lock:
        latest_level = level
    if rec.AcceptWaveform(data):
        res = json.loads(rec.Result())
        text = res.get("text", "")
        matched = handle_text(text)
        if matched:
            with state_lock:
                latest_partial = ""
        elif text:
            with state_lock:
                latest_partial = text
    else:
        res = json.loads(rec.PartialResult())
        partial = res.get("partial", "")
        matched = handle_text(partial)
        if matched:
            with state_lock:
                latest_partial = ""
        elif partial:
            with state_lock:
                latest_partial = partial

def get_font(size):
    if size not in FONT_CACHE:
        FONT_CACHE[size] = ImageFont.truetype(FONT_PATH, size=size)
    return FONT_CACHE[size]

def render(text, subtext="", width=640, height=480):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    if PIL_AVAILABLE and FONT_PATH:
        img = Image.new("RGB", (width, height), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        if len(text) <= 2:
            font_size = 200
        else:
            font_size = 64
        font = get_font(font_size)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        x = max(0, (width - tw) // 2)
        y = max(0, (height - th) // 2)
        draw.text((x, y), text, font=font, fill=(0, 255, 0))
        if subtext:
            small_font = get_font(28)
            draw.text((10, height - 40), subtext, font=small_font, fill=(200, 200, 200))
        image = np.array(img)[:, :, ::-1]
        return image
    font = cv2.FONT_HERSHEY_SIMPLEX
    if len(text) <= 2:
        font_scale = 6.0
        thickness = 12
    else:
        font_scale = 2.0
        thickness = 4
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = max(0, (width - tw) // 2)
    y = max(th + 10, (height + th) // 2)
    cv2.putText(image, text, (x, y), font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA)
    if subtext:
        cv2.putText(image, subtext, (10, height - 20), font, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
    return image

with sd.RawInputStream(device=input_device, samplerate=samplerate, blocksize=8000, dtype="int16",
                       channels=1, callback=callback):
    print("listening... press q to quit")
    display_text = "Listening"
    while True:
        try:
            while True:
                last_command = result_queue.get_nowait()
                last_command_ts = time.time()
        except queue.Empty:
            pass
        with state_lock:
            partial = latest_partial
            level = latest_level
        now = time.time()
        if last_command and (now - last_command_ts) <= DISPLAY_HOLD_SECONDS:
            display_text = last_command
        elif partial:
            display_text = partial
        else:
            display_text = "Listening"
        cv2.imshow("Command", render(display_text, subtext=f"Mic level: {level}"))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cv2.destroyAllWindows()
