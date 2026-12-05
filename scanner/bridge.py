"""Receives fingerprint images from the ESP32 over USB and sends them to the web app.

Usage (Windows example):
    python bridge.py --port COM5

Press Enter to scan; put your finger on the sensor when prompted.
The image is sent to the app and shown on the website under "Live scanner result".
Images are NOT saved unless you pass --save FOLDER.
"""
import argparse
import io
import json
import os
import struct
import time
import urllib.error
import urllib.request
import uuid

from PIL import Image

MAGIC = b"FPIMG"
HEADER_LEN = len(MAGIC) + 4          # magic + width(2) + height(2)
MAX_PIXELS = 1_000_000


class FrameParser:
    """Splits the ESP32 serial stream into log lines and image frames.

    Stream format:  text lines starting with '#'  and binary frames:
        'FPIMG' | width (2 bytes, big endian) | height (2) | width*height gray bytes | checksum (sum of gray bytes mod 256)
    feed() returns a list of events:
        ("log", text) | ("image", width, height, bytes) | ("error", message)
    """

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data: bytes):
        self.buf += data
        events = []
        buf = self.buf
        while True:
            idx = buf.find(MAGIC)
            nl = buf.find(b"\n")
            if nl != -1 and (idx == -1 or nl < idx):
                line = bytes(buf[:nl]).decode("utf-8", "replace").strip()
                del buf[: nl + 1]
                if line:
                    events.append(("log", line))
                continue
            if idx == -1:
                break
            if idx > 0:                      # junk before a frame header
                del buf[:idx]
                continue
            if len(buf) < HEADER_LEN:
                break
            width, height = struct.unpack(">HH", bytes(buf[5:9]))
            size = width * height
            if width == 0 or height == 0 or size > MAX_PIXELS:
                events.append(("error", "Bad image size in frame header."))
                del buf[: len(MAGIC)]
                continue
            total = HEADER_LEN + size + 1
            if len(buf) < total:
                break
            payload = bytes(buf[HEADER_LEN : HEADER_LEN + size])
            checksum = buf[HEADER_LEN + size]
            del buf[:total]
            if sum(payload) & 0xFF != checksum:
                events.append(("error", "Checksum mismatch: image was corrupted in transfer."))
            else:
                events.append(("image", width, height, payload))
        return events


def to_png(width: int, height: int, gray: bytes) -> bytes:
    out = io.BytesIO()
    Image.frombytes("L", (width, height), gray).save(out, format="PNG")
    return out.getvalue()


def post_image(url: str, png: bytes, token: str = "", invert: bool = False, timeout: float = 30):
    """POST the PNG to /api/predict using only the standard library."""
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in (("source", "scanner"), ("invert", "1" if invert else "0")):
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="scan.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode()
        + png
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if token:
        headers["X-Scan-Token"] = token
    req = urllib.request.Request(url.rstrip("/") + "/api/predict", data=b"".join(parts), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        try:
            return json.loads(exc.read())
        except Exception:
            return {"error": f"Server returned HTTP {exc.code}"}


def handle_events(events, args):
    """Returns True once an image was received and sent."""
    done = False
    for ev in events:
        if ev[0] == "log":
            print("  [sensor]", ev[1].lstrip("# "))
        elif ev[0] == "error":
            print("  [error]", ev[1])
            done = True
        else:
            _, w, h, gray = ev
            png = to_png(w, h, gray)
            if args.save:
                os.makedirs(args.save, exist_ok=True)
                path = os.path.join(args.save, time.strftime("scan_%Y%m%d_%H%M%S.png"))
                with open(path, "wb") as f:
                    f.write(png)
                print("  saved", path)
            result = post_image(args.url, png, args.token, args.invert)
            if "error" in result:
                print("  [server error]", result["error"])
            else:
                top = ", ".join(f"{t['label']} {t['probability']}%" for t in result["top3"])
                print(f"  RESULT: {result['predicted']} ({result['confidence']}%)   [{top}]")
                if result["low_confidence"]:
                    print("  Warning: low confidence, do not rely on this result.")
            done = True
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="serial port of the ESP32, e.g. COM5 or /dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--url", default="http://127.0.0.1:5000", help="address of the web app")
    ap.add_argument("--token", default=os.environ.get("SCAN_TOKEN", ""), help="scanner token (if the app uses SCAN_TOKEN)")
    ap.add_argument("--invert", action="store_true", help="invert image brightness before prediction")
    ap.add_argument("--save", metavar="FOLDER", help="also save each captured image here (off by default)")
    ap.add_argument("--timeout", type=float, default=40, help="seconds to wait for a capture")
    args = ap.parse_args()

    import serial  # pip install pyserial

    ser = serial.Serial(args.port, args.baud, timeout=0.1)
    parser = FrameParser()
    print(f"Connected to {args.port}. Waiting for the ESP32 to start...")
    time.sleep(2.5)                       # the ESP32 resets when the port opens
    handle_events(parser.feed(ser.read(4096)), args)

    while True:
        answer = input("\nPress Enter to scan a finger (q to quit): ").strip().lower()
        if answer == "q":
            break
        ser.reset_input_buffer()
        parser = FrameParser()
        ser.write(b"C")
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            if handle_events(parser.feed(ser.read(4096)), args):
                break
        else:
            print("  Timed out waiting for the sensor.")
    ser.close()


if __name__ == "__main__":
    main()
