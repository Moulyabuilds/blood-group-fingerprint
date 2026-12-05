"""Tests for the scanner bridge frame parser and the upload to the live web app."""
import os
import struct
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE, os.path.join(ROOT, "scanner")]

import bridge  # noqa: E402
import dummy_model  # noqa: E402
from app import create_app  # noqa: E402


def make_frame(w, h, gray):
    return b"FPIMG" + struct.pack(">HH", w, h) + gray + bytes([sum(gray) & 0xFF])


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.gray = bytes((i * 7) % 256 for i in range(256 * 288))

    def test_text_then_frame_in_small_chunks(self):
        stream = b"#SENSOR_OK\n#WAIT_FINGER\n#SENDING_IMAGE\n" + make_frame(256, 288, self.gray) + b"\n#DONE\n"
        p, events = bridge.FrameParser(), []
        for i in range(0, len(stream), 37):          # awkward chunk size on purpose
            events += p.feed(stream[i:i + 37])
        kinds = [e[0] for e in events]
        self.assertEqual(kinds, ["log", "log", "log", "image", "log"])
        _, w, h, data = events[3]
        self.assertEqual((w, h, data), (256, 288, self.gray))

    def test_payload_containing_newlines_and_magic_bytes(self):
        gray = (b"\n" * 100 + b"FPIMG" + bytes(range(256))) * 3
        gray = gray[: 30 * 40].ljust(30 * 40, b"\n")
        events = bridge.FrameParser().feed(make_frame(30, 40, gray))
        self.assertEqual(events[0][0], "image")
        self.assertEqual(events[0][3], gray)

    def test_corrupt_checksum(self):
        frame = bytearray(make_frame(20, 20, bytes(400)))
        frame[20] ^= 0xFF
        self.assertEqual(bridge.FrameParser().feed(bytes(frame))[0][0], "error")

    def test_bad_header_size(self):
        ev = bridge.FrameParser().feed(b"FPIMG" + struct.pack(">HH", 0, 0))
        self.assertEqual(ev[0][0], "error")

    def test_garbage_before_frame(self):
        ev = bridge.FrameParser().feed(b"\x00\x01\x02" + make_frame(8, 8, bytes(64)))
        self.assertEqual([e[0] for e in ev], ["image"])


class EndToEnd(unittest.TestCase):
    def test_bridge_posts_to_running_app(self):
        from werkzeug.serving import make_server
        with tempfile.TemporaryDirectory() as tmp:
            model, classes = os.path.join(tmp, "m.onnx"), os.path.join(tmp, "c.json")
            dummy_model.build(model)
            dummy_model.build_classes(classes)
            app = create_app({"MODEL_PATH": model, "CLASSES_PATH": classes,
                              "DB_PATH": os.path.join(tmp, "h.db")})
            server = make_server("127.0.0.1", 0, app)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                gray = bytes((x * y) % 256 for y in range(288) for x in range(256))
                events = bridge.FrameParser().feed(make_frame(256, 288, gray))
                _, w, h, data = events[0]
                result = bridge.post_image(url, bridge.to_png(w, h, data))
                self.assertIn(result["predicted"], dummy_model.CLASSES)
                self.assertEqual(result["source"], "scanner")
            finally:
                server.shutdown()


if __name__ == "__main__":
    unittest.main()
