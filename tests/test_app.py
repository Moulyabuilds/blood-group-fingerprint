"""Run from the project folder:  python -m unittest discover -s tests -v
Uses a tiny fake model, so it works without blood_resnet.onnx."""
import io
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE, os.path.join(ROOT, "scanner")]

from PIL import Image  # noqa: E402

import dummy_model  # noqa: E402
from app import create_app  # noqa: E402


def png_bytes(color=128, size=(96, 103), mode="L"):
    out = io.BytesIO()
    Image.new(mode, size, color).save(out, format="PNG")
    return out.getvalue()


class AppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        model = os.path.join(self.tmp.name, "m.onnx")
        classes = os.path.join(self.tmp.name, "c.json")
        dummy_model.build(model)
        dummy_model.build_classes(classes)
        self.app = create_app({
            "MODEL_PATH": model, "CLASSES_PATH": classes,
            "DB_PATH": os.path.join(self.tmp.name, "h.db"), "TESTING": True,
        })
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def upload(self, data=None, consent="yes", **extra):
        form = {"image": (io.BytesIO(data if data is not None else png_bytes()), "f.png"),
                "source": "upload"}
        if consent:
            form["consent"] = consent
        form.update(extra)
        return self.client.post("/api/predict", data=form, content_type="multipart/form-data")

    def test_home_and_health(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        body = self.client.get("/health").get_json()
        self.assertEqual(body["classes"], dummy_model.CLASSES)

    def test_predict_ok(self):
        res = self.upload()
        self.assertEqual(res.status_code, 200)
        j = res.get_json()
        self.assertIn(j["predicted"], dummy_model.CLASSES)
        self.assertEqual(len(j["top3"]), 3)
        self.assertEqual(j["predicted"], j["top3"][0]["label"])
        self.assertLessEqual(j["top3"][0]["probability"], 100)
        self.assertGreaterEqual(j["top3"][0]["probability"], j["top3"][1]["probability"])

    def test_consent_required(self):
        self.assertEqual(self.upload(consent=None).status_code, 400)

    def test_bad_file_rejected(self):
        res = self.upload(data=b"this is not an image")
        self.assertEqual(res.status_code, 400)
        self.assertIn("error", res.get_json())

    def test_empty_and_missing_file(self):
        self.assertEqual(self.upload(data=b"").status_code, 400)
        res = self.client.post("/api/predict", data={"source": "upload", "consent": "yes"})
        self.assertEqual(res.status_code, 400)

    def test_too_large(self):
        self.assertEqual(self.upload(data=b"0" * (5 * 1024 * 1024 + 10)).status_code, 413)

    def test_rgb_and_odd_sizes(self):
        self.assertEqual(self.upload(data=png_bytes((10, 200, 30), (300, 50), "RGB")).status_code, 200)
        self.assertEqual(self.upload(data=png_bytes(0, (5, 5))).status_code, 200)

    def test_history_latest_clear(self):
        self.upload()
        self.upload()
        hist = self.client.get("/api/history").get_json()
        self.assertEqual(len(hist), 2)
        self.assertGreater(hist[0]["id"], hist[1]["id"])
        self.assertEqual(self.client.get("/api/latest?source=scanner").get_json(), {})
        self.client.post("/api/history/clear")
        self.assertEqual(self.client.get("/api/history").get_json(), [])

    def test_scanner_local_allowed_and_flagged_in_latest(self):
        res = self.client.post("/api/predict", data={
            "image": (io.BytesIO(png_bytes()), "s.png"), "source": "scanner"},
            content_type="multipart/form-data")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(self.client.get("/api/latest?source=scanner").get_json()["source"], "scanner")

    def test_scanner_remote_needs_token(self):
        def post(headers=None):
            return self.client.post("/api/predict", data={
                "image": (io.BytesIO(png_bytes()), "s.png"), "source": "scanner"},
                content_type="multipart/form-data", headers=headers or {},
                environ_overrides={"REMOTE_ADDR": "192.168.1.50"})
        self.assertEqual(post().status_code, 403)
        self.app.config["SCAN_TOKEN"] = "secret"
        self.assertEqual(post().status_code, 403)
        self.assertEqual(post({"X-Scan-Token": "wrong"}).status_code, 403)
        self.assertEqual(post({"X-Scan-Token": "secret"}).status_code, 200)

    def test_low_confidence_flag(self):
        self.app.config["LOW_CONF"] = 101
        self.assertTrue(self.upload().get_json()["low_confidence"])
        self.app.config["LOW_CONF"] = 0
        self.assertFalse(self.upload().get_json()["low_confidence"])

    def test_bad_source(self):
        self.assertEqual(self.upload(source="x").status_code, 400)


if __name__ == "__main__":
    unittest.main()
