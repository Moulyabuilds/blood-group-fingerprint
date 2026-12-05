# Blood Group Detection using Fingerprint

ECE mini project, Rajeev Institute of Technology, Hassan (VTU).
Team: Meghana M R, Monika M J, Moulya M M, Nirmitha S C. Guide: Mrs. Ambika K.

A deep-learning model (ResNet50V2, transfer learning) classifies a fingerprint image into one of 8 blood
groups. A Flask website lets you upload an image or read live from a fingerprint scanner (ESP32 + R307/AS608).

> **Experimental academic project. Not a medical test.** The scientific link between fingerprints and
> blood group is not established, and a random train/test split can let prints from the same person appear
> on both sides, which can make accuracy look better than it is.

## Results

| Model | Test accuracy |
|---|---|
| Custom CNN | 69.8% |
| ResNet50V2 (ImageNet transfer learning) | **85.2%** |

Dataset: 6000 BMP fingerprint images, 8 classes, stratified 70/15/15 split (900 test images).
Screenshots are in `results/`.

## How it works

```
Training (Google Colab, TensorFlow)  ->  blood_resnet.onnx  ->  Flask app (VS Code, ONNX Runtime)
                                                                     ^
Fingerprint scanner (R307/AS608) -> ESP32 -> USB -> scanner/bridge.py ┘
```

The app runs the model with ONNX Runtime, so TensorFlow is **not** needed on the laptop.
Preprocessing is identical to training: RGB -> 128x128 -> grayscale (0-255).

## Project layout

```
app.py                  web app + API
predictor.py            model loading and preprocessing
templates/, static/     website
scanner/bridge.py       reads the ESP32 over USB and sends the image to the app
scanner/esp32_fingerprint/esp32_fingerprint.ino   ESP32 firmware
train.py, train_resnet.py   training scripts (run in Colab)
tests/                  automated tests (use a fake model)
```

## Run the website

1. Put `blood_resnet.onnx` and `class_names.json` next to `app.py`
   (the model is in the GitHub Release; it is not stored in Git).
2. Install and start:
   ```
   python -m pip install -r requirements.txt
   python app.py
   ```
3. Open http://127.0.0.1:5000

Upload an image, tick the consent box, press **Predict**. Results below 60% confidence are flagged as
unreliable (change with the `LOW_CONF` environment variable). Only results are saved in `history.db`;
fingerprint images are never stored.

## Connect the fingerprint scanner

### Parts
ESP32 DevKit, R307 or AS608 optical fingerprint module, jumper wires, USB cable.

### Wiring
Match the **labels printed on your module** (wire colours vary).

| Sensor | ESP32 |
|---|---|
| TX | GPIO16 (RX2) |
| RX | GPIO17 (TX2) |
| GND | GND |
| VCC | R307 (3.6-6 V): VIN/5V pin. AS608 (3.3 V): 3V3 pin. **Check your module's datasheet.** |

### Steps
1. Arduino IDE: add ESP32 board support, select your board and port, open
   `scanner/esp32_fingerprint/esp32_fingerprint.ino`, click Upload.
   Serial Monitor at 115200 should show `#SENSOR_OK`. If it shows `#SENSOR_NOT_FOUND`, swap the TX/RX wires and
   recheck power. Close the Serial Monitor afterwards (it blocks the port).
2. Start the web app (`python app.py`).
3. In a second terminal:
   ```
   python -m pip install -r requirements-scanner.txt
   python scanner/bridge.py --port COM5
   ```
   (find the port in Device Manager -> Ports; on Linux/Mac it looks like `/dev/ttyUSB0`.)
4. Press Enter, place a finger on the sensor. The result appears in the terminal and on the website under
   **Live scanner result**.

Options: `--invert` (flip brightness if scanner images are dark-on-light vs the dataset), `--save scans`
(keep captured images, off by default), `--url`, `--token`.

### Scanner accuracy warning
The model was trained on the dataset's images, not on this scanner. Images from a different sensor look
different (size, contrast, ridge thickness), so accuracy on live scans can be noticeably lower than 85%.
Try with and without `--invert`, and report the live-scan results honestly in your report.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/predict` | form fields: `image` (file), `source` (`upload` or `scanner`), `consent=yes` for uploads |
| `GET /api/history?limit=20` | recent results |
| `GET /api/latest?source=scanner` | most recent scanner result |
| `POST /api/history/clear` | delete saved results |
| `GET /health` | status and class list |

Scanner posts from another computer need `SCAN_TOKEN` set on the app and the same token passed to the bridge.

## Tests
```
python -m unittest discover -s tests -v
```
Uses a tiny fake model, so it works without the real one.

## Privacy
Fingerprints are biometric data. Only use images with the owner's permission, never upload them to public
places (this repo ignores `dataset/` and model files on purpose), and delete history with **Clear history**.

## Retraining
Run `train_resnet.py` in Colab (GPU), download `blood_resnet.keras` and `class_names.json`, then convert to
ONNX with `tf2onnx` (build an inference-only copy without the augmentation layers first).
