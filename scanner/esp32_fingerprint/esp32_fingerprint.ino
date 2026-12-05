/*
  ESP32 + R307 / AS608 fingerprint module -> raw image over USB serial

  Wiring (match the LABELS on your module, wire colours differ between sellers):
    Sensor TX  -> ESP32 GPIO16 (RX2)
    Sensor RX  -> ESP32 GPIO17 (TX2)
    Sensor GND -> ESP32 GND
    Sensor VCC -> check your module's datasheet:
                    R307 : 3.6-6 V  -> ESP32 "VIN"/5V pin
                    AS608: 3.3 V    -> ESP32 3V3 pin
  Sensor UART is 57600 baud by default.

  Protocol with the PC (USB serial, 115200 baud):
    PC sends 'C'  -> ESP32 waits for a finger, captures, and replies with
        text lines starting with '#'  (status messages)
        'FPIMG' + width(2) + height(2) + width*height gray bytes + checksum(1)
    PC sends 'V'  -> ESP32 checks the sensor and prints #SENSOR_OK or #SENSOR_NOT_FOUND

  The ESP32 only captures and forwards. Prediction runs in the web app on the PC.
*/
#include <Arduino.h>

#define SENSOR_RX 16
#define SENSOR_TX 17
#define SENSOR_BAUD 57600
#define PC_BAUD 115200
#define FINGER_WAIT_MS 15000

static const uint16_t IMG_W = 256;
static const uint16_t IMG_H = 288;
static const uint32_t PACKED_SIZE = (uint32_t)IMG_W * IMG_H / 2;   // two 4-bit pixels per byte = 36864

static uint8_t packedImg[PACKED_SIZE];
static uint8_t pktBuf[300];

enum { PID_CMD = 0x01, PID_DATA = 0x02, PID_ACK = 0x07, PID_END = 0x08 };

// ---------- low level sensor protocol ----------
static void sendPacket(uint8_t pid, const uint8_t *payload, uint16_t n) {
  uint16_t len = n + 2;
  uint16_t sum = pid + (len >> 8) + (len & 0xFF);
  Serial2.write((uint8_t)0xEF);
  Serial2.write((uint8_t)0x01);
  for (int i = 0; i < 4; i++) Serial2.write((uint8_t)0xFF);     // default address
  Serial2.write(pid);
  Serial2.write((uint8_t)(len >> 8));
  Serial2.write((uint8_t)(len & 0xFF));
  for (uint16_t i = 0; i < n; i++) {
    Serial2.write(payload[i]);
    sum += payload[i];
  }
  Serial2.write((uint8_t)(sum >> 8));
  Serial2.write((uint8_t)(sum & 0xFF));
}

static bool readByte(uint8_t &b, uint32_t timeoutMs) {
  uint32_t t = millis();
  while (!Serial2.available()) {
    if (millis() - t > timeoutMs) return false;
    delay(0);
  }
  b = (uint8_t)Serial2.read();
  return true;
}

// Reads one packet. Payload is left in pktBuf. Returns false on timeout/bad checksum.
static bool readPacket(uint8_t &pid, uint16_t &payloadLen, uint32_t timeoutMs) {
  uint8_t b, prev = 0;
  for (;;) {                                     // find 0xEF 0x01 header
    if (!readByte(b, timeoutMs)) return false;
    if (prev == 0xEF && b == 0x01) break;
    prev = b;
  }
  uint8_t hdr[7];                                // address(4) pid(1) length(2)
  for (int i = 0; i < 7; i++)
    if (!readByte(hdr[i], 1000)) return false;
  pid = hdr[4];
  uint16_t len = ((uint16_t)hdr[5] << 8) | hdr[6];
  if (len < 2 || (uint16_t)(len - 2) > sizeof(pktBuf)) return false;
  payloadLen = len - 2;
  uint16_t sum = pid + hdr[5] + hdr[6];
  for (uint16_t i = 0; i < payloadLen; i++) {
    if (!readByte(pktBuf[i], 1000)) return false;
    sum += pktBuf[i];
  }
  uint8_t c1, c2;
  if (!readByte(c1, 1000) || !readByte(c2, 1000)) return false;
  return (uint16_t)((c1 << 8) | c2) == sum;
}

// Sends a command and returns the confirmation code (0x00 = OK), or 0xFF on a communication error.
static uint8_t command(uint8_t code, const uint8_t *params = nullptr, uint8_t n = 0) {
  while (Serial2.available()) Serial2.read();
  uint8_t payload[8];
  payload[0] = code;
  for (uint8_t i = 0; i < n && i < 7; i++) payload[1 + i] = params[i];
  sendPacket(PID_CMD, payload, n + 1);
  uint8_t pid;
  uint16_t len;
  if (!readPacket(pid, len, 2000) || pid != PID_ACK || len < 1) return 0xFF;
  return pktBuf[0];
}

static bool sensorOk() {
  const uint8_t pwd[4] = {0, 0, 0, 0};
  return command(0x13, pwd, 4) == 0x00;          // VfyPwd
}

// ---------- capture ----------
static void captureAndSend() {
  Serial.println("#WAIT_FINGER");
  uint32_t t0 = millis();
  uint8_t c = 0xFF;
  while (millis() - t0 < FINGER_WAIT_MS) {
    c = command(0x01);                           // GenImg: take a picture
    if (c == 0x00) break;
    delay(100);
  }
  if (c != 0x00) {
    Serial.println(c == 0xFF ? "#ERROR_SENSOR_NOT_RESPONDING" : "#TIMEOUT_NO_FINGER");
    return;
  }
  Serial.println("#FINGER_OK_DOWNLOADING");

  if (command(0x0A) != 0x00) {                   // UpImage
    Serial.println("#ERROR_UPIMAGE_REFUSED");
    return;
  }
  uint32_t got = 0;
  for (;;) {
    uint8_t pid;
    uint16_t n;
    if (!readPacket(pid, n, 3000)) { Serial.println("#ERROR_IMAGE_TRANSFER"); return; }
    if (pid != PID_DATA && pid != PID_END) { Serial.println("#ERROR_UNEXPECTED_PACKET"); return; }
    if (got + n > PACKED_SIZE) { Serial.println("#ERROR_IMAGE_TOO_LARGE"); return; }
    memcpy(packedImg + got, pktBuf, n);
    got += n;
    if (pid == PID_END) break;
  }
  if (got != PACKED_SIZE) { Serial.println("#ERROR_IMAGE_INCOMPLETE"); return; }

  Serial.println("#SENDING_IMAGE");
  Serial.write((const uint8_t *)"FPIMG", 5);
  Serial.write((uint8_t)(IMG_W >> 8));
  Serial.write((uint8_t)(IMG_W & 0xFF));
  Serial.write((uint8_t)(IMG_H >> 8));
  Serial.write((uint8_t)(IMG_H & 0xFF));
  uint8_t out[512];
  uint8_t checksum = 0;
  for (uint32_t base = 0; base < PACKED_SIZE; base += 256) {
    uint16_t k = 0;
    for (uint32_t i = base; i < base + 256 && i < PACKED_SIZE; i++) {
      uint8_t hi = (packedImg[i] >> 4) * 17;     // 4-bit (0-15) -> 8-bit (0-255)
      uint8_t lo = (packedImg[i] & 0x0F) * 17;
      out[k++] = hi;
      out[k++] = lo;
      checksum += hi + lo;
    }
    Serial.write(out, k);
  }
  Serial.write(checksum);
  Serial.println();
  Serial.println("#DONE");
}

void setup() {
  Serial.begin(PC_BAUD);
  Serial2.setRxBufferSize(1024);
  Serial2.begin(SENSOR_BAUD, SERIAL_8N1, SENSOR_RX, SENSOR_TX);
  delay(500);
  Serial.println(sensorOk() ? "#SENSOR_OK" : "#SENSOR_NOT_FOUND");
}

void loop() {
  if (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == 'C') captureAndSend();
    else if (ch == 'V') Serial.println(sensorOk() ? "#SENSOR_OK" : "#SENSOR_NOT_FOUND");
  }
}
