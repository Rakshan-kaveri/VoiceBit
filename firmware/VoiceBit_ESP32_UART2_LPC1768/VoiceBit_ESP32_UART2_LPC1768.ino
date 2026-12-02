/*
 * VoiceBit ESP32 - INMP441 + Edge Impulse voice commands (v2, refined)
 * Commands: go / backward / left / right / stop
 *
 * What's new in v2
 *  - Per-command settings: threshold, score boost, confirmation slices
 *  - "backward" boost + hint lock: stops backward being misread as right/left
 *  - "stop" is fast and safety-first: 1 slice, ignores cooldown and hint lock
 *  - Label -> command mapping done once at start (warns if a label is missing)
 *  - Noise handling: DC removal, startup noise calibration, adaptive floor,
 *    noise gate over the full 1 s window, confidence thresholds
 *  - Latching: last recognised command stays ON until a NEW command is heard
 *
 * Library: ES_inferencing (Edge Impulse zip)
 * Board  : ESP32 Dev Module (if too big: Tools > Partition Scheme > Huge APP)
 * Serial : 115200
 *
 * INMP441 -> ESP32:  VDD-3V3, GND-GND, SCK-22, WS-21, SD-19, L/R-GND
 * Outputs (active HIGH, LED + resistor to GND):
 *   go=4, backward=15, left=2, right=18, stop=23
 */

#include <ES_inferencing.h>
#include "driver/i2s.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <string.h>
#include <math.h>
#include <ctype.h>

// ======================= USER SETTINGS =======================
#define I2S_PORT          I2S_NUM_0
#define PIN_I2S_BCLK      22
#define PIN_I2S_WS        21
#define PIN_I2S_SD        19

// UART2 link to LPC1768: ESP32 TX GPIO17 -> LPC P0.16/RXD1
#define PIN_UART2_TX      17
#define PIN_UART2_RX      16  // unused for one-way ESP32 -> LPC communication
#define LPC_BAUD          9600

#define MIC_GAIN          4.0f    // raise (6..8) if rms stays far below gate while you speak
#define MIN_ABS_RMS       100.0f  // minimum loudness for speech (raise in noisy rooms)
#define GATE_RATIO        3.0f    // speech must be this many times louder than noise floor
#define COOLDOWN_MS       600     // min time between two command changes (stop ignores this)
#define CAL_SLICES        12      // startup calibration (12 x 250 ms = 3 s, stay quiet)

#define BACK_HINT_SCORE   0.35f   // raw backward score that counts as a "hint"
#define BACK_HINT_LOCK_MS 900     // other commands (except stop) blocked this long after a hint

#define DEBUG_PRINT       1       // 1 = status line every slice, 0 = events only

struct Command {
  const char* label;      // must match Edge Impulse label exactly
  int         pin;        // LED / output pin
  float       threshold;  // min (boosted) score to accept
  float       boost;      // score multiplier (>1 favours this word)
  int         confirm;    // consecutive 250 ms slices required
};

Command commands[] = {
  //  label      pin  thr    boost confirm
  {"go",         4,  0.75f, 1.00f, 2},
  {"backward",  15,  0.60f, 1.25f, 2},   // weak class: lower thr + boost
  {"left",       2,  0.75f, 1.00f, 2},
  {"right",     18,  0.80f, 1.00f, 3},   // stricter: often confused with backward
  {"stop",      23,  0.70f, 1.00f, 1},   // fast and safety-first
};
// =============================================================

#define NUM_CMDS   (sizeof(commands) / sizeof(commands[0]))
#define SLICE_LEN  EI_CLASSIFIER_SLICE_SIZE
#define I2S_READ_SAMPLES 256

// ---------- audio buffers (double buffered) ----------
static int16_t sampleBuf[2][SLICE_LEN];
static volatile uint8_t  writeBuf   = 0;
static volatile uint8_t  readyIdx   = 0;
static volatile bool     sliceReady = false;
static volatile uint32_t overruns   = 0;
static int16_t* gInfer = nullptr;

// ---------- state ----------
static int      currentCmd    = -1;     // latched command (-1 = none yet)
static int      lastCand      = -1;
static int      streak        = 0;
static uint32_t lastChangeMs  = 0;
static uint32_t lastBackHintMs = 0;
static uint32_t sliceCount    = 0;
static int      cmdOfLabel[EI_CLASSIFIER_LABEL_COUNT];  // label index -> command index (-1 none)
static int      backwardCmd   = -1;
static int      stopCmd       = -1;

static float noiseFloor = 20.0f;
static float calRms[CAL_SLICES];
static float rmsHist[EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW];
static int   histIdx = 0;

// ---------- helpers ----------
static int get_audio_data(size_t offset, size_t length, float* out_ptr) {
  numpy::int16_to_float(&gInfer[offset], out_ptr, length);
  return 0;
}

static void allOutputsOff() {
  for (size_t i = 0; i < NUM_CMDS; i++) digitalWrite(commands[i].pin, LOW);
}

static void applyCommand(int idx) {
  allOutputsOff();
  digitalWrite(commands[idx].pin, HIGH);
  currentCmd   = idx;
  lastChangeMs = millis();
  Serial.printf(">>> COMMAND: %s  (GPIO %d ON, latched)\n", commands[idx].label, commands[idx].pin);
  // Send the recognised command's first letter to the LPC1768 LCD.
  Serial2.write((uint8_t)toupper((unsigned char)commands[idx].label[0]));
}

static void buildLabelMap() {
  for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    cmdOfLabel[i] = -1;
    const char* lab = ei_classifier_inferencing_categories[i];
    for (size_t c = 0; c < NUM_CMDS; c++) {
      if (strcmp(lab, commands[c].label) == 0) { cmdOfLabel[i] = (int)c; break; }
    }
  }
  for (size_t c = 0; c < NUM_CMDS; c++) {
    bool found = false;
    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) if (cmdOfLabel[i] == (int)c) found = true;
    if (!found) Serial.printf("WARNING: label '%s' not found in model!\n", commands[c].label);
    if (strcmp(commands[c].label, "backward") == 0) backwardCmd = (int)c;
    if (strcmp(commands[c].label, "stop") == 0)     stopCmd = (int)c;
  }
}

// ---------- I2S ----------
static bool i2sInit() {
  i2s_config_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.mode                = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
  cfg.sample_rate         = EI_CLASSIFIER_FREQUENCY;
  cfg.bits_per_sample     = I2S_BITS_PER_SAMPLE_32BIT;      // INMP441: 24-bit in 32-bit frame
  cfg.channel_format      = I2S_CHANNEL_FMT_ONLY_LEFT;      // L/R pin tied to GND
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.intr_alloc_flags    = ESP_INTR_FLAG_LEVEL1;
  cfg.dma_buf_count       = 8;
  cfg.dma_buf_len         = 256;
  cfg.use_apll            = false;
  cfg.tx_desc_auto_clear  = false;
  cfg.fixed_mclk          = 0;

  i2s_pin_config_t pins;
  memset(&pins, 0, sizeof(pins));
  pins.mck_io_num   = I2S_PIN_NO_CHANGE;
  pins.bck_io_num   = PIN_I2S_BCLK;
  pins.ws_io_num    = PIN_I2S_WS;
  pins.data_out_num = I2S_PIN_NO_CHANGE;
  pins.data_in_num  = PIN_I2S_SD;

  if (i2s_driver_install(I2S_PORT, &cfg, 0, NULL) != ESP_OK) {
    Serial.println("ERR: i2s_driver_install failed");
    return false;
  }
  if (i2s_set_pin(I2S_PORT, &pins) != ESP_OK) {
    Serial.println("ERR: i2s_set_pin failed");
    return false;
  }
  i2s_zero_dma_buffer(I2S_PORT);
  i2s_start(I2S_PORT);
  return true;
}

// ---------- capture task (core 0) ----------
static void captureTask(void* arg) {
  static int32_t raw[I2S_READ_SAMPLES];
  size_t idx = 0;
  float xPrev = 0.0f, yPrev = 0.0f;   // DC-blocker state
  const float R = 0.995f;

  for (;;) {
    size_t bytesRead = 0;
    esp_err_t e = i2s_read(I2S_PORT, raw, sizeof(raw), &bytesRead, pdMS_TO_TICKS(100));
    if (e != ESP_OK || bytesRead == 0) continue;

    size_t n = bytesRead / sizeof(int32_t);
    for (size_t i = 0; i < n; i++) {
      float x = (float)(raw[i] >> 8);        // 24-bit signed sample
      float y = x - xPrev + R * yPrev;       // remove DC offset
      xPrev = x;
      yPrev = y;

      float v = y * MIC_GAIN / 256.0f;       // 24 -> 16 bit scale, with gain
      if (v >  32767.0f) v =  32767.0f;
      if (v < -32768.0f) v = -32768.0f;

      sampleBuf[writeBuf][idx++] = (int16_t)v;

      if (idx >= SLICE_LEN) {
        idx = 0;
        if (sliceReady) {
          overruns++;                        // classifier too slow: drop slice
        } else {
          readyIdx   = writeBuf;
          writeBuf  ^= 1;
          sliceReady = true;
        }
      }
    }
  }
}

// ---------- setup ----------
void setup() {
  Serial.begin(115200);
  Serial2.begin(LPC_BAUD, SERIAL_8N1, PIN_UART2_RX, PIN_UART2_TX);
  delay(500);
  Serial.println("\n=== VoiceBit ESP32 Voice Command Controller v2 ===");

  for (size_t i = 0; i < NUM_CMDS; i++) pinMode(commands[i].pin, OUTPUT);
  allOutputsOff();

  // LED self-test (order = table order)
  for (size_t i = 0; i < NUM_CMDS; i++) {
    digitalWrite(commands[i].pin, HIGH);
    delay(150);
    digitalWrite(commands[i].pin, LOW);
  }

  buildLabelMap();
  run_classifier_init();

  if (!i2sInit()) {
    Serial.println("Mic init failed. Check wiring (BCLK22, WS21, SD19, L/R->GND, 3V3).");
    while (true) delay(1000);
  }

  xTaskCreatePinnedToCore(captureTask, "capture", 8192, NULL, 10, NULL, 0);

  for (int i = 0; i < EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW; i++) rmsHist[i] = 0;

  Serial.printf("Calibrating background noise for %.1f s - stay QUIET...\n",
                CAL_SLICES * 250.0f / 1000.0f);
}

// ---------- main loop (core 1) ----------
void loop() {
  // Resend the latched command every second so the LCD recovers after LPC reset.
  static uint32_t lastTx = 0;
  if (currentCmd >= 0 && millis() - lastTx >= 1000) {
    lastTx = millis();
    Serial2.write((uint8_t)toupper((unsigned char)commands[currentCmd].label[0]));
  }

  if (!sliceReady) {
    vTaskDelay(pdMS_TO_TICKS(2));
    return;
  }

  gInfer = sampleBuf[readyIdx];

  // loudness of this slice
  double acc = 0;
  for (size_t i = 0; i < SLICE_LEN; i++) {
    double s = gInfer[i];
    acc += s * s;
  }
  float rms = (float)sqrt(acc / SLICE_LEN);

  // run model on this slice
  signal_t signal;
  signal.total_length = SLICE_LEN;
  signal.get_data     = &get_audio_data;

  ei_impulse_result_t result = {0};
  EI_IMPULSE_ERROR err = run_classifier_continuous(&signal, &result, false);
  sliceReady = false;   // buffer free again

  if (err != EI_IMPULSE_OK) {
    Serial.printf("ERR: classifier failed (%d)\n", (int)err);
    return;
  }

  sliceCount++;

  // ---- startup calibration (classifier keeps running so its window fills) ----
  if (sliceCount <= CAL_SLICES) {
    calRms[sliceCount - 1] = rms;
    if (sliceCount == CAL_SLICES) {
      for (int i = 1; i < CAL_SLICES; i++) {          // sort -> median
        float key = calRms[i];
        int j = i - 1;
        while (j >= 0 && calRms[j] > key) { calRms[j + 1] = calRms[j]; j--; }
        calRms[j + 1] = key;
      }
      noiseFloor = calRms[CAL_SLICES / 2];
      if (noiseFloor < 5.0f) noiseFloor = 5.0f;
      for (int i = 0; i < EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW; i++) rmsHist[i] = noiseFloor;
      Serial.printf("Calibration done. Noise floor rms = %.1f, gate = %.1f\n",
                    noiseFloor, max(MIN_ABS_RMS, noiseFloor * GATE_RATIO));
      Serial.println("Ready. Say: go / backward / left / right / stop");
    }
    return;
  }

  // ---- noise gate over the whole 1 s window ----
  rmsHist[histIdx] = rms;
  histIdx = (histIdx + 1) % EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW;
  float winMax = 0;
  for (int i = 0; i < EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW; i++) winMax = max(winMax, rmsHist[i]);

  float gate   = max(MIN_ABS_RMS, noiseFloor * GATE_RATIO);
  bool  active = winMax > gate;

  if (!active) {   // adapt noise floor only while nothing loud is in the window
    noiseFloor = 0.98f * noiseFloor + 0.02f * rms;
    if (noiseFloor < 5.0f) noiseFloor = 5.0f;
  }

  // ---- scores: apply boost, find best class, note backward hint ----
  int   bestIx  = 0;
  float bestAdj = 0;
  for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    float raw = result.classification[i].value;
    float adj = raw;
    int c = cmdOfLabel[i];
    if (c >= 0) {
      adj = raw * commands[c].boost;
      if (adj > 1.0f) adj = 1.0f;
      if (c == backwardCmd && raw >= BACK_HINT_SCORE) lastBackHintMs = millis();
    }
    if (adj > bestAdj) { bestAdj = adj; bestIx = i; }
  }
  const char* bestLabel = result.classification[bestIx].label;
  int bestCmd = cmdOfLabel[bestIx];

  // ---- candidate command (background / low score / quiet = ignored) ----
  int cand = -1;
  if (active && bestCmd >= 0 && bestAdj >= commands[bestCmd].threshold) {
    bool blocked = false;
    // after a backward hint, block other commands (stop is never blocked)
    if (bestCmd != backwardCmd && bestCmd != stopCmd &&
        (millis() - lastBackHintMs) < BACK_HINT_LOCK_MS) blocked = true;
    if (!blocked) cand = bestCmd;
  }

  // ---- confirmation over consecutive slices ----
  if (cand >= 0 && cand == lastCand) streak++;
  else streak = (cand >= 0) ? 1 : 0;
  lastCand = cand;

  if (cand >= 0 && cand != currentCmd && streak >= commands[cand].confirm) {
    bool cooldownOk = (millis() - lastChangeMs) >= COOLDOWN_MS;
    if (cooldownOk || cand == stopCmd) applyCommand(cand);   // stop always allowed
  }
  // otherwise nothing happens -> current output stays latched

#if DEBUG_PRINT
  Serial.printf("rms=%6.0f floor=%5.0f gate=%5.0f %s | best=%-10s %.2f | streak=%d | latched=%s%s\n",
                rms, noiseFloor, gate, active ? "SPEECH" : "quiet ",
                bestLabel, bestAdj, streak,
                currentCmd >= 0 ? commands[currentCmd].label : "none",
                overruns ? " | OVERRUNS!" : "");
#endif
}
