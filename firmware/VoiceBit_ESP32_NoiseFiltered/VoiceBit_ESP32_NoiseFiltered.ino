/*
  VOICEBIT - ESP32 + INMP441 + Edge Impulse
  Model labels: background, backward, go, left, right, stop

  Outputs (active HIGH):
    go/forward -> GPIO 4
    backward   -> GPIO 15
    left       -> GPIO 2
    right      -> GPIO 18
    stop       -> GPIO 23

  INMP441:
    SCK/BCLK -> GPIO 26
    WS/LRCLK -> GPIO 32
    SD       -> GPIO 33
    L/R      -> GND (select left channel; if audio is silent, try 3V3)

  Requires the Edge Impulse Arduino library exported as ES_inferencing.
*/

#define EIDSP_QUANTIZE_FILTERBANK 0
#include <Arduino.h>
#include <ES_inferencing.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/i2s.h"
#include <math.h>
#include <string.h>

// -------------------- USER SETTINGS --------------------
#define FORWARD_PIN       4
#define BACKWARD_PIN      15
#define LEFT_PIN          2
#define RIGHT_PIN         18
#define STOP_PIN          23

#define I2S_PORT          I2S_NUM_1
#define I2S_SCK_PIN       26
#define I2S_WS_PIN        32
#define I2S_SD_PIN        33

// Tune these only if needed after testing in your environment.
#define COMMAND_THRESHOLD       0.85f  // minimum class confidence
#define SECOND_BEST_MARGIN      0.15f  // best must beat runner-up by this amount
#define COMMAND_COOLDOWN_MS     2000UL // ignore commands for 2 sec after acceptance
#define STABLE_WINDOWS_REQUIRED 2      // same command must win twice consecutively
#define MIN_AUDIO_RMS           180.0f // rejects very quiet input; adjust if voice is quiet
#define DEBUG_PREDICTIONS       1

// -------------------- AUDIO CAPTURE --------------------
static const uint32_t I2S_READ_SAMPLES = 1024;
static int16_t sampleBuffer[I2S_READ_SAMPLES];
static volatile bool record_status = false;

struct inference_state_t {
    int16_t *buffers[2];
    volatile uint8_t buf_select;
    volatile uint8_t buf_ready;
    volatile uint32_t buf_count;
    uint32_t n_samples;
};
static inference_state_t inference = {};

static int print_results = -(EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW);
static unsigned long lastCommandMillis = 0;
static String pendingLabel = "";
static uint8_t pendingCount = 0;
static String currentCommand = "STOP";

static void allOutputsOff() {
    digitalWrite(FORWARD_PIN, LOW);
    digitalWrite(BACKWARD_PIN, LOW);
    digitalWrite(LEFT_PIN, LOW);
    digitalWrite(RIGHT_PIN, LOW);
    digitalWrite(STOP_PIN, LOW);
}

static void setCommand(const char *label) {
    // Never call this for background/unknown/low-confidence predictions.
    allOutputsOff();
    if (strcmp(label, "go") == 0) {
        digitalWrite(FORWARD_PIN, HIGH); currentCommand = "FORWARD";
    } else if (strcmp(label, "backward") == 0) {
        digitalWrite(BACKWARD_PIN, HIGH); currentCommand = "BACKWARD";
    } else if (strcmp(label, "left") == 0) {
        digitalWrite(LEFT_PIN, HIGH); currentCommand = "LEFT";
    } else if (strcmp(label, "right") == 0) {
        digitalWrite(RIGHT_PIN, HIGH); currentCommand = "RIGHT";
    } else if (strcmp(label, "stop") == 0) {
        digitalWrite(STOP_PIN, HIGH); currentCommand = "STOP";
    } else {
        // Defensive: restore previous command output if an unexpected label arrives.
        if (currentCommand == "FORWARD") digitalWrite(FORWARD_PIN, HIGH);
        else if (currentCommand == "BACKWARD") digitalWrite(BACKWARD_PIN, HIGH);
        else if (currentCommand == "LEFT") digitalWrite(LEFT_PIN, HIGH);
        else if (currentCommand == "RIGHT") digitalWrite(RIGHT_PIN, HIGH);
        else digitalWrite(STOP_PIN, HIGH);
        return;
    }
    Serial.print("ACCEPTED COMMAND: "); Serial.println(currentCommand);
    lastCommandMillis = millis();
    pendingLabel = "";
    pendingCount = 0;
}

static float calculateRms(const int16_t *data, size_t count) {
    if (count == 0) return 0.0f;
    double sumSquares = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double v = data[i];
        sumSquares += v * v;
    }
    return (float)sqrt(sumSquares / count);
}

static void audio_inference_callback(uint32_t n_bytes) {
    const uint32_t samples = n_bytes / sizeof(int16_t);
    for (uint32_t i = 0; i < samples; ++i) {
        inference.buffers[inference.buf_select][inference.buf_count++] = sampleBuffer[i];
        if (inference.buf_count >= inference.n_samples) {
            inference.buf_select ^= 1;
            inference.buf_count = 0;
            inference.buf_ready = 1;
        }
    }
}

static void capture_samples(void *arg) {
    (void)arg;
    size_t bytesRead = 0;
    while (record_status) {
        esp_err_t err = i2s_read(I2S_PORT, sampleBuffer, sizeof(sampleBuffer), &bytesRead, portMAX_DELAY);
        if (err != ESP_OK || bytesRead == 0) continue;

        // Keep the audio un-amplified here: multiplying raw samples can amplify noise/clipping.
        // This configuration reads 16-bit I2S samples, matching the inference buffer.
        audio_inference_callback((uint32_t)bytesRead);
    }
    vTaskDelete(NULL);
}

static int microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr) {
    numpy::int16_to_float(&inference.buffers[inference.buf_select ^ 1][offset], out_ptr, length);
    return 0;
}

static int i2s_init(uint32_t sample_rate) {
    i2s_config_t config = {};
    config.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
    config.sample_rate = sample_rate;
    config.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
    config.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
    config.communication_format = I2S_COMM_FORMAT_I2S;
    config.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
    config.dma_buf_count = 8;
    config.dma_buf_len = 512;
    config.use_apll = false;
    config.tx_desc_auto_clear = false;
    config.fixed_mclk = 0;

    esp_err_t err = i2s_driver_install(I2S_PORT, &config, 0, nullptr);
    if (err != ESP_OK) { Serial.printf("i2s_driver_install failed: %d\n", (int)err); return (int)err; }

    i2s_pin_config_t pins = {};
    pins.bck_io_num = I2S_SCK_PIN;
    pins.ws_io_num = I2S_WS_PIN;
    pins.data_out_num = I2S_PIN_NO_CHANGE;
    pins.data_in_num = I2S_SD_PIN;
    err = i2s_set_pin(I2S_PORT, &pins);
    if (err != ESP_OK) { Serial.printf("i2s_set_pin failed: %d\n", (int)err); i2s_driver_uninstall(I2S_PORT); return (int)err; }
    i2s_zero_dma_buffer(I2S_PORT);
    return 0;
}

static bool microphone_inference_start(uint32_t n_samples) {
    inference.buffers[0] = (int16_t *)malloc(n_samples * sizeof(int16_t));
    inference.buffers[1] = (int16_t *)malloc(n_samples * sizeof(int16_t));
    if (!inference.buffers[0] || !inference.buffers[1]) {
        Serial.println("ERROR: Not enough RAM for audio buffers.");
        free(inference.buffers[0]); free(inference.buffers[1]);
        inference.buffers[0] = inference.buffers[1] = nullptr;
        return false;
    }
    inference.buf_select = 0;
    inference.buf_count = 0;
    inference.buf_ready = 0;
    inference.n_samples = n_samples;

    if (i2s_init(EI_CLASSIFIER_FREQUENCY) != 0) return false;
    record_status = true;
    if (xTaskCreate(capture_samples, "CaptureSamples", 4096, nullptr, 10, nullptr) != pdPASS) {
        Serial.println("ERROR: Could not start microphone task.");
        record_status = false;
        i2s_driver_uninstall(I2S_PORT);
        free(inference.buffers[0]); free(inference.buffers[1]);
        inference.buffers[0] = inference.buffers[1] = nullptr;
        return false;
    }
    return true;
}

void setup() {
    Serial.begin(115200);
    delay(1000);
    Serial.println("\nVOICEBIT: ESP32 + INMP441 + Edge Impulse");

    pinMode(FORWARD_PIN, OUTPUT); pinMode(BACKWARD_PIN, OUTPUT);
    pinMode(LEFT_PIN, OUTPUT); pinMode(RIGHT_PIN, OUTPUT); pinMode(STOP_PIN, OUTPUT);
    allOutputsOff();
    digitalWrite(STOP_PIN, HIGH);
    currentCommand = "STOP";

    Serial.println("Model labels:");
    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; ++i) {
        Serial.print("  "); Serial.println(ei_classifier_inferencing_categories[i]);
    }
    run_classifier_init();
    Serial.println("Starting microphone...");
    if (!microphone_inference_start(EI_CLASSIFIER_SLICE_SIZE)) {
        Serial.println("FATAL: microphone/audio buffers failed. Check board and memory.");
        while (true) delay(1000);
    }
    Serial.println("Ready. Speak a command clearly.");
}

void loop() {
    // Wait for a complete audio slice without forcing any output-state change.
    while (inference.buf_ready == 0) delay(1);
    inference.buf_ready = 0;

    signal_t signal;
    signal.total_length = EI_CLASSIFIER_SLICE_SIZE;
    signal.get_data = &microphone_audio_signal_get_data;

    ei_impulse_result_t result = {};
    EI_IMPULSE_ERROR err = run_classifier_continuous(&signal, &result, false);
    if (err != EI_IMPULSE_OK) {
        Serial.printf("Classifier error: %d (keeping %s state)\n", err, currentCommand.c_str());
        return;
    }

    if (++print_results < EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW) return;
    print_results = 0;

    // Use the latest captured audio window's RMS to reject near-silence/noise.
    // RMS is calculated from the latest complete slice; model background class is also required.
    const int16_t *latest = inference.buffers[inference.buf_select ^ 1];
    float rms = calculateRms(latest, EI_CLASSIFIER_SLICE_SIZE);

    float best = 0.0f, second = 0.0f;
    const char *bestLabel = "background";
    float backgroundConfidence = 0.0f;
    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; ++i) {
        const char *label = result.classification[i].label;
        const float value = result.classification[i].value;
        if (strcmp(label, "background") == 0) backgroundConfidence = value;
        if (value > best) { second = best; best = value; bestLabel = label; }
        else if (value > second) { second = value; }
#if DEBUG_PREDICTIONS
        Serial.printf("%s: %.3f  ", label, value);
#endif
    }
#if DEBUG_PREDICTIONS
    Serial.printf("| RMS %.1f | current %s\n", rms, currentCommand.c_str());
#endif

    // Do not change outputs for background, low volume, weak or ambiguous predictions.
    if (rms < MIN_AUDIO_RMS || strcmp(bestLabel, "background") == 0 ||
        best < COMMAND_THRESHOLD || (best - second) < SECOND_BEST_MARGIN) {
        pendingLabel = "";
        pendingCount = 0;
        return; // crucial: preserve previous output state
    }

    // Only allow the five supported command classes.
    if (strcmp(bestLabel, "go") != 0 && strcmp(bestLabel, "backward") != 0 &&
        strcmp(bestLabel, "left") != 0 && strcmp(bestLabel, "right") != 0 &&
        strcmp(bestLabel, "stop") != 0) {
        pendingLabel = ""; pendingCount = 0; return;
    }

    // A command must win on consecutive complete windows to avoid single-window spikes.
    if (pendingLabel == bestLabel) pendingCount++;
    else { pendingLabel = bestLabel; pendingCount = 1; }
    if (pendingCount < STABLE_WINDOWS_REQUIRED) return;

    // After an accepted command, ignore all new commands for two seconds.
    if (lastCommandMillis != 0 && (millis() - lastCommandMillis) < COMMAND_COOLDOWN_MS) {
        pendingLabel = ""; pendingCount = 0;
        return;
    }

    // Don't repeatedly re-trigger the command that is already active.
    const bool sameAsCurrent =
        (strcmp(bestLabel, "go") == 0 && currentCommand == "FORWARD") ||
        (strcmp(bestLabel, "backward") == 0 && currentCommand == "BACKWARD") ||
        (strcmp(bestLabel, "left") == 0 && currentCommand == "LEFT") ||
        (strcmp(bestLabel, "right") == 0 && currentCommand == "RIGHT") ||
        (strcmp(bestLabel, "stop") == 0 && currentCommand == "STOP");
    if (!sameAsCurrent) setCommand(bestLabel);
    else { lastCommandMillis = millis(); pendingLabel = ""; pendingCount = 0; }
}
