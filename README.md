# VoiceBit

**Fully on-device TinyML voice control on an ESP32, with an LPC1768 display output.**

VoiceBit is an offline keyword-spotting (KWS) system that recognises five motion commands: **go, backward, left, right, stop**. It is built for assistive mobility such as robots and powered wheelchairs. Everything runs on the microcontroller. No cloud, no internet, and no audio ever leaves the device.

It runs in two configurations:

| Configuration | Output | Sketch |
|---|---|---|
| **ESP32 only** | 5 GPIO LEDs (one per command, latched) | [`firmware/VoiceBit_ESP32`](firmware/VoiceBit_ESP32) |
| **ESP32 + LPC1768** | Recognised command sent over UART and shown on the LPC1768 board's 16x2 LCD | [`firmware/VoiceBit_ESP32_UART2_LPC1768`](firmware/VoiceBit_ESP32_UART2_LPC1768) |

## Demo

🔊 Turn the sound on to hear the spoken commands.

### ESP32 + LPC1768 (LCD output)

https://github.com/user-attachments/assets/c9c1cbe9-5a68-4cdb-afb1-d198ba9305b2

### ESP32 only (LED output)

https://github.com/user-attachments/assets/741c2173-66bf-4e19-b2ed-b289b77b8e53

<p align="center">
  <img src="media/setup_esp32_lpc1768.jpg" width="480">
  <img src="media/setup_top_view.jpg" width="300">
</p>

## Highlights

- **Edge AI / TinyML:** a six-class INT8-quantised 1D-CNN with **1,974 parameters** and a **2,144-byte tensor arena**. Classes: 5 commands + background.
- **Audio features:** 13-coefficient **MFCCs** over a 1 s window.
- **Continuous inference:** the model runs on overlapping **250 ms slices**, so it reacts as soon as a word ends.
- **Accuracy:** **91.8% validation accuracy**, weighted F1 0.92, ROC AUC 0.99.
- **Small footprint:** the full firmware uses **401,269 B of flash (30.6%)** and **49,912 B of RAM (15.2%)**, leaving room for motor control.
- **Real-time audio pipeline:** I²S DMA capture from an INMP441 MEMS microphone on its own FreeRTOS task (core 0). Double buffering hands slices to the classifier (core 1).
- **Safety-focused decision layer** between the model and the outputs (see below).

## How it works

```
INMP441 mic ──I²S──▶ ESP32 capture task (core 0)
                      │  24-bit → 16-bit, DC-blocking filter, gain
                      ▼
                double-buffered 250 ms slices
                      │
                      ▼
          MFCC + INT8 1D-CNN (Edge Impulse, core 1)
                      │  6 class scores
                      ▼
               Decision layer ──▶ GPIO LEDs (latched)
                      │
                      └──UART2 9600 8N1──▶ LPC1768 ──▶ 16x2 LCD
```

### Decision layer

Raw model scores alone are not safe to drive a wheelchair. VoiceBit adds a rule layer before any output changes:

- **Startup noise calibration:** for the first 3 s it measures the room's noise floor (median RMS).
- **Adaptive noise gate:** a command is only considered when speech is louder than `max(MIN_ABS_RMS, 3 × noise floor)` anywhere in the 1 s window. The floor keeps adapting while the room is quiet.
- **Per-command thresholds, boosts and confirmation counts:** each word has its own confidence threshold and needs 1–3 consecutive matching slices.
- **"backward" hint lock:** *backward* was often misheard as *left*/*right*. A partial *backward* score blocks other commands for 900 ms.
- **Stop priority:** *stop* needs only one slice and ignores the cooldown and hint lock, so the system can always be halted immediately.
- **Command latching + cooldown:** the last command stays active until a different one is confirmed, with a 600 ms minimum between changes.

## Hardware

- ESP32 Dev Module (classic ESP32)
- INMP441 I²S MEMS microphone
- 5 LEDs + resistors (ESP32-only build)
- LPC1768 (ARM Cortex-M3) development board with a 16x2 LCD (display build)

### Wiring

**INMP441 → ESP32** (main sketches)

| INMP441 | ESP32 |
|---|---|
| VDD | 3V3 |
| GND | GND |
| SCK | GPIO 22 |
| WS | GPIO 21 |
| SD | GPIO 19 |
| L/R | GND |

**Command outputs (active HIGH)**

| Command | GPIO |
|---|---|
| go | 4 |
| backward | 15 |
| left | 2 |
| right | 18 |
| stop | 23 |

**ESP32 → LPC1768** (display build)

| ESP32 | LPC1768 |
|---|---|
| GPIO 17 (UART2 TX) | P0.16 (RXD1) |
| GND | GND |

The link is one-way at **9600 baud, 8N1**. When a command is accepted, the ESP32 sends a single character: `G`, `B`, `L`, `R` or `S`. It resends the current command every second, so the LCD recovers even if the LPC1768 is reset. The LPC1768 reads the character on UART1 and prints the command on the LCD.

## Getting started

1. Install the **ESP32 board package** in the Arduino IDE.
2. Train or export your keyword model from **Edge Impulse** as an Arduino library named `ES_inferencing`, then add it via *Sketch → Include Library → Add .ZIP Library*. The labels must be `background`, `backward`, `go`, `left`, `right`, `stop`. The model library is not included in this repo.
3. Open the sketch you want from `firmware/`, select **ESP32 Dev Module**, and flash it. If the sketch is too big, set *Tools → Partition Scheme → Huge APP*.
4. Open the Serial Monitor at **115200**. Stay quiet for the first 3 s while it calibrates, then say a command.

Tuning knobs (`MIC_GAIN`, `MIN_ABS_RMS`, `GATE_RATIO`, `COOLDOWN_MS` and the per-command table) are at the top of each sketch.

## Repository layout

```
firmware/
  VoiceBit_ESP32/                 ESP32 only, LED outputs
  VoiceBit_ESP32_UART2_LPC1768/   ESP32 + UART link to LPC1768 LCD
  VoiceBit_ESP32_NoiseFiltered/   earlier variant: stricter margin check,
                                  2 s cooldown, mic on GPIO 26/32/33
media/                            demo videos, GIFs and setup photos
```

## Keywords

TinyML · Edge AI · AIoT · Keyword spotting · MFCC · INT8 quantisation · 1D-CNN · ESP32 · I²S · FreeRTOS · LPC1768 · ARM Cortex-M3 · UART · Embedded C/C++ · Assistive robotics

## Author

**Rakshan Kumar**, B.Tech Information Technology, Manipal Institute of Technology
[GitHub](https://github.com/Rakshan-kaveri) · [Portfolio](https://rakshan-kaveri.github.io)
