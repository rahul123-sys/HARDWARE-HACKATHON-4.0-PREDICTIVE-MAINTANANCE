#pragma once
#include <Arduino.h>
#include <math.h>
#include "RetroPulseConfig.h"

// ============================================================================
// EdgeDSP: Self-contained 64-pt Radix-2 FFT + Welford Baseline Calibration +
// Multi-Sensor Cross-Correlation Fault Classifier (Zero external libraries)
// ============================================================================

enum FaultState : uint8_t {
  STATE_UNCALIBRATED = 0,
  STATE_CALIBRATING  = 1,
  STATE_HEALTHY      = 2,
  STATE_WARNING_WEAR = 3,   // Bearing wear / mechanical imbalance
  STATE_WARNING_LOAD = 4,   // Overload / shaft friction / jam
  STATE_CRITICAL_CUT = 5    // Critical overheat or sustained severe fault -> Relay OFF
};

struct FeatureFrame {
  float vibRmsG;       // Vibration AC RMS (g)
  float vibPeakHz;     // Dominant vibration frequency (Hz)
  float vibHighBand;   // High-frequency vibration energy (100-250 Hz)
  float acousticRms;   // Acoustic RMS (0..1 normalized)
  float currentA;      // Motor current (Amps)
  float tempC;         // Motor temperature (Celsius)
};

struct RunningStat {
  uint32_t n = 0;
  float mean = 0.0f;
  float m2   = 0.0f;

  void reset() { n = 0; mean = 0.0f; m2 = 0.0f; }

  void push(float x) {
    n++;
    float delta = x - mean;
    mean += delta / (float)n;
    float delta2 = x - mean;
    m2 += delta * delta2;
  }

  float stddev(float minFloor) const {
    if (n < 2) return minFloor;
    float s = sqrtf(m2 / (float)(n - 1));
    return (s < minFloor) ? minFloor : s;
  }
};

struct BaselineProfile {
  bool valid = false;
  RunningStat vib;
  RunningStat highBand;
  RunningStat acoustic;
  RunningStat current;
  RunningStat temp;

  void reset() {
    valid = false;
    vib.reset();
    highBand.reset();
    acoustic.reset();
    current.reset();
    temp.reset();
  }
};

struct DiagnosisResult {
  FaultState state = STATE_UNCALIBRATED;
  float healthScore = 100.0f;   // 0..100
  float zVib = 0.0f;
  float zAcoustic = 0.0f;
  float zCurrent = 0.0f;
  float zTemp = 0.0f;
  bool relayTripped = false;
  const char* label = "UNCALIBRATED";
};

// Simple in-place Radix-2 Cooley-Tukey FFT on real input of length N (power of 2)
inline void computeMagnitudeSpectrum(const float* input, float* magOut, int N) {
  static float real[FFT_SAMPLES];
  static float imag[FFT_SAMPLES];

  // Remove DC mean and apply Hann window
  float mean = 0.0f;
  for (int i = 0; i < N; i++) mean += input[i];
  mean /= (float)N;

  for (int i = 0; i < N; i++) {
    float hann = 0.5f * (1.0f - cosf(2.0f * PI * i / (N - 1)));
    real[i] = (input[i] - mean) * hann;
    imag[i] = 0.0f;
  }

  // Bit-reversal permutation
  int j = 0;
  for (int i = 0; i < N; i++) {
    if (i < j) {
      float tr = real[i]; real[i] = real[j]; real[j] = tr;
      float ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
    }
    int m = N >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  // Butterfly stages
  for (int size = 2; size <= N; size <<= 1) {
    int half = size >> 1;
    float angleStep = -2.0f * PI / (float)size;
    for (int start = 0; start < N; start += size) {
      for (int k = 0; k < half; k++) {
        float angle = k * angleStep;
        float wr = cosf(angle);
        float wi = sinf(angle);
        int idx1 = start + k;
        int idx2 = idx1 + half;
        float tr = wr * real[idx2] - wi * imag[idx2];
        float ti = wr * imag[idx2] + wi * real[idx2];
        real[idx2] = real[idx1] - tr;
        imag[idx2] = imag[idx1] - ti;
        real[idx1] += tr;
        imag[idx1] += ti;
      }
    }
  }

  for (int i = 0; i < N / 2; i++) {
    magOut[i] = sqrtf(real[i] * real[i] + imag[i] * imag[i]) / (float)(N / 2);
  }
}

class EdgeEngine {
public:
  BaselineProfile baseline;
  bool relayLatchedOff = false;
  uint32_t overloadStartMs = 0;

  void startCalibration() {
    baseline.reset();
    relayLatchedOff = false;
    overloadStartMs = 0;
  }

  void feedCalibration(const FeatureFrame& f) {
    baseline.vib.push(f.vibRmsG);
    baseline.highBand.push(f.vibHighBand);
    baseline.acoustic.push(f.acousticRms);
    baseline.current.push(f.currentA);
    baseline.temp.push(f.tempC);
  }

  void finishCalibration() {
    if (baseline.vib.n >= 3) {
      baseline.valid = true;
    }
  }

  void resetLatch() {
    relayLatchedOff = false;
    overloadStartMs = 0;
  }

  DiagnosisResult evaluate(const FeatureFrame& f, uint32_t nowMs) {
    DiagnosisResult res;

    // Absolute thermal ceiling check regardless of baseline
    if (f.tempC >= TEMP_CRITICAL_C) {
      relayLatchedOff = true;
    }

    if (relayLatchedOff) {
      res.state = STATE_CRITICAL_CUT;
      res.healthScore = 5.0f;
      res.relayTripped = true;
      res.label = "CRITICAL CUTOFF (RELAY TRIPPED)";
      return res;
    }

    if (!baseline.valid) {
      res.state = STATE_UNCALIBRATED;
      res.healthScore = 100.0f;
      res.label = "READY — PRESS CALIBRATE";
      return res;
    }

    // Z-score positive drift above learned healthy baseline
    res.zVib      = fmaxf(0.0f, (f.vibRmsG - baseline.vib.mean) / baseline.vib.stddev(0.025f));
    float zHi     = fmaxf(0.0f, (f.vibHighBand - baseline.highBand.mean) / baseline.highBand.stddev(0.015f));
    res.zAcoustic = fmaxf(0.0f, (f.acousticRms - baseline.acoustic.mean) / baseline.acoustic.stddev(0.02f));
    res.zCurrent  = fmaxf(0.0f, (f.currentA - baseline.current.mean) / baseline.current.stddev(0.08f));
    res.zTemp     = fmaxf(0.0f, (f.tempC - baseline.temp.mean) / baseline.temp.stddev(1.2f));

    float vibCombined = fmaxf(res.zVib, zHi);

    // Health Score (0-100) weighted across all 4 sensing modalities
    float penalty = (vibCombined * 7.5f) + (res.zAcoustic * 6.0f) + (res.zCurrent * 8.0f) + (res.zTemp * 7.0f);
    res.healthScore = constrain(100.0f - penalty, 0.0f, 100.0f);

    // Sustained severe fault or thermal run-away triggers fail-safe relay trip
    if (res.zTemp >= 6.0f || (res.zCurrent >= 6.0f && vibCombined >= 4.0f)) {
      if (overloadStartMs == 0) overloadStartMs = nowMs;
      if (nowMs - overloadStartMs >= 3000UL) {
        relayLatchedOff = true;
        res.state = STATE_CRITICAL_CUT;
        res.relayTripped = true;
        res.healthScore = fminf(res.healthScore, 12.0f);
        res.label = "CRITICAL CUTOFF (OVERHEAT/STALL)";
        return res;
      }
    } else {
      overloadStartMs = 0;
    }

    // Cross-correlation classification
    if (res.zCurrent >= 3.0f && res.zCurrent >= vibCombined) {
      res.state = STATE_WARNING_LOAD;
      res.label = "OVERLOAD / SHAFT JAM WARNING";
    } else if (vibCombined >= 3.0f || res.zAcoustic >= 3.2f) {
      res.state = STATE_WARNING_WEAR;
      res.label = "IMBALANCE / BEARING WEAR";
    } else {
      res.state = STATE_HEALTHY;
      res.label = "HEALTHY OPERATION";
    }

    return res;
  }
};
