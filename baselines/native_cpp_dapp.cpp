// Baseline 1b: Native C++20 In-Process INT8 Link-Adaptation Kernel (Zero Isolation)
// Compile: g++ -O3 -march=native -std=c++20 baselines/native_cpp_dapp.cpp -o /tmp/native_cpp_dapp
// Measures raw C++ in-process upper-bound latency for IEEE INFOCOM / ICMLCN comparison.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

struct SlotTelemetry {
    uint64_t slot_id;
    uint32_t ue_id;
    uint32_t cell_id;
    uint8_t cqi;
    uint8_t harq_ack;
    uint8_t ri;
    uint8_t fault_mode;
    float sinr_db;
    float sinr_avg_db;
    float doppler_hz;
    float bler_ewma;
    float prb_utilization;
    float buffer_occupancy_kb;
    uint8_t prev_mcs;
    uint8_t prev_beam_idx;
    uint8_t _reserved[2];
    uint64_t timestamp_ns;
    uint8_t _pad[8];
};

static inline int8_t quantize_q7(float v) {
    v = std::max(-1.0f, std::min(1.0f, v));
    return static_cast<int8_t>(v * 127.0f);
}

static inline int8_t relu_req(int32_t acc, int shift) {
    if (acc <= 0) return 0;
    int32_t s = acc >> shift;
    return static_cast<int8_t>(s > 127 ? 127 : s);
}

int main() {
    constexpr int N = 10000;
    int8_t w1[16][8], w2[16][16], w3[29][16];
    int32_t b1[16], b2[16], b3[29];
    for (int i = 0; i < 16; ++i) {
        b1[i] = 128; b2[i] = 64;
        for (int j = 0; j < 8; ++j) w1[i][j] = static_cast<int8_t>((i * 7 + j * 13) % 90 - 45);
        for (int j = 0; j < 16; ++j) w2[i][j] = static_cast<int8_t>((i * 5 + j * 11) % 80 - 40);
    }
    for (int m = 0; m < 29; ++m) {
        b3[m] = 1000 - m * 50;
        for (int j = 0; j < 16; ++j) w3[m][j] = static_cast<int8_t>((m * 3 + j * 7) % 90 - 45);
    }

    std::vector<uint64_t> latencies;
    latencies.reserve(N);
    volatile uint32_t sink = 0;

    for (int s = -200; s < N; ++s) {
        SlotTelemetry t{};
        t.slot_id = static_cast<uint64_t>(s < 0 ? 0 : s);
        t.cqi = static_cast<uint8_t>((t.slot_id % 15) + 1);
        t.sinr_db = -4.0f + static_cast<float>(t.slot_id % 30);
        t.sinr_avg_db = t.sinr_db * 0.9f;
        t.bler_ewma = 0.04f;
        t.harq_ack = 1;
        t.doppler_hz = 120.0f;
        t.prb_utilization = 0.6f;
        t.prev_mcs = 12;

        auto t0 = std::chrono::steady_clock::now();
        int8_t x[8] = {
            quantize_q7((t.sinr_db - 10.0f) * 0.05f),
            quantize_q7((t.sinr_avg_db - 10.0f) * 0.05f),
            quantize_q7((t.cqi - 7.5f) / 7.5f),
            quantize_q7(t.bler_ewma * 4.0f - 1.0f),
            static_cast<int8_t>(t.harq_ack ? 127 : -127),
            quantize_q7(t.doppler_hz * 0.002f - 1.0f),
            quantize_q7(t.prb_utilization * 2.0f - 1.0f),
            quantize_q7((t.prev_mcs - 14.0f) / 14.0f),
        };
        int8_t h1[16], h2[16];
        for (int i = 0; i < 16; ++i) {
            int32_t acc = b1[i];
            for (int j = 0; j < 8; ++j) acc += static_cast<int32_t>(w1[i][j]) * x[j];
            h1[i] = relu_req(acc, 8);
        }
        for (int i = 0; i < 16; ++i) {
            int32_t acc = b2[i];
            for (int j = 0; j < 16; ++j) acc += static_cast<int32_t>(w2[i][j]) * h1[j];
            h2[i] = relu_req(acc, 9);
        }
        int best_m = 0, best_l = -2147483647;
        for (int m = 0; m < 29; ++m) {
            int32_t acc = b3[m];
            for (int j = 0; j < 16; ++j) acc += static_cast<int32_t>(w3[m][j]) * h2[j];
            if (acc > best_l) { best_l = acc; best_m = m; }
        }
        sink = static_cast<uint32_t>(best_m);
        auto t1 = std::chrono::steady_clock::now();
        if (s >= 0) {
            latencies.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        }
    }

    std::sort(latencies.begin(), latencies.end());
    auto pct = [&](double p) { return static_cast<double>(latencies[static_cast<size_t>(p * (N - 1))]) / 1000.0; };
    std::printf("Native C++20 (-O3, 10000 slots): P50=%.3f us | P99=%.3f us | P99.9=%.3f us | Max=%.3f us\n",
                pct(0.50), pct(0.99), pct(0.999), pct(1.0));
    return 0;
}
