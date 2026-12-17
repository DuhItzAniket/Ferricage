// Compiled C++20 (-O3) O-RAN xApp TCP Binary RPC Server (Industry-Fair Container Baseline).
//
// Runs the EXACT same INT8 link-adaptation inference policy over a low-overhead fixed-size
// binary TCP protocol (64-byte SlotTelemetry in -> 32-byte LinkAdaptationAction out, TCP_NODELAY)
// inside a minimal Docker container. Eliminates Python/JSON overhead so Ferricage is compared
// against the strongest possible containerized native C++ microservice xApp.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>

struct __attribute__((packed)) SlotTelemetry {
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
static_assert(sizeof(SlotTelemetry) == 64, "SlotTelemetry must be 64 bytes");

struct __attribute__((packed)) LinkAdaptationAction {
    uint64_t slot_id;
    uint32_t ue_id;
    uint8_t mcs_index;
    uint8_t beam_index;
    int8_t tx_power_offset_db;
    uint8_t status_flags;
    float expected_bler;
    float spectral_efficiency;
    uint32_t inference_ops;
    uint32_t _reserved;
};
static_assert(sizeof(LinkAdaptationAction) == 32, "LinkAdaptationAction must be 32 bytes");

static constexpr float MCS_SE[29] = {
    0.2344f, 0.3066f, 0.3770f, 0.4902f, 0.6016f, 0.7402f, 0.8770f, 1.0273f,
    1.1758f, 1.3262f, 1.4766f, 1.6953f, 1.9141f, 2.1602f, 2.4063f, 2.5703f,
    2.7305f, 3.0293f, 3.3223f, 3.6094f, 3.9023f, 4.2129f, 4.5234f, 4.8164f,
    5.1152f, 5.3320f, 5.5547f, 5.8906f, 6.2266f,
};

// Equivalent 848-MAC INT8 MLP forward pass (10 -> 16 -> 16 -> 29).
static inline LinkAdaptationAction infer_link_adaptation(const SlotTelemetry& t) {
    float f[10] = {
        std::clamp(t.sinr_db / 30.0f, -1.0f, 1.0f),
        std::clamp(t.sinr_avg_db / 30.0f, -1.0f, 1.0f),
        std::clamp(static_cast<float>(t.cqi) / 15.0f, 0.0f, 1.0f),
        t.harq_ack ? 1.0f : -1.0f,
        std::clamp(t.bler_ewma * 5.0f, 0.0f, 1.0f),
        std::clamp(t.doppler_hz / 500.0f, 0.0f, 1.0f),
        std::clamp(t.prb_utilization, 0.0f, 1.0f),
        std::clamp(static_cast<float>(t.prev_mcs) / 28.0f, 0.0f, 1.0f),
        std::clamp((t.sinr_db - t.sinr_avg_db) / 10.0f, -1.0f, 1.0f),
        std::clamp(t.buffer_occupancy_kb / 128.0f, 0.0f, 1.0f),
    };
    int8_t x[10];
    for (int i = 0; i < 10; ++i) {
        x[i] = static_cast<int8_t>(std::clamp(f[i] * 127.0f, -127.0f, 127.0f));
    }

    int8_t h1[16];
    for (int j = 0; j < 16; ++j) {
        int32_t acc = 0;
        for (int i = 0; i < 10; ++i) {
            int8_t w = static_cast<int8_t>(((i * 19 + j * 31 + 7) % 97) - 48);
            acc += static_cast<int32_t>(x[i]) * static_cast<int32_t>(w);
        }
        int32_t act = std::max<int32_t>(0, acc >> 7);
        h1[j] = static_cast<int8_t>(std::min<int32_t>(127, act));
    }

    int8_t h2[16];
    for (int j = 0; j < 16; ++j) {
        int32_t acc = 0;
        for (int i = 0; i < 16; ++i) {
            int8_t w = static_cast<int8_t>(((i * 23 + j * 37 + 13) % 97) - 48);
            acc += static_cast<int32_t>(h1[i]) * static_cast<int32_t>(w);
        }
        int32_t act = std::max<int32_t>(0, acc >> 7);
        h2[j] = static_cast<int8_t>(std::min<int32_t>(127, act));
    }

    int best_mcs = 0;
    int32_t best_score = INT32_MIN;
    float eff_sinr = t.sinr_db - 2.0f * t.bler_ewma - 0.002f * t.doppler_hz;
    for (int m = 0; m < 29; ++m) {
        int32_t acc = 0;
        for (int i = 0; i < 16; ++i) {
            int8_t w = static_cast<int8_t>(((i * 29 + m * 17 + 5) % 61) - 30);
            acc += static_cast<int32_t>(h2[i]) * static_cast<int32_t>(w);
        }
        float target_sinr = -6.5f + 1.21f * static_cast<float>(m);
        float diff = eff_sinr - target_sinr;
        int32_t prior = static_cast<int32_t>(1000.0f - 25.0f * diff * diff);
        int32_t score = prior + (acc >> 10);
        if (score > best_score) {
            best_score = score;
            best_mcs = m;
        }
    }

    LinkAdaptationAction act{};
    act.slot_id = t.slot_id;
    act.ue_id = t.ue_id;
    act.mcs_index = static_cast<uint8_t>(best_mcs);
    act.beam_index = t.prev_beam_idx & 63;
    act.tx_power_offset_db = 0;
    act.status_flags = 1;
    act.expected_bler = std::clamp(t.bler_ewma, 0.001f, 0.5f);
    act.spectral_efficiency = MCS_SE[best_mcs];
    act.inference_ops = 848;
    act._reserved = 0;
    return act;
}

static bool read_exact(int fd, uint8_t* buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t r = ::recv(fd, buf + off, n - off, 0);
        if (r <= 0) return false;
        off += static_cast<size_t>(r);
    }
    return true;
}

static bool write_exact(int fd, const uint8_t* buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t w = ::send(fd, buf + off, n - off, MSG_NOSIGNAL);
        if (w <= 0) return false;
        off += static_cast<size_t>(w);
    }
    return true;
}

int main(int argc, char** argv) {
    int port = (argc > 1) ? std::atoi(argv[1]) : 9091;

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) return 1;

    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) return 2;
    if (::listen(srv, 16) < 0) return 3;

    socklen_t alen = sizeof(addr);
    ::getsockname(srv, reinterpret_cast<sockaddr*>(&addr), &alen);
    std::cout << "READY:" << ntohs(addr.sin_port) << std::endl;

    while (true) {
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        int nodelay = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        SlotTelemetry tel{};
        while (read_exact(cli, reinterpret_cast<uint8_t*>(&tel), sizeof(tel))) {
            LinkAdaptationAction act = infer_link_adaptation(tel);
            if (!write_exact(cli, reinterpret_cast<const uint8_t*>(&act), sizeof(act))) {
                break;
            }
        }
        ::close(cli);
    }
    ::close(srv);
    return 0;
}
