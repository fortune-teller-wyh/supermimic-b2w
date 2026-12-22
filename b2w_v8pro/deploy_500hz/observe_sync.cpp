// Read-only dual-topic DDS logger for Unitree B2-W (rt/lowcmd + rt/lowstate).
// Zero publishers, zero MotionSwitcherClient, safe for passive on-site inspection.
//
// Build on iron (example):
//   g++ -O2 -std=c++17 observe_sync.cpp -o observe_sync \
//       -I/home/yuhan/unitree_sdk2/include -I/home/yuhan/unitree_sdk2/thirdparty/include \
//       -I/home/yuhan/unitree_sdk2/thirdparty/include/ddscxx \
//       -L/home/yuhan/unitree_sdk2/build/lib -L/home/yuhan/unitree_sdk2/thirdparty/lib/x86_64 \
//       -lunitree_sdk2 -lddscxx -lddsc -lpthread
//
// Usage:
//   ./observe_sync [iface=enp10s0] [duration_s=10] [domain_id=0] [out_prefix=sync_capture]

#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>

using namespace std::chrono;
using namespace unitree::robot;
using Cmd = unitree_go::msg::dds_::LowCmd_;
using State = unitree_go::msg::dds_::LowState_;

static std::mutex g_cmd_mu;
static std::mutex g_state_mu;
static FILE* g_cmd_fp = nullptr;
static FILE* g_state_fp = nullptr;
static std::atomic<uint64_t> g_cmd_cnt{0};
static std::atomic<uint64_t> g_state_cnt{0};
static std::atomic<bool> g_running{true};

static inline long long now_ns() {
    return static_cast<long long>(
        duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

static void on_lowcmd(const void* msg) {
    if (!g_running.load(std::memory_order_relaxed)) return;
    const auto ts = now_ns();
    const auto& c = *static_cast<const Cmd*>(msg);
    std::lock_guard<std::mutex> lock(g_cmd_mu);
    if (!g_cmd_fp) return;
    std::fprintf(g_cmd_fp, "%lld", ts);
    for (int i = 0; i < 16; ++i) {
        const auto& m = c.motor_cmd()[i];
        std::fprintf(g_cmd_fp, ",%u,%.9g,%.9g,%.9g,%.9g,%.9g",
                     static_cast<unsigned>(m.mode()),
                     static_cast<double>(m.q()),
                     static_cast<double>(m.dq()),
                     static_cast<double>(m.kp()),
                     static_cast<double>(m.kd()),
                     static_cast<double>(m.tau()));
    }
    std::fputc('\n', g_cmd_fp);
    g_cmd_cnt.fetch_add(1, std::memory_order_relaxed);
}

static void on_lowstate(const void* msg) {
    if (!g_running.load(std::memory_order_relaxed)) return;
    const auto ts = now_ns();
    const auto& s = *static_cast<const State*>(msg);
    const auto& imu = s.imu_state();
    std::lock_guard<std::mutex> lock(g_state_mu);
    if (!g_state_fp) return;
    std::fprintf(
        g_state_fp,
        "%lld,%u,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g",
        ts,
        static_cast<unsigned>(s.tick()),
        static_cast<double>(imu.rpy()[0]),
        static_cast<double>(imu.rpy()[1]),
        static_cast<double>(imu.rpy()[2]),
        static_cast<double>(imu.gyroscope()[0]),
        static_cast<double>(imu.gyroscope()[1]),
        static_cast<double>(imu.gyroscope()[2]),
        static_cast<double>(imu.accelerometer()[0]),
        static_cast<double>(imu.accelerometer()[1]),
        static_cast<double>(imu.accelerometer()[2]));
    for (int i = 0; i < 16; ++i) {
        const auto& m = s.motor_state()[i];
        std::fprintf(g_state_fp, ",%.9g,%.9g,%.9g,%u",
                     static_cast<double>(m.q()),
                     static_cast<double>(m.dq()),
                     static_cast<double>(m.tau_est()),
                     static_cast<unsigned>(m.lost()));
    }
    std::fputc('\n', g_state_fp);
    g_state_cnt.fetch_add(1, std::memory_order_relaxed);
}

int main(int argc, char** argv) {
    const std::string iface = (argc > 1) ? argv[1] : "enp10s0";
    const double duration_s = (argc > 2) ? std::atof(argv[2]) : 10.0;
    const int domain_id = (argc > 3) ? std::atoi(argv[3]) : 0;
    const std::string prefix = (argc > 4) ? argv[4] : "sync_capture";

    if (duration_s <= 0.0 || duration_s > 600.0) {
        std::fprintf(stderr, "Invalid duration_s: %.3f (expected 0 < d <= 600)\n", duration_s);
        return 2;
    }

    const std::string cmd_path = prefix + "_lowcmd.csv";
    const std::string state_path = prefix + "_lowstate.csv";
    g_cmd_fp = std::fopen(cmd_path.c_str(), "w");
    g_state_fp = std::fopen(state_path.c_str(), "w");
    if (!g_cmd_fp || !g_state_fp) {
        std::perror("fopen");
        return 1;
    }

    // Write CSV headers
    std::fprintf(g_cmd_fp, "host_ns");
    for (int i = 0; i < 16; ++i) {
        std::fprintf(g_cmd_fp, ",m%d_mode,m%d_q,m%d_dq,m%d_kp,m%d_kd,m%d_tau", i, i, i, i, i, i);
    }
    std::fputc('\n', g_cmd_fp);

    std::fprintf(g_state_fp, "host_ns,tick,roll,pitch,yaw,gx,gy,gz,ax,ay,az");
    for (int i = 0; i < 16; ++i) {
        std::fprintf(g_state_fp, ",m%d_q,m%d_dq,m%d_tau_est,m%d_lost", i, i, i, i);
    }
    std::fputc('\n', g_state_fp);

    std::printf("[observe_sync] iface=%s domain=%d duration=%.2fs prefix=%s (READ-ONLY)\n",
                iface.c_str(), domain_id, duration_s, prefix.c_str());
    std::fflush(stdout);

    ChannelFactory::Instance()->Init(domain_id, iface.c_str());
    ChannelSubscriber<Cmd> sub_cmd("rt/lowcmd");
    ChannelSubscriber<State> sub_state("rt/lowstate");
    sub_cmd.InitChannel(on_lowcmd, 1);
    sub_state.InitChannel(on_lowstate, 1);

    const auto t0 = steady_clock::now();
    std::this_thread::sleep_for(milliseconds(static_cast<long long>(duration_s * 1000.0)));
    g_running.store(false, std::memory_order_relaxed);
    const double elapsed = duration<double>(steady_clock::now() - t0).count();

    sub_cmd.CloseChannel();
    sub_state.CloseChannel();

    {
        std::lock_guard<std::mutex> l1(g_cmd_mu);
        std::lock_guard<std::mutex> l2(g_state_mu);
        std::fclose(g_cmd_fp);
        std::fclose(g_state_fp);
        g_cmd_fp = nullptr;
        g_state_fp = nullptr;
    }

    const uint64_t n_cmd = g_cmd_cnt.load();
    const uint64_t n_state = g_state_cnt.load();
    std::printf("[observe_sync] done in %.3fs: lowcmd=%llu (%.1f Hz), lowstate=%llu (%.1f Hz)\n",
                elapsed,
                static_cast<unsigned long long>(n_cmd), n_cmd / elapsed,
                static_cast<unsigned long long>(n_state), n_state / elapsed);
    std::printf("[observe_sync] files: %s , %s\n", cmd_path.c_str(), state_path.c_str());
    if (n_cmd == 0) {
        std::fprintf(stderr,
                     "[observe_sync] WARNING: 0 rt/lowcmd frames received! "
                     "Check DDS domain/iface or export standing target from onboard robot/unitree.py.\n");
    }
    if (n_state == 0) {
        std::fprintf(stderr,
                     "[observe_sync] ERROR: 0 rt/lowstate frames received! Check Ethernet link/iface.\n");
        return 3;
    }
    return 0;
}
