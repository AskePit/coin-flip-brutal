#include <cstdint>
#include <iostream>
#include <chrono>
#include <random>
#include <functional>
#include <string>
#include <sstream>
#include <ios>
#include <type_traits>
#include <bit>
#include <future>
#include <vector>
#include <thread>
#include <limits>
#include <cstdlib>

using namespace std::chrono;
using Clock = steady_clock;

template <typename Dur>
std::string prettyDuration(Dur dur)
{
    std::stringstream ss;
    auto h = duration_cast<hours>(dur);
    if (h.count()) { ss << h << " "; dur -= h; }

    auto m = duration_cast<minutes>(dur);
    if (m.count()) { ss << m << " "; dur -= m; }

    auto s = duration_cast<seconds>(dur);
    if (s.count()) { ss << s << " "; dur -= s; }

    auto ms = duration_cast<milliseconds>(dur);
    if (ms.count()) { ss << ms << " "; dur -= ms; }

    auto us = duration_cast<microseconds>(dur);
    if (us.count()) { ss << us << " "; dur -= us; }

    auto ns = duration_cast<nanoseconds>(dur);
    if (ns.count()) { ss << ns << " "; dur -= ns; }

    return ss.str();
}

using BigInt = uintmax_t;

static std::string prettifyBigInt(BigInt val)
{
    std::string res = std::to_string(val);

    constexpr char FILLER = ' ';

    int acc = 0;
    for (int i = static_cast<int>(res.size() - 1); i >= 0; --i, ++acc) {
        if (acc == 3) {
            res.insert(static_cast<size_t>(i) + 1, 1, FILLER);
            ++i;
            acc = -1;
        }
    }

    return res;
}

template<typename Func>
Clock::duration measure(Func&& f)
{
    auto start = Clock::now();
    f();
    auto dt = Clock::now() - start;

    return dt;
}

using GFlipsPerSec = double;

struct BenchmarkStats {
    BigInt tossed;
    BigInt heads;
    Clock::duration dt;
    GFlipsPerSec speed;

    BenchmarkStats(BigInt tossed_, BigInt heads_, Clock::duration dt_)
        : tossed(tossed_)
        , heads(heads_)
        , dt(dt_)
    {
        static_assert(std::is_same_v<Clock::duration, std::chrono::nanoseconds>); // flips/ns = Gflips/s
        speed = static_cast<double>(tossed) / dt.count();
    }

    void print() const {
        const BigInt tails = tossed - heads;
        const double headsPercent = static_cast<double>(heads) / tossed * 100.0;
        const double tailsPercent = static_cast<double>(tails) / tossed * 100.0;

        std::cout << prettifyBigInt(tossed) << " flips" << std::endl;
        std::cout << "Heads: " << prettifyBigInt(heads) << ", " << headsPercent << "%" << std::endl;
        std::cout << "Tails: " << prettifyBigInt(tails) << ", " << tailsPercent << "%" << std::endl;
        std::cout << "Time:  " << prettyDuration(dt) << std::endl;
        std::cout << std::fixed << "Speed: " << speed << " Gflips/s" << std::endl << std::endl;
    }
};

template<typename Func>
void spin(BigInt n, Func&& f)
{
    for (BigInt i = 0; i < n; ++i) {
        f();
    }
}

struct Experiment
{
    using Generator = std::mt19937_64;
    using BitsType = Generator::result_type;

    BigInt n = 0;
    BigInt heads = 0;
    BigInt tails = 0;

    static constexpr size_t BITS_COUNT = std::numeric_limits<BitsType>::digits;

    Experiment(BigInt n_)
        : n(n_) {
        if (n % 64 != 0) {
            std::cerr << "Error: n must be a multiple of 64, got " << n << "\n";
            std::abort();
        }
    }

    void spin() {
        const BigInt steps = n / BITS_COUNT;

        const size_t threadsCount = std::thread::hardware_concurrency();
        const BigInt chunkSize = steps / threadsCount;

        const auto thread = [this, chunkSize]() -> BigInt {
            Generator gen{ std::random_device{}() };
            BigInt localHeads = 0;
            for (BigInt i = 0; i < chunkSize; ++i) {
                BitsType bits = gen();
                localHeads += std::popcount(bits);
            }
            return localHeads;
        };

        if (chunkSize == 0) {
            Generator gen{ std::random_device{}() };
            for (BigInt i = 0; i < steps; ++i) {
                BitsType bits = gen();
                heads += std::popcount(bits);
            }
            tails = n - heads;
            return;
        }

        std::vector<std::future<BigInt>> threadHeads(threadsCount - 1);
        for (auto& f : threadHeads) {
            f = std::async(thread);
        }

        heads += thread();
        for (auto&& fut : threadHeads) {
            heads += fut.get();
        }

        tails = n - heads;
    }
};

int main()
{
    for (BigInt n : {
        256ll,
        65536ll,
        4294967296ll,
        4294967296ll * 2,
        4294967296ll * 3,
        4294967296ll * 4,
        4294967296ll * 5,
        4294967296ll * 6,
    }) {

        Experiment experiment(n);
        auto dt = measure(std::bind(&Experiment::spin, &experiment));

        BenchmarkStats stats(n, experiment.heads, dt);
        stats.print();
    };

    return 0;
}
