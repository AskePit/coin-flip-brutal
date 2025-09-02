#include <cstdint>
#include <iostream>
#include <chrono>
#include <random>
#include <cassert>
#include <functional>
#include <string>
#include <sstream>
#include <ios>
#include <type_traits>

using namespace std::chrono;
using Clock = high_resolution_clock;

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
    std::mt19937 gen {std::random_device{}()};
    std::uniform_int_distribution<int> uni {0, 1};
    BigInt heads = 0;
    BigInt tails = 0;

    void tossCoin() {
        int res = uni(gen);
        if (res == 1) {
            ++heads;
        }
        else if (res == 0) {
            ++tails;
        }
        else {
            assert(false);
        }
    }
};

int main()
{
    for (BigInt n : {
        256ll,
        65536ll,
        4294967296ll,
        /*4294967296ll * 2,
        4294967296ll * 3,
        4294967296ll * 4,*/
    }) {
        Experiment experiment;
        auto dt = measure([&experiment, n]() {
            spin(n,
                std::bind(&Experiment::tossCoin, &experiment)
            );
        });

        BenchmarkStats stats(n, experiment.heads, dt);
        stats.print();
    };

    return 0;
}
