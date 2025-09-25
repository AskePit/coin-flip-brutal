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
#include <algorithm>
#include <new>
#include <immintrin.h>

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


struct LCG64 {
   using result_type = BigInt;
   uint64_t state;

   LCG64(uint64_t seed = 1) : state(seed) {}

   __forceinline uint64_t operator()() {
       state = state * 6364136223846793005ULL + 1;
       return state; // full 64-bit value
   }
};

struct XorShift64 {
   using result_type = BigInt;
   uint64_t state;

   XorShift64(uint64_t seed = 88172645463325252ULL) : state(seed) {}

   uint64_t operator()() {
      state ^= state >> 12;
      state ^= state << 25;
      state ^= state >> 27;
      return state; // full 64-bit random integer
   }
};

struct HwRandom64 {
   using result_type = BigInt;

   HwRandom64(uint64_t seed = 88172645463325252ULL) { (void)seed; }

   uint64_t operator()() {
      uint64_t val;
      if (_rdrand64_step(&val)) {
         return val;
      }
      throw std::runtime_error("RDRAND failed");
   }
};

struct alignas(std::hardware_destructive_interference_size) IntFuture
{
    std::future<BigInt> val;
};

static constexpr size_t SZ = 32;

static uint64_t avx2_popcount_sum(const uint64_t* data) {
   static const __m256i lut = _mm256_setr_epi8(
      0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
      0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
   );

   __m256i total = _mm256_setzero_si256();
   const __m256i zeroF = _mm256_set1_epi8(0x0F);

   size_t i = 0;
   for (; i < SZ; i += 4) {
      __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(&data[i]));

      __m256i lo = _mm256_and_si256(v, zeroF);
      __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), zeroF);

      __m256i cnt = _mm256_add_epi8(
         _mm256_shuffle_epi8(lut, lo),
         _mm256_shuffle_epi8(lut, hi)
      );

      total = _mm256_add_epi64(total, _mm256_sad_epu8(cnt, _mm256_setzero_si256()));
   }

   __m128i low128 = _mm256_castsi256_si128(total);
   __m128i high128 = _mm256_extracti128_si256(total, 1);
   __m128i sum128 = _mm_add_epi64(low128, high128);
   uint64_t result = _mm_cvtsi128_si64(sum128) + static_cast<uint64_t>(_mm_extract_epi64(sum128, 1));

   return result;
}

struct alignas(std::hardware_destructive_interference_size) ThreadData
{
   LCG64::result_type bits[SZ];
   BigInt localHeads{0};
};

struct Experiment
{
    using Generator = LCG64;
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
        const size_t threadsCount = std::max(std::thread::hardware_concurrency()*64, 1u);
        const BigInt chunkSize = steps / threadsCount;

        const auto thread = [this, chunkSize]() -> BigInt {
            ThreadData data;
            data.bits[SZ - 1] = std::random_device{}();

            for (BigInt i = 0; i < chunkSize / SZ; ++i) {
               data.bits[0] = data.bits[SZ - 1] * 6364136223846793005 + 1;
               for (int j = 1; j < SZ; ++j) {
                   data.bits[j] = data.bits[j-1] * 6364136223846793005 + 1;
               }

               data.localHeads += avx2_popcount_sum(&data.bits[0]);
            }
            return data.localHeads;
        };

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
   constexpr BigInt STEP = 4'294'967'296ll;
   constexpr BigInt AIM = 68'719'476'736ll;
   constexpr BigInt INTERATIONS = 16;

   constexpr BigInt START = STEP * (16 - INTERATIONS) + STEP;

   for (BigInt n = START; n <= AIM; n += STEP) {
        std::cout << prettifyBigInt(n) << " rounds" << std::endl;
        Experiment experiment(n);
        auto dt = measure(std::bind(&Experiment::spin, &experiment));

        BenchmarkStats stats(n, experiment.heads, dt);
        stats.print();
    };

    return 0;
}
