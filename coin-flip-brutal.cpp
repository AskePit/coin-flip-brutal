#include "gpu_types.h"

#include <cstdint>
#include <limits>
#include <iostream>
#include <chrono>
#include <random>
#include <future>
#include <new>
#include <immintrin.h>
#include <string>
#include <sstream>
#include <fstream>
#include <type_traits>
#include <vector>
#include <ratio>

#include <vulkan/vulkan.h>

#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { printf("VK error %d at line %d\n", r_, __LINE__); exit(1);} } while(0)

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

std::string prettifyBigInt(BigInt val)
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

struct LCG64 {
    using result_type = BigInt;
    uint64_t state;

    LCG64(uint64_t seed = 1) : state(seed) {}

    __forceinline uint64_t operator()() {
        state = state * 6364136223846793005ULL + 1;
        return state; // full 64-bit value
    }
};

struct alignas(std::hardware_destructive_interference_size) IntFuture
{
    std::future<BigInt> val;
};

static constexpr size_t SIMD_BATCH = 32;
static_assert(SIMD_BATCH % 4 == 0, "shouldda be multiple of four!");
static constexpr size_t SIMD_BATCH_BITS = SIMD_BATCH * sizeof(BigInt) * CHAR_BIT;

static uint64_t scalarPopcount(const uint64_t* data) {
    uint64_t sum = 0;
    for (size_t i = 0; i < SIMD_BATCH; i++) {
        sum += std::popcount(data[i]);
    }
    return sum;
}

static uint64_t avx2Popcount(const uint64_t* data) {
    static const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );

    __m256i total = _mm256_setzero_si256();
    const __m256i zeroF = _mm256_set1_epi8(0x0F);

    size_t i = 0;
    for (; i < SIMD_BATCH; i += 4) {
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


uint64_t avx512Popcount(const uint64_t* data) {
    __m512i acc = _mm512_setzero_si512();
    size_t i = 0;
    for (; i < SIMD_BATCH; i += 8) {
        __m512i v = _mm512_loadu_si512(&data[i]);
        __m512i pc = _mm512_popcnt_epi64(v);
        acc = _mm512_add_epi64(acc, pc);
    }
    uint64_t result = _mm512_reduce_add_epi64(acc);
    return result;
}

struct Experiment
{
    using Generator = LCG64;
    using BitsType = Generator::result_type;

    BigInt heads = 0;
    BigInt tossed = 0;
    nanoseconds timePassed{};

    static constexpr size_t BITS_COUNT = std::numeric_limits<BitsType>::digits;

    void spin(BigInt n) {
        if (n % SIMD_BATCH_BITS != 0) {
            std::cerr << "Error: n must be a multiple of " << SIMD_BATCH_BITS << ", got " << n << std::endl;
            std::abort();
        }
        // Distribute whole SIMD batches exactly: every thread gets batches / threadsCount,
        // and the first (batches % threadsCount) threads get one extra.
        // Total flips performed == n, so tossed/tails accounting stays exact.
        const BigInt batches = n / SIMD_BATCH_BITS;
        const size_t threadsCount = std::max(std::thread::hardware_concurrency() * 64, 1u);
        const BigInt baseBatches = batches / threadsCount;
        const BigInt extraBatches = batches % threadsCount;

        using namespace std::chrono;
        using clock = high_resolution_clock;

        const auto thread = [baseBatches, extraBatches](size_t index) -> BigInt {
            const BigInt myBatches = baseBatches + (index < extraBatches ? 1 : 0);
            Generator gen{ std::random_device{}() };
            BigInt localHeads = 0;
            alignas(std::hardware_destructive_interference_size) BitsType bits[SIMD_BATCH];

            for (BigInt i = 0; i < myBatches; ++i) {
                for (int j = 0; j < SIMD_BATCH; ++j) {
                    bits[j] = gen();
                }
                localHeads += avx2Popcount(&bits[0]);
            }
            return localHeads;
        };

        auto start = clock::now();

        std::vector<IntFuture> threadHeads(threadsCount - 1);
        for (size_t t = 0; t < threadHeads.size(); ++t) {
            threadHeads[t].val = std::async(thread, t + 1);
        }

        heads += thread(0);
        for (auto&& fut : threadHeads) {
            heads += fut.val.get();
        }

        tossed += n;
        auto dt = Clock::now() - start;
        timePassed += dt;
    }

    BigInt getTails() const {
        return tossed - heads;
    }
};

class Divider
{
public:
    Divider(BigInt nom_, BigInt denom_)
        : nom(nom_)
        , denom(denom_)
    {}

    int operator()() {
        if (nom == 0) {
            return -1;
        }

        nom *= 10;
        if (nom < denom) {
            return 0;
        }

        BigInt acc = denom;
        while (acc <= nom) {
            acc += denom;
        }
        acc -= denom;

        int digit = static_cast<int>(acc / denom);
        nom -= acc;

        return digit;
    }

private:
    BigInt nom{};
    BigInt denom{};
};

class Decimal
{
public:
    Decimal(size_t digitsAfterComma_, uint64_t underlying_ = 0)
       : digitsAfterComma(digitsAfterComma_)
       , underlying(underlying_)
    {
        scale = static_cast<size_t>(std::pow(10, digitsAfterComma));
    }

    size_t getScale() const {
        return scale;
    }

    void addFracts(size_t fracts) {
       underlying += fracts;
    }

    bool isHalf() const {
        return underlying == 5 * (scale/10);
    }

    std::string toString() const {
        std::string res("0.");
        res += std::to_string(underlying);
        while (res[res.size() - 1] == '0') {
            res.resize(res.size() - 1);
        }

        return res;
    }

private:
    size_t digitsAfterComma{};
    size_t scale{};
    uint64_t underlying{};
};

static Decimal calcPercent(BigInt nom, BigInt denom, size_t digitsAfterComma) {
    Decimal res(digitsAfterComma);
    Divider divider(nom, denom);

    size_t scale = res.getScale() / 10;

    while (scale != 0) {
        int digit = divider();
        if (digit < 0) {
            break;
        }
        res.addFracts(digit * scale);
        scale /= 10;
    }

    // rounding
    int digit = divider();
    if (digit >= 5) {
        res.addFracts(1);
    }

    return res;
}

class StreambufOverdub : public std::streambuf {
public:
    StreambufOverdub(std::streambuf* sb1, std::streambuf* sb2)
        : sb1(sb1), sb2(sb2) {
    }

protected:
    // called when one char needs to be written
    int overflow(int c) override {
        if (c == EOF) return !EOF;
        const int r1 = sb1->sputc(static_cast<char>(c));
        const int r2 = sb2->sputc(static_cast<char>(c));
        return (r1 == EOF || r2 == EOF) ? EOF : c;
    }

    int sync() override {
        int const r1 = sb1->pubsync();
        int const r2 = sb2->pubsync();
        return (r1 == 0 && r2 == 0) ? 0 : -1;
    }

private:
    std::streambuf* sb1;
    std::streambuf* sb2;
};

class StreamOverdub : public std::ostream {
public:
    StreamOverdub(std::ostream& o1, std::ostream& o2)
        : std::ostream(&tbuf)
        , tbuf(o1.rdbuf(), o2.rdbuf()) {
    }

private:
    StreambufOverdub tbuf;
};

template<typename Func, bool DoPrint = false>
Clock::duration measure(Func&& f)
{
    auto start = Clock::now();
    f();
    auto dt = Clock::now() - start;

    if constexpr (DoPrint) {
        std::cout << "Time: " << prettyDuration(dt) << std::endl;
    }

    return dt;
}

using TFlipsPerSec = double;

struct BenchmarkStats {
    BigInt tossed;
    BigInt heads;
    BigInt tails;
    Clock::duration dt;
    Clock::duration cpuDt{};
    TFlipsPerSec speed;

    void print() const {
        std::cout << "Time: " << prettyDuration(dt) << std::endl;
        if (cpuDt.count()) {
            std::cout << "CPU part took " << prettyDuration(cpuDt) << std::endl;
        }
        const double headsPercent = static_cast<double>(heads) / tossed * 100.0;
        const double tailsPercent = static_cast<double>(tails) / tossed * 100.0;

        std::cout << "Heads: " << prettifyBigInt(heads) << ", " << headsPercent << "%" << std::endl;
        std::cout << "Tails: " << prettifyBigInt(tails) << ", " << tailsPercent << "%" << std::endl;
        std::cout << "Speed: " << speed << " Tflips/s" << std::endl << std::endl;
    }

    static BenchmarkStats MakeHeadsTails(BigInt heads_, BigInt tails_, Clock::duration dt_) {
        BenchmarkStats stats {
            .tossed = heads_ + tails_,
            .heads = heads_,
            .tails = tails_,
            .dt = dt_
        };
        stats.speed = CalcSpeed(stats.tossed, stats.dt);
        return stats;
    }

    static BenchmarkStats MakeTossedHeads(BigInt tossed_, BigInt heads_, Clock::duration dt_) {
        BenchmarkStats stats {
            .tossed = tossed_,
            .heads = heads_,
            .tails = tossed_ - heads_,
            .dt = dt_
        };
        stats.speed = CalcSpeed(stats.tossed, stats.dt);
        return stats;
    }

    static BenchmarkStats MakeTossedTails(BigInt tossed_, BigInt tails_, Clock::duration dt_) {
        BenchmarkStats stats {
            .tossed = tossed_,
            .heads = tossed_ - tails_,
            .tails = tails_,
            .dt = dt_
        };
        stats.speed = CalcSpeed(stats.tossed, stats.dt);
        return stats;
    }

    static TFlipsPerSec CalcSpeed(BigInt tossed, Clock::duration dt) {
        constexpr BigInt denominator = std::ratio_multiply<
            std::tera,
            Clock::duration::period
        >::type::num;

        double flipsPerDuration = static_cast<double>(tossed) / dt.count();
        TFlipsPerSec teraFlipsPerSecond = flipsPerDuration / denominator;

        return teraFlipsPerSecond;
    }
};

static void cpuBenchmark() {
    constexpr BigInt AIM = TARGET_FLIPS;
    constexpr BigInt STEP = AIM >> 1;
    constexpr BigInt START = STEP;

    for (BigInt n = START; n <= AIM; n += STEP) {
        std::cout << prettifyBigInt(n) << " rounds" << std::endl;
        Experiment experiment;
        auto dt = measure([&] { experiment.spin(n); });

        auto stats = BenchmarkStats::MakeTossedHeads(n, experiment.heads, dt);
        stats.print();
    };
}

static void cpuMiner() {
    constexpr size_t MAX_DIGITS_AFTER_COMMA = std::numeric_limits<uint64_t>::digits10;

    std::ofstream file("mined coins.txt", std::ios::trunc);
    StreamOverdub out(file, std::cout);

    Experiment experiment;

    const auto reportSuccess = [&out, &experiment](size_t digitsAfterComma) -> bool {
        Decimal headsRough = calcPercent(experiment.heads, experiment.tossed, digitsAfterComma);
        Decimal tailsRough = calcPercent(experiment.getTails(), experiment.tossed, digitsAfterComma);

        Decimal headsDetailed = calcPercent(experiment.heads, experiment.tossed, MAX_DIGITS_AFTER_COMMA);
        Decimal tailsDetailed = calcPercent(experiment.getTails(), experiment.tossed, MAX_DIGITS_AFTER_COMMA);

        if (headsRough.isHalf() || tailsRough.isHalf()) {
            out << "Tossed: " << prettifyBigInt(experiment.tossed) << std::endl;
            out << " Heads: " << prettifyBigInt(experiment.heads) << ", " << headsDetailed.toString() << std::endl;
            out << " Tails: " << prettifyBigInt(experiment.getTails()) << ", " << tailsDetailed.toString() << std::endl;
            out << "  Time: " << prettyDuration(experiment.timePassed) << std::endl << std::endl;
            out.flush();
            return true;
        }

        return false;
        };

    constexpr BigInt MIN_SPIN_STEP = SIMD_BATCH_BITS;
    constexpr BigInt MAX_SPIN_STEP = 4294967296;
    size_t step = MIN_SPIN_STEP;

    for (size_t digitsAfterComma = 1; ; ++digitsAfterComma) {
        out << "precision: " << digitsAfterComma << '\n';

        if (reportSuccess(digitsAfterComma)) {
            continue;
        }

        while (true) {
            step = experiment.tossed < step ? step : std::min(step * 2, MAX_SPIN_STEP);
            experiment.spin(step);
            if (reportSuccess(digitsAfterComma)) {
                break;
            }
        }
    }
}

static std::vector<char> readFile(const char* p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), {});
}

static_assert(sizeof(GpuResults) == 8);
static_assert(offsetof(GpuResults, heads) == 0);

static void gpuBenchmark() {
    VkApplicationInfo ai{ VK_STRUCTURE_TYPE_APPLICATION_INFO }; ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &ai;
    VkInstance inst; VK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n); vkEnumeratePhysicalDevices(inst, &n, pds.data());
    VkPhysicalDevice pd = pds.front();
    for (auto d : pds) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p); if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = d; break; } }
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    VkPhysicalDeviceFeatures feats; vkGetPhysicalDeviceFeatures(pd, &feats);
    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
    uint32_t qi = 0; for (uint32_t i = 0; i < qn; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qi = i; break; }
    float pr = 1.f; VkDeviceQueueCreateInfo qci{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO }; qci.queueFamilyIndex = qi; qci.queueCount = 1; qci.pQueuePriorities = &pr;
    VkPhysicalDeviceFeatures en{}; en.shaderInt64 = feats.shaderInt64;
    VkPhysicalDeviceVulkan12Features en12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES }; en12.shaderBufferInt64Atomics = VK_TRUE;
    VkDeviceCreateInfo dci{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO }; dci.pNext = &en12; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.pEnabledFeatures = &en;
    VkDevice dev; VK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qi, 0, &q);

    VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO }; bci.size = sizeof(GpuResults); bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf; VK(vkCreateBuffer(dev, &bci, nullptr, &buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, buf, &mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint32_t mt = 0; for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { mt = i; break; }
    VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO }; mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
    VkDeviceMemory mem; VK(vkAllocateMemory(dev, &mai, nullptr, &mem)); VK(vkBindBufferMemory(dev, buf, mem, 0));
    GpuResults* mapped; VK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void**)&mapped));
    *mapped = {}; // the shader only adds, so the counter must start at zero

    VkDescriptorSetLayoutBinding b{}; b.binding = 0; b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b.descriptorCount = 1; b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dlci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO }; dlci.bindingCount = 1; dlci.pBindings = &b;
    VkDescriptorSetLayout dsl; VK(vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsl));
    VkPushConstantRange pcr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, 8 };
    VkPipelineLayoutCreateInfo plci{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO }; plci.setLayoutCount = 1; plci.pSetLayouts = &dsl; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; VK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));
    VkDescriptorPoolSize ps{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
    VkDescriptorPoolCreateInfo dpci{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO }; dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
    VkDescriptorPool dp; VK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO }; dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds; VK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    VkDescriptorBufferInfo dbi{ buf, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet w{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET }; w.dstSet = ds; w.descriptorCount = 1; w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &dbi; vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    VkCommandPoolCreateInfo cpci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO }; cpci.queueFamilyIndex = qi; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cp; VK(vkCreateCommandPool(dev, &cpci, nullptr, &cp));
    VkCommandBufferAllocateInfo cbai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO }; cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb; VK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    auto code = readFile("toss_coins.comp.spv");
    VkShaderModuleCreateInfo smci{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO }; smci.codeSize = code.size(); smci.pCode = (const uint32_t*)code.data();
    VkShaderModule sm; VK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
    VkComputePipelineCreateInfo cpi{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO }; cpi.layout = pl;
    cpi.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr };
    VkPipeline pipe; VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe));

    uint32_t pc = { 0x1234567u + (uint32_t)std::random_device{}() * 7919u + (uint32_t)104729u };
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkMemoryBarrier toHost{ VK_STRUCTURE_TYPE_MEMORY_BARRIER }; toHost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO }; si.commandBufferCount = 1; si.pCommandBuffers = &cb;

    // fixed split: the GPU is roughly 13 times faster, so the CPU gets 1/16 of the groups
    constexpr uint64_t FLIPS_PER_GROUP = uint64_t(GROUP_THREADS) * SHADER_ITERS * BITS_PER_ITER;
    constexpr uint64_t CPU_GROUPS = 1 * GROUPS / 16;
    constexpr uint64_t GPU_GROUPS = GROUPS - CPU_GROUPS;
    constexpr uint64_t CPU_FLIPS = CPU_GROUPS * FLIPS_PER_GROUP;
    constexpr uint64_t GPU_FLIPS = GPU_GROUPS * FLIPS_PER_GROUP;
    static_assert(CPU_FLIPS + GPU_FLIPS == TARGET_FLIPS);
    static_assert(CPU_FLIPS % SIMD_BATCH_BITS == 0);

    VK(vkResetCommandBuffer(cb, 0));
    VK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &pc);
    vkCmdDispatch(cb, GPU_GROUPS, 1, 1);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &toHost, 0, nullptr, 0, nullptr);
    VK(vkEndCommandBuffer(cb));

    constexpr uint64_t tossed = TARGET_FLIPS;
    std::cout << prettifyBigInt(tossed) << " rounds" << std::endl;

    Experiment cpu;
    auto dt = measure([&]() {
        VK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));

        std::future<void> cpuJob;
        if constexpr (CPU_FLIPS) {
            cpuJob = std::async(std::launch::async, [&cpu] { cpu.spin(CPU_FLIPS); });
        }

        VK(vkQueueWaitIdle(q));

        if constexpr (CPU_FLIPS) {
            cpuJob.get();
        }
    });

    const uint64_t heads = mapped->heads + cpu.heads;
    auto stats = BenchmarkStats::MakeTossedHeads(tossed, heads, dt);
    stats.cpuDt = cpu.timePassed;
    stats.print();
}

int main()
{
    cpuBenchmark();
    //cpuMiner();
    gpuBenchmark();

    return 0;
}
