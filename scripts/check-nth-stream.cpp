#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "llama.h"
#include "../Shared/QwenPartition.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool valid, const char *message) {
    if (!valid) throw std::runtime_error(message);
}

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

struct Sample {
    std::vector<llama_token> prompt;
    std::vector<llama_token> greedy;
    std::vector<float> logits;
    llama_neth_stream_stats stream{};
    double decode_seconds = 0;
};

Sample generate(const char *path, bool streamed, bool gpu, bool direct, const char *profile = nullptr, float share = 0) {
    const llama_model_tensor_buft_override experts[] = {
        {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr},
    };
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = gpu ? 999 : 0;
    model_params.load_mode = streamed ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    model_params.use_extra_bufts = false;
    model_params.no_host = true;
    if (streamed) {
        model_params.neth_stream_weights = 512ull * 1024 * 1024;
        model_params.neth_stream_direct_io = direct;
        model_params.neth_stream_read_depth = 2;
        model_params.lazy_mode = LLAMA_LAZY_MODE_ON;
        if (gpu) model_params.tensor_buft_overrides = experts;
    }
    Model model(llama_model_load_from_file(path, model_params), llama_model_free);
    require(model != nullptr, "MoE fixture failed to load");

    auto params = llama_context_default_params();
    params.n_ctx = 256;
    params.n_batch = params.n_ubatch = params.n_outputs_max = 1;
    params.n_threads = params.n_threads_batch = 2;
    params.offload_kqv = params.op_offload = gpu;
    params.moe_cache_size = streamed && gpu ? (profile || share > 0 ? 44 * 1024 : 2 * 1024 * 1024) : 0;
    params.moe_cache_cpu_share = share;
    params.neth_stream_profile_file = profile;
    params.neth_stream_predict = profile != nullptr;
    Context ctx(llama_init_from_model(model.get(), params), llama_free);
    require(ctx != nullptr, "MoE context failed to load");

    const auto *vocab = llama_model_get_vocab(model.get());
    const std::string prompt = "The quick brown fox crossed the garden.";
    Sample result;
    result.prompt.resize(128);
    const auto n = llama_tokenize(vocab, prompt.data(), prompt.size(), result.prompt.data(),
                                 result.prompt.size(), true, true);
    require(n > 0, "Fixture tokenization failed");
    result.prompt.resize(n);
    auto *memory = llama_get_memory(ctx.get());
    require(memory != nullptr, "Fixture context has no memory");

    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    require(batch != nullptr, "Fixture batch allocation failed");
    llama_pos position = 0;
    auto decode = [&](llama_token token) {
        llama_batch_ext_clear(batch.get());
        require(neth::add_token(batch.get(), token, position++, true), "Fixture batch failed");
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "Fixture decode failed");
        llama_synchronize(ctx.get());
    };
    for (auto token : result.prompt) decode(token);
    const int count = llama_vocab_n_tokens(vocab);
    const auto started = std::chrono::steady_clock::now();
    for (int i = 0; i < 12; ++i) {
        const auto *logits = llama_get_logits_ith(ctx.get(), -1);
        require(logits != nullptr, "Fixture read returned no logits");
        result.logits.insert(result.logits.end(), logits, logits + count);
        const auto token = llama_token(std::max_element(logits, logits + count) - logits);
        result.greedy.push_back(token);
        decode(token);
    }
    result.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    llama_neth_stream_read(ctx.get(), &result.stream);
    llama_neth_stream_save(ctx.get());
    return result;
}

void compare(const Sample &baseline, const Sample &streamed, const char *name) {
    require(baseline.prompt == streamed.prompt, "Tokenizer parity failed");
    require(baseline.greedy == streamed.greedy, "Greedy token parity failed");
    require(baseline.logits.size() == streamed.logits.size(), "Logit count mismatch");
    double max_error = 0;
    for (size_t i = 0; i < baseline.logits.size(); ++i) {
        const auto error = std::abs(double(baseline.logits[i]) - streamed.logits[i]);
        require(std::isfinite(error), "Non-finite logit");
        max_error = std::max(max_error, error);
    }
    require(max_error <= 0.01, "Logit tolerance exceeded");
    std::printf("%s: %zu tokens, %zu logits, max abs delta %.8g, %llu hits, %llu misses, %llu direct bytes, %llu mapped bytes\n",
                name, streamed.greedy.size(), streamed.logits.size(), max_error,
                (unsigned long long) streamed.stream.hits, (unsigned long long) streamed.stream.misses,
                (unsigned long long) streamed.stream.read_bytes, (unsigned long long) streamed.stream.mapped_bytes);
    const auto & s = streamed.stream;
    std::printf("  %.2f tok/s, %.3f ms Metal compute, %.3f ms storage wait, %llu CPU expert misses\n",
                streamed.greedy.size()/streamed.decode_seconds, s.gpu_compute_us/1000.0,
                s.storage_wait_us/1000.0, (unsigned long long) s.cpu_experts);
    if (s.requested_bytes) {
        require(s.hit_bytes <= s.requested_bytes && s.lru_hit_bytes <= s.requested_bytes, "Byte counters are inconsistent");
        std::printf("  byte hit rate %.2f%% hybrid / %.2f%% shadow LRU, evictions %llu, profile %s, prefetch %llu/%llu bytes used/read\n",
                    100.0*s.hit_bytes/s.requested_bytes, 100.0*s.lru_hit_bytes/s.requested_bytes,
                    (unsigned long long) s.evictions, s.profile_restored ? "restored" : "cold",
                    (unsigned long long) s.prefetch_used_bytes, (unsigned long long) s.prefetch_bytes);
    }
}
std::vector<float> iq2_experts(ggml_backend_dev_t device) {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_dev_init(device, nullptr), ggml_backend_free);
    require(backend != nullptr, "Cannot initialize compute backend");
    const ggml_init_params params{ 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    require(ctx != nullptr, "Cannot initialize IQ2 fixture context");
    auto *weights = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_IQ2_XXS, 256, 32, 4);
    auto *input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 256, 1, 1);
    auto *ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 1);
    auto *out = ggml_mul_mat_id(ctx.get(), weights, input, ids);
    if (!ggml_backend_supports_op(backend.get(), out)) return {};
    auto *graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    require(buffer != nullptr, "Cannot allocate IQ2 fixture");
    std::vector<uint8_t> packed(ggml_nbytes(weights), 0);
    const size_t block = ggml_type_size(GGML_TYPE_IQ2_XXS);
    for (size_t i = 0; i < packed.size(); i += block) {
        const ggml_fp16_t scale = ggml_fp32_to_fp16(0.01f + 0.002f*float((i/block)%7));
        std::memcpy(packed.data() + i, &scale, sizeof(scale));
    }
    std::vector<float> in(256);
    for (size_t i = 0; i < in.size(); ++i) in[i] = float(int(i%17) - 8)/17.0f;
    const int32_t selected[] = { 1, 3 };
    ggml_backend_tensor_set(weights, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(input, in.data(), 0, in.size()*sizeof(float));
    ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
    require(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS, "IQ2 expert compute failed");
    std::vector<float> output(ggml_nelements(out));
    ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
    return output;
}

bool compare_iq2(ggml_backend_dev_t accelerator) {
    const auto gpu = iq2_experts(accelerator);
    if (gpu.empty()) {
        std::puts("Quantized expert execution skipped: the accelerator exposes no IQ2_XXS routed matmul.");
        return false;
    }
    const auto cpu = iq2_experts(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    require(cpu.size() == gpu.size(), "IQ2 expert output shape differs");
    double max_error = 0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        const double error = std::abs(double(cpu[i]) - gpu[i]);
        require(std::isfinite(error), "Non-finite IQ2 result");
        max_error = std::max(max_error, error);
    }
    require(max_error <= 0.005 && std::any_of(cpu.begin(), cpu.end(), [](float x) { return std::abs(x) > 0.001; }),
            "IQ2 expert kernel parity failed");
    std::printf("IQ2_XXS routed matmul: %zu outputs, max abs delta %.8g\n", gpu.size(), max_error);
    return true;
}

void check_metal_staging(ggml_backend_dev_t device) {
    const auto reg = ggml_backend_dev_backend_reg(device);
    auto enable = reinterpret_cast<void (*)(ggml_backend_t)>(ggml_backend_reg_get_proc_address(reg, "neth_metal_timing_enable"));
    if (!enable) return;
    auto create = reinterpret_cast<void * (*)(ggml_backend_t, void *, size_t)>(
        ggml_backend_reg_get_proc_address(reg, "neth_metal_staging_create"));
    auto copy = reinterpret_cast<bool (*)(ggml_backend_t, void *, ggml_tensor *, size_t, size_t, size_t)>(
        ggml_backend_reg_get_proc_address(reg, "neth_metal_staging_copy"));
    auto release = reinterpret_cast<void (*)(void *)>(ggml_backend_reg_get_proc_address(reg, "neth_metal_staging_free"));
    auto timing = reinterpret_cast<uint64_t (*)(ggml_backend_t)>(ggml_backend_reg_get_proc_address(reg, "neth_metal_compute_us"));
    require(create && copy && release && timing, "Metal staging API incomplete");

    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_dev_init(device, nullptr), ggml_backend_free);
    require(backend != nullptr, "Cannot initialize Metal staging backend");
    enable(backend.get());

    const ggml_init_params params{16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    auto *a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4096);
    auto *b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4096);
    auto *out = ggml_add(ctx.get(), a, b);
    auto *graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    require(buffer != nullptr, "Cannot allocate Metal smoke tensors");

    constexpr size_t alignment = 65536;
    void *raw = nullptr;
    require(posix_memalign(&raw, alignment, alignment) == 0, "Cannot allocate page-aligned shared staging memory");
    std::unique_ptr<void, decltype(&std::free)> memory(raw, std::free);
    auto *values = static_cast<float *>(raw);
    std::fill_n(values, 4096, 1.0f);
    std::fill_n(values + 4096, 4096, 2.0f);
    std::unique_ptr<void, decltype(release)> staging(create(backend.get(), raw, alignment), release);
    require(staging != nullptr, "Metal rejected the shared staging buffer");
    const bool copied_a = copy(backend.get(), staging.get(), a, 0, 0, ggml_nbytes(a));
    const bool copied_b = copy(backend.get(), staging.get(), b, ggml_nbytes(a), 0, ggml_nbytes(b));
    ggml_backend_synchronize(backend.get());
    require(copied_a && copied_b, "Shared Metal staging upload failed");
    require(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS, "Metal compute smoke failed");
    float result[4096];
    ggml_backend_tensor_get(out, result, 0, sizeof(result));
    require(std::all_of(std::begin(result), std::end(result), [](float x) { return x == 3.0f; }),
            "Metal shared staging changed the transferred values");
    std::printf("Metal shared staging: 8192 inputs, 4096 exact outputs, %llu us of measured GPU compute\n",
                (unsigned long long) timing(backend.get()));
}

}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) return 2;
    try {
        llama_backend_init();
        ggml_backend_load_all();
        compare(generate(argv[1], false, false, false), generate(argv[1], true, false, false), "CPU mmap");
        auto accelerator = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        if (!accelerator) accelerator = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (accelerator) {
            std::printf("Accelerator: %s\n", ggml_backend_dev_description(accelerator));
            check_metal_staging(accelerator);
            if (!compare_iq2(accelerator)) return 0;
            const auto reference = generate(argv[1], false, true, false);
            const auto mapped = generate(argv[1], true, true, false);
            require(mapped.stream.hits && mapped.stream.misses && mapped.stream.mapped_bytes, "Mapped expert cache did not execute");
            compare(reference, mapped, "GPU bounded mmap cache");
            const auto uncached = generate(argv[1], true, true, true);
            require(uncached.stream.direct && uncached.stream.read_bytes, "Direct expert reads did not execute");
            compare(reference, uncached, "GPU bounded direct cache");
            const auto hybrid = generate(argv[1], true, true, true, nullptr, 0.25f);
            require(hybrid.stream.cpu_experts > 0, "Hybrid cache did not use CPU fallback");
            compare(reference, hybrid, "Hybrid routed CPU and GPU");
            if (argc == 3) {
                require(!std::ifstream(argv[2]).good(), "Use an unused path for the test profile");
                const auto cold = generate(argv[1], true, true, true, argv[2]);
                require(!cold.stream.profile_restored && cold.stream.evictions > 0, "Cold constrained cache did not evict");
                compare(reference, cold, "Constrained hybrid, cold profile");
                const auto warm = generate(argv[1], true, true, true, argv[2]);
                require(warm.stream.profile_restored, "Activation profile was not restored");
                compare(reference, warm, "Constrained hybrid, restored profile");
                std::remove(argv[2]);
            }
        } else {
            std::puts("GPU cache test skipped because the host has no GPU backend.");
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
