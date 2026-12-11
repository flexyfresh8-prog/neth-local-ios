#include "NethRuntime.h"

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <os/proc.h>
#include <mach/mach.h>
#endif

#if __has_include(<llama/llama.h>)
#include <llama/llama.h>
#include <llama/ggml-backend.h>
#include <llama/mtmd.h>
#include <llama/mtmd-helper.h>
#else
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#endif
#include "../Shared/QwenPartition.hpp"

struct NLCancel {
    std::atomic<bool> requested{false};
};

struct NLWarmPrompt {
    std::vector<llama_token> tokens;
    std::vector<uint8_t> recurrent;
};

struct NLRuntime {
    llama_model *model = nullptr;
    llama_context *context = nullptr;
    mtmd_context *vision = nullptr;
    std::string projector;
    bool qwen = false;
    bool qwen4 = false;
    bool metal = false;
    size_t stream_budget = 0;
    size_t peak = 0;
    int32_t windows_layers = 0;
    int32_t cache = 3;
    NLWarmPrompt warm;

    ~NLRuntime() {
        if (vision) mtmd_free(vision);
        if (context) llama_free(context);
        if (model) llama_model_free(model);
    }
};

size_t nl_available_memory() {
#ifdef __APPLE__
    return os_proc_available_memory();
#else
    return 0;
#endif
}

size_t nl_physical_footprint() {
#ifdef __APPLE__
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count)
        == KERN_SUCCESS ? info.phys_footprint : 0;
#else
    return 0;
#endif
}

NLCancel *nl_cancel_create() { return new NLCancel; }
void nl_cancel_request(NLCancel *cancel) { cancel->requested.store(true); }
bool nl_cancel_requested(const NLCancel *cancel) { return cancel->requested.load(); }
void nl_cancel_free(NLCancel *cancel) { delete cancel; }

static bool stopped(void *cancel) {
    return nl_cancel_requested(static_cast<NLCancel *>(cancel));
}

static bool loading(float, void *cancel) {
    return !stopped(cancel);
}

static void report(char *error, size_t size, const char *message) {
    if (size) std::snprintf(error, size, "%s", message);
}

static int32_t threads() {
    return static_cast<int32_t>(std::clamp(std::thread::hardware_concurrency(), 2u, 4u));
}

static NLRuntime *open_runtime(const char *model_path, int32_t context, bool metal, int32_t cache,
                              int32_t windows_layers, NLCancel *cancel, char *error, size_t error_size,
                              const NLStreamOptions *stream = nullptr) {
    static std::once_flag backend;
    std::call_once(backend, [] {
        llama_backend_init();
        ggml_backend_load_all();
    });
    if (stopped(cancel)) return nullptr;

    auto runtime = std::make_unique<NLRuntime>();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = metal ? 999 : 0;
    model_params.neth_partition = -windows_layers;
    model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
    model_params.progress_callback = loading;
    model_params.progress_callback_user_data = cancel;
    constexpr size_t mib = 1024 * 1024;
    constexpr size_t compute_reserve = 448 * mib;
    struct LoadState {
        NLCancel *cancel;
        const NLStreamOptions *options;
        NLRuntime *runtime;
        bool memory_stop = false;
    } load{cancel, stream, runtime.get()};
    size_t expert_cache = 0;
    const llama_model_tensor_buft_override experts[] = {
        {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr},
    };
    if (stream) {
        const size_t cap = size_t(std::clamp(stream->budget_mib, 1024, 6144)) * mib;
        const size_t current = nl_physical_footprint();
        const size_t headroom = nl_available_memory();
#ifdef __APPLE__
        if (headroom == 0) {
            report(error, error_size, "iPadOS reports no memory available for Extreme Offload.");
            return nullptr;
        }
#endif
        runtime->stream_budget = headroom ? std::min(cap, current + headroom) : cap;
        if (metal && !llama_supports_gpu_offload()) {
            report(error, error_size, "Metal is unavailable. Switch to the CPU mapped fallback.");
            return nullptr;
        }
        const size_t reserved = compute_reserve + current;
        if (runtime->stream_budget <= reserved + 192 * mib) {
            report(error, error_size, "The device reports too little free application memory for Extreme Offload.");
            return nullptr;
        }
        const size_t remaining = runtime->stream_budget - reserved;
        expert_cache = metal ? std::min(size_t(std::clamp(stream->cache_mib, 64, 1536)) * mib, remaining / 3) : 0;
        model_params.neth_stream_weights = remaining - expert_cache;
        model_params.neth_stream_direct_io = stream->direct;
        model_params.neth_stream_read_depth = std::clamp(stream->read_depth, 1, 8);
        model_params.lazy_mode = LLAMA_LAZY_MODE_ON;
        model_params.use_extra_bufts = false;
        model_params.no_host = true;
        model_params.load_mtp = false;
        if (metal) model_params.tensor_buft_overrides = experts;
        model_params.progress_callback_user_data = &load;
        model_params.progress_callback = [](float fraction, void *data) {
            auto &state = *static_cast<LoadState *>(data);
            if (stopped(state.cancel)) return false;
            const size_t footprint = nl_physical_footprint();
            state.runtime->peak = std::max(state.runtime->peak, footprint);
            if (footprint && footprint + 192 * mib > state.runtime->stream_budget) {
                state.memory_stop = true;
                return false;
            }
            if (state.options->loading) state.options->loading(fraction, state.options->user);
            return true;
        };
    }
    runtime->model = llama_model_load_from_file(model_path, model_params);
    if (stopped(cancel)) return nullptr;
    if (!runtime->model) {
        report(error, error_size, load.memory_stop ? "Extreme Offload stopped before reaching the memory budget." :
               stream ? "Could not load the streaming GGUF. Check all shards and the memory budget." :
               "The engine could not load this GGUF.");
        return nullptr;
    }
    if (llama_model_has_encoder(runtime->model)) {
        report(error, error_size, "This app uses GGUF models with a text decoder.");
        return nullptr;
    }

    char arch[32] = {};
    llama_model_meta_val_str(runtime->model, "general.architecture", arch, sizeof(arch));
    const bool qwen4 = std::strcmp(arch, "qwen4exp") == 0;
    if (qwen4 && !stream) {
        report(error, error_size, "Enable Extreme Offload Mode for Qwen4.");
        return nullptr;
    }
    runtime->qwen4 = qwen4;
    runtime->qwen = qwen4 || std::strcmp(arch, "qwen35") == 0 || std::strcmp(arch, "qwen35moe") == 0;
    runtime->metal = metal;
    runtime->windows_layers = windows_layers;
    if (windows_layers && (std::strcmp(arch, "qwen35") != 0 ||
        llama_model_n_layer(runtime->model) != neth::layers || llama_model_n_embd(runtime->model) != neth::width)) {
        report(error, error_size, "Shared compute needs the bundled Qwen3.5 4B model.");
        return nullptr;
    }
    auto params = llama_context_default_params();
    params.n_batch = 128;
    params.n_ubatch = 128;
    params.n_outputs_max = 1;
    params.n_threads = threads();
    params.n_threads_batch = threads();
    params.offload_kqv = metal;
    params.op_offload = metal;
    if (stream) {
        params.n_threads = params.n_threads_batch = std::clamp(stream->threads, 1, 8);
        params.moe_cache_size = expert_cache;
        params.moe_cache_cpu_share = metal && stream->hybrid ? 0.25f : 0.0f;
        params.neth_stream_profile_file = stream->profile_path;
        params.neth_stream_predict = stream->predict && stream->direct;

        int32_t window = std::clamp(context, 256, 4096);
        const auto batch = std::clamp(stream->batch, 1, 8);
        for (; window >= 256 && !stopped(cancel); window /= 2) {
            params.n_ctx = window;
            for (int ubatch = batch; ubatch >= 1 && !stopped(cancel); ubatch /= 2) {
                params.n_batch = params.n_ubatch = ubatch;
                const int preferred = cache == 0 ? 2 : cache;
                for (const int precision : {preferred, 3}) {
                    auto candidate = params;
                    if (precision != 3) {
                        candidate.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                        candidate.type_k = candidate.type_v = precision == 1 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
                    }
                    runtime->context = llama_init_from_model(runtime->model, candidate);
                    if (runtime->context) {
                        const auto footprint = nl_physical_footprint();
                        runtime->peak = std::max(runtime->peak, footprint);
                        if (!footprint || footprint + 96 * mib < runtime->stream_budget) {
                            runtime->cache = precision;
                            return runtime.release();
                        }
                        llama_free(runtime->context);
                        runtime->context = nullptr;
                    }
                    if (precision == 3 && preferred == 3) break;
                }
            }
        }
        report(error, error_size, "Extreme Offload could not fit the context and expert cache. Try a lower batch, smaller cache, or CPU mapped fallback.");
        return nullptr;
    }
    const auto available = nl_available_memory();
    constexpr size_t working_reserve = 268435456;
    // The Qwen3.5 4B checkpoint uses 32 KiB/token in F16 across its attention layers.
    const auto is_qwen_4b = runtime->qwen && llama_model_n_params(runtime->model) < 5'000'000'000ULL;
    const auto local_layers = neth::layers - windows_layers;
    const auto local_bytes = [&](size_t full) { return full * local_layers / neth::layers; };
    const size_t full_cache_per_token = is_qwen_4b ? local_bytes(32768) : 131072;
    const int32_t trained = llama_model_n_ctx_train(runtime->model);
    const int32_t start_window = trained > 0 ? std::min(context, trained) : context;
    const auto fits = [&](size_t bytes) {
        #ifdef __APPLE__
        return available > working_reserve + bytes;
        #else
        return !available || available > working_reserve + bytes;
        #endif
    };
    for (int32_t window = start_window; !stopped(cancel); window /= 2) {
        params.n_ctx = window;
        if (is_qwen_4b && cache != 3) {
            const int32_t preferred = cache != 0 ? cache : window >= 32768 ? 1 : window >= 4096 ? 2 : 3;
            for (int32_t mode = preferred; mode >= 1 && mode <= 2; --mode) {
                if (mode != preferred && cache != 0) break;
                if (!fits(size_t(window) * local_bytes(mode == 1 ? 9216 : 17408))) continue;
                auto small_cache = params;
                small_cache.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                small_cache.type_k = small_cache.type_v = mode == 1 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
                if (stopped(cancel)) return nullptr;
                runtime->context = llama_init_from_model(runtime->model, small_cache);
                if (runtime->context) {
                    runtime->cache = mode;
                    break;
                }
            }
            if (runtime->context) break;
        }
        if (stopped(cancel)) return nullptr;
        if (window <= 512 || fits(size_t(window) * full_cache_per_token)) {
            runtime->context = llama_init_from_model(runtime->model, params);
            if (runtime->context) break;
        }
        if (window <= 512) break;
    }
    if (stopped(cancel)) return nullptr;
    if (!runtime->context) {
        report(error, error_size, "The engine could not allocate the context. Try a smaller context or CPU mode.");
        return nullptr;
    }
    return runtime.release();
}

NLRuntime *nl_open(const char *model_path, int32_t context, bool metal, int32_t cache,
                  NLCancel *cancel, char *error, size_t error_size) {
    return open_runtime(model_path, context, metal, cache, 0, cancel, error, error_size);
}

NLRuntime *nl_open_stream(const char *model_path, int32_t context, bool metal, int32_t cache,
                          const NLStreamOptions *options, NLCancel *cancel, char *error, size_t error_size) {
    if (!options) return nullptr;
    return open_runtime(model_path, context, metal, cache, 0, cancel, error, error_size, options);
}

NLRuntime *nl_open_shared(const char *model_path, int32_t context, bool metal, int32_t cache,
                         int32_t windows_layers, NLCancel *cancel, char *error, size_t error_size) {
    if (!neth::supported_prefix(windows_layers)) {
        report(error, error_size, "Choose 4, 8, 12, or 16 Windows layers.");
        return nullptr;
    }
    return open_runtime(model_path, std::min(context, neth::shared_context_limit), metal, cache,
                        windows_layers, cancel, error, error_size);
}

void nl_close(NLRuntime *runtime) { delete runtime; }
int32_t nl_context_window(const NLRuntime *runtime) { return llama_n_ctx_seq(runtime->context); }
int32_t nl_context_cache(const NLRuntime *runtime) { return runtime->cache; }

void nl_forget_prompt(NLRuntime *runtime) {
    runtime->warm = {};
}

static void clear_context(NLRuntime *runtime) {
    nl_forget_prompt(runtime);
    llama_synchronize(runtime->context);
    llama_memory_clear(llama_get_memory(runtime->context), true);
}

static bool has_headroom(size_t bytes) {
#ifdef __APPLE__
    return nl_available_memory() > bytes + 96 * 1024 * 1024;
#else
    (void)bytes;
    return true;
#endif
}

// Keep the full attention cache in the context. Save only the recurrent tensors
// needed to rewind to the boundary before per-turn references and assistant output.
static constexpr auto recurrent_only = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
static constexpr size_t minimum_warm_tokens = 256;
static constexpr size_t minimum_disk_tokens = 1024;

static bool rewind_prompt(NLRuntime &runtime) {
    const auto &warm = runtime.warm;
    if (warm.tokens.empty() || warm.recurrent.empty()) return false;
    auto *context = runtime.context;
    auto *memory = llama_get_memory(context);
    const auto end = static_cast<llama_pos>(warm.tokens.size());
    if (llama_memory_seq_pos_max(memory, 0) < end - 1) return false;
    return llama_state_seq_set_data_ext(context, warm.recurrent.data(), warm.recurrent.size(), 0, recurrent_only)
               == warm.recurrent.size()
        && llama_memory_seq_rm(memory, 0, end, -1)
        && llama_memory_seq_pos_max(memory, 0) == end - 1;
}

static void remember_prompt(NLRuntime &runtime, const std::vector<llama_token> &tokens, size_t count) {
    const auto size = llama_state_seq_get_size_ext(runtime.context, 0, recurrent_only);
    if (!size || (runtime.warm.recurrent.capacity() < size && !has_headroom(size))) return;
    try {
        auto &warm = runtime.warm;
        warm.recurrent.resize(size);
        if (llama_state_seq_get_data_ext(runtime.context, warm.recurrent.data(), size, 0, recurrent_only) != size) {
            warm = {};
            return;
        }
        warm.tokens.assign(tokens.begin(), tokens.begin() + count);
    } catch (const std::bad_alloc &) {
        runtime.warm = {};
    }
}

struct CheckpointMatch {
    size_t tokens = 0;
    size_t bytes = 0;
};

static CheckpointMatch matching_checkpoint(const char *path, const std::vector<llama_token> &prompt,
                                           size_t stable_count) {
    if (!path || stable_count < minimum_disk_tokens) return {};
    const auto close = [](std::FILE *file) { std::fclose(file); };
    std::unique_ptr<std::FILE, decltype(close)> file(std::fopen(path, "rb"), close);
    if (!file) return {};

    // b12549 writes magic, version, token count and token IDs before the tensors.
    // Read that prefix first, so a prompt mismatch never loads the tensor data.
    uint32_t header[3];
    if (std::fread(header, sizeof(uint32_t), 3, file.get()) != 3 || header[0] != LLAMA_STATE_SEQ_MAGIC
        || header[1] != LLAMA_STATE_SEQ_VERSION || header[2] < minimum_disk_tokens || header[2] > stable_count) {
        return {};
    }
    size_t offset = 0;
    const size_t count = header[2];
    while (offset < count) {
        llama_token ids[512];
        const size_t length = std::min(count - offset, size_t{512});
        if (std::fread(ids, sizeof(llama_token), length, file.get()) != length
            || !std::equal(ids, ids + length, prompt.begin() + offset)) return {};
        offset += length;
    }
    if (std::fseek(file.get(), 0, SEEK_END) != 0) return {};
    const auto bytes = std::ftell(file.get());
    if (bytes <= static_cast<long>(sizeof(header) + count * sizeof(llama_token))) return {};
    return {count, static_cast<size_t>(bytes)};
}

size_t nl_save_prompt(NLRuntime *runtime, const char *path, const char *temporary_path, size_t byte_limit) {
    if (!path || !temporary_path || runtime->warm.tokens.size() < minimum_disk_tokens) return 0;
    const auto &tokens = runtime->warm.tokens;
    const auto existing = matching_checkpoint(path, tokens, tokens.size());
    if (existing.tokens == tokens.size()) return existing.bytes;
    if (!rewind_prompt(*runtime)) {
        nl_forget_prompt(runtime);
        return 0;
    }
    const auto bytes = llama_state_seq_get_size(runtime->context, 0) + tokens.size() * sizeof(llama_token)
        + 3 * sizeof(uint32_t);
    // The upstream reader/writer stages one tensor range at a time, not the full state.
    if (bytes > byte_limit || !has_headroom(bytes / 8)) return 0;
    const auto written = llama_state_seq_save_file(runtime->context, temporary_path, 0, tokens.data(), tokens.size());
    const auto checked = written ? matching_checkpoint(temporary_path, tokens, tokens.size()) : CheckpointMatch{};
    if (checked.bytes == written && written && std::rename(temporary_path, path) == 0) return written;
    std::remove(temporary_path);
    return 0;
}

static void qwen_reference(std::string &prompt, const char *reference) {
    if (!reference || !*reference) return;
    prompt += "<|im_start|>system\n";
    prompt += reference;
    prompt += "<|im_end|>\n";
}

static void qwen_history(std::string &prompt, const NLMessage *messages, size_t first, size_t count, size_t picture) {
    for (size_t i = first; i < count; ++i) {
        if (i != first) prompt += '\n';
        std::string text = messages[i].text;
        prompt += "<|im_start|>";
        prompt += messages[i].role;
        prompt += '\n';
        if (i == picture) {
            prompt += mtmd_default_marker();
            prompt += '\n';
        }
        if (std::strcmp(messages[i].role, "assistant") == 0) {
            const auto end = text.find("</think>");
            if (end != std::string::npos) text.erase(0, end + std::strlen("</think>"));
            else if (text.rfind("<think>", 0) == 0) text.clear();
            const auto answer = text.find_first_not_of("\n");
            text = answer == std::string::npos ? "" : text.substr(answer);
        }
        prompt += text;
        prompt += "<|im_end|>";
    }
}

static void qwen_assistant(std::string &prompt, bool thinking, const std::string &prefix) {
    prompt += "<|im_start|>assistant\n<think>\n";
    if (!thinking) prompt += "\n</think>\n\n";
    prompt += prefix;
}

static std::string qwen4_prompt(const NLMessage *messages, size_t first, size_t count,
                                const char *reference, bool thinking, const std::string &prefix) {
    // Text chat follows the checkpoint template's system turn and empty reasoning blocks.
    std::string prompt = "<|im_start|>system\nReasoning effort is set to ";
    prompt += thinking ? "high.<|im_end|>\n" : "off.<|im_end|>\n";
    qwen_reference(prompt, reference);
    for (size_t i = first; i < count; ++i) {
        std::string text = messages[i].text;
        prompt += "<|im_start|>";
        prompt += messages[i].role;
        prompt += '\n';
        if (std::strcmp(messages[i].role, "assistant") == 0) {
            prompt += "<think></think>";
            const auto end = text.find("</think>");
            if (end != std::string::npos) text.erase(0, end + std::strlen("</think>"));
            else if (text.rfind("<think>", 0) == 0) text.clear();
            const auto start = text.find_first_not_of(" \t\r\n");
            if (start != std::string::npos) text = text.substr(start, text.find_last_not_of(" \t\r\n") - start + 1);
            else text.clear();
        }
        prompt += text;
        prompt += "<|im_end|>\n";
    }
    prompt += thinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>";
    prompt += prefix;
    return prompt;
}

static std::string model_prompt(const NLRuntime &runtime, const NLMessage *messages,
                                size_t first, size_t count, const char *reference, const std::string &prefix) {
    std::vector<llama_chat_message> chat;
    for (size_t i = first; i < count; ++i) chat.push_back({messages[i].role, messages[i].text});
    // Some imported chat templates do not accept a separate system role.
    std::string question;
    if (reference && *reference) {
        question = reference;
        question += "\n\nUser message:\n";
        question += chat.back().content;
        chat.back().content = question.c_str();
    }
    const char *format = llama_model_chat_template(runtime.model, nullptr);
    if (!format) format = "chatml";
    int32_t size = llama_chat_apply_template(format, chat.data(), chat.size(), true, nullptr, 0);
    if (size <= 0) return {};
    std::string prompt(size + 1, '\0');
    const auto written = llama_chat_apply_template(format, chat.data(), chat.size(), true,
                                                   prompt.data(), static_cast<int32_t>(prompt.size()));
    if (written != size) return {};
    prompt.resize(size);
    prompt += prefix;
    return prompt;
}

static std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::string &prompt,
                                         bool add_special = true) {
    const auto count = -llama_tokenize(vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
                                       nullptr, 0, add_special, true);
    if (count <= 0) return {};
    std::vector<llama_token> tokens(count);
    const auto written = llama_tokenize(vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
                                         tokens.data(), count, add_special, true);
    if (written != count) return {};
    return tokens;
}

static void emit_text(std::string &pending, NLChunk chunk, void *user) {
    size_t offset = 0;
    while (offset < pending.size()) {
        const auto lead = static_cast<unsigned char>(pending[offset]);
        size_t width = 1;
        if (lead >= 0xc2 && lead <= 0xdf) width = 2;
        if (lead >= 0xe0 && lead <= 0xef) width = 3;
        if (lead >= 0xf0 && lead <= 0xf4) width = 4;
        if (offset + width > pending.size()) break;
        offset += width;
    }
    if (offset > 0) {
        chunk(reinterpret_cast<const uint8_t *>(pending.data()), offset, user);
        pending.erase(0, offset);
    }
}

struct DecodeProgress {
    using Clock = std::chrono::steady_clock;

    NLProgress callback;
    void *user;
    Clock::time_point first{}, last{}, last_report{};
    int32_t count = 0;
    int32_t reported = 0;

    ~DecodeProgress() { publish(); }

    void sample(Clock::time_point time, int32_t generated) {
        if (generated == 1) first = time;
        last = time;
        count = generated;
        if (count == 1 || last - last_report >= std::chrono::milliseconds(250)) publish();
    }

    void publish() {
        if (!callback || count == reported) return;
        reported = count;
        last_report = last;
        callback(count, std::chrono::duration<double>(last - first).count(), user);
    }
};

int32_t nl_generate(NLRuntime *runtime, const NLMessage *messages, size_t count,
                    const NLGeneration *options,
                    NLCancel *cancel, NLChunk chunk, NLProgress progress, void *user, int32_t *generated,
                    int32_t *finish, NLPromptStats *stats, char *error, size_t error_size) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    const auto milliseconds_since = [](clock::time_point time) {
        return std::chrono::duration<double, std::milli>(clock::now() - time).count();
    };
    *stats = {};
    stats->first_token_ms = -1;
    *generated = 0;
    *finish = NL_FINISH_STOPPED;
    if (stopped(cancel)) return NL_STOPPED;
    if (!count || !options || options->output_limit < 1) return NL_ERROR;
    const auto *projector_path = options->projector_path;
    const auto *reference = options->reference;
    const int32_t output_limit = options->output_limit;
    const bool structured = options->grammar && *options->grammar;
    std::string prefix = options->assistant_prefix ? options->assistant_prefix : "";
    const bool thinking = runtime->qwen && options->reasoning_budget > 0 && prefix.empty() && !structured;

    constexpr auto no_picture = static_cast<size_t>(-1);
    size_t picture = no_picture;
    for (size_t i = 0; i < count; ++i) {
        if (messages[i].image_path) picture = i;
    }
    if (picture != no_picture && (!runtime->qwen || !projector_path)) {
        report(error, error_size, "Download the Qwen vision projector to attach a photo.");
        return NL_ERROR;
    }

    auto *context = runtime->context;
    auto *vocab = llama_model_get_vocab(runtime->model);
    const int32_t capacity = static_cast<int32_t>(llama_n_ctx_seq(context));
    const int32_t batch_size = static_cast<int32_t>(llama_n_batch(context));
    const bool text_qwen = runtime->qwen && !runtime->qwen4 && picture == no_picture;
    const bool shared = runtime->windows_layers != 0;
    if (shared && (!options->prefix || picture != no_picture)) {
        report(error, error_size, "Shared compute needs a Windows connection and a text-only prompt.");
        return NL_ERROR;
    }
    const bool reuse = text_qwen && options->reuse_prompt && !shared;
    llama_set_abort_callback(context, stopped, cancel);
    struct ResetAbort {
        llama_context *context;
        ~ResetAbort() {
            llama_set_abort_callback(context, nullptr, nullptr);
            llama_neth_stream_save(context);
        }
    } reset_abort{context};

    if (picture == no_picture && runtime->vision) {
        mtmd_free(runtime->vision);
        runtime->vision = nullptr;
    }
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(nullptr, mtmd_bitmap_free);
    if (picture != no_picture) {
        if (!runtime->vision || runtime->projector != projector_path) {
            if (runtime->vision) {
                mtmd_free(runtime->vision);
                runtime->vision = nullptr;
            }
            const auto available = nl_available_memory();
            if (available > 0 && available < 700ULL * 1024 * 1024) {
                report(error, error_size, "iPadOS reports too little free app memory for vision. Try CPU mode or restart the app.");
                return NL_ERROR;
            }
            auto params = mtmd_context_params_default();
            params.use_gpu = runtime->metal && (available == 0 || available > 1050ULL * 1024 * 1024);
            params.n_threads = threads();
            params.warmup = false;
            params.image_max_tokens = 256;
            params.progress_callback = loading;
            params.progress_callback_user_data = cancel;
            runtime->vision = mtmd_init_from_file(projector_path, runtime->model, params);
            if (stopped(cancel)) return NL_STOPPED;
            if (!runtime->vision || !mtmd_support_vision(runtime->vision)) {
                report(error, error_size, "The Qwen vision projector failed to load.");
                return NL_ERROR;
            }
            runtime->projector = projector_path;
        }
        const auto image = mtmd_helper_bitmap_init_from_file(runtime->vision,
                            messages[picture].image_path, false, {});
        bitmap.reset(image.bitmap);
        if (!bitmap) {
            report(error, error_size, "The engine could not read this photo.");
            return NL_ERROR;
        }
    }

    std::vector<llama_token> tokens;
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    size_t first = 0;
    int32_t stable = 0;
    int32_t used = 0;
    const int32_t reserve = std::min(output_limit, std::max(96, capacity / 4));
    for (;;) {
        if (stopped(cancel)) return NL_STOPPED;
        const auto active_picture = picture != no_picture && picture >= first ? picture : no_picture;
        std::string prompt;
        if (runtime->qwen4) {
            prompt = qwen4_prompt(messages, first, count, reference, thinking, prefix);
        } else if (text_qwen) {
            // The special end-of-message token makes this split stable when references change.
            qwen_history(prompt, messages, first, count, no_picture);
            tokens = tokenize(vocab, prompt);
            stable = static_cast<int32_t>(tokens.size());
            prompt = "\n";
            qwen_reference(prompt, reference);
            qwen_assistant(prompt, thinking, prefix);
            const auto tail = tokenize(vocab, prompt, false);
            tokens.insert(tokens.end(), tail.begin(), tail.end());
            used = stable && !tail.empty() ? static_cast<int32_t>(tokens.size()) : 0;
        } else if (runtime->qwen) {
            qwen_reference(prompt, reference);
            qwen_history(prompt, messages, first, count, active_picture);
            prompt += '\n';
            qwen_assistant(prompt, thinking, prefix);
        } else {
            prompt = model_prompt(*runtime, messages, first, count, reference, prefix);
        }
        if (prompt.empty()) {
            report(error, error_size, "The engine does not recognize this model’s chat template.");
            return NL_ERROR;
        }
        if (text_qwen) {
            chunks.reset();
        } else if (active_picture != no_picture) {
            const mtmd_input_text text{prompt.data(), prompt.size(), true, true};
            const mtmd_bitmap *images[] = {bitmap.get()};
            chunks.reset(mtmd_input_chunks_init());
            if (mtmd_tokenize(runtime->vision, chunks.get(), &text, images, 1) != 0) {
                report(error, error_size, "The engine could not tokenize this photo and prompt.");
                return NL_ERROR;
            }
            used = static_cast<int32_t>(mtmd_helper_get_n_tokens(chunks.get()));
        } else {
            chunks.reset();
            tokens = tokenize(vocab, prompt);
            used = static_cast<int32_t>(tokens.size());
        }
        const bool needs_output_room = first + 1 == count && !prefix.empty()
                                       && used + std::min(output_limit, 128) > capacity;
        if (used <= 0 || used > capacity - 8 || needs_output_room) {
            if (first + 1 == count) {
                if (!prefix.empty()) {
                    size_t start = (prefix.size() + 1) / 2;
                    while (start < prefix.size() && (static_cast<unsigned char>(prefix[start]) & 0xc0) == 0x80) ++start;
                    prefix.erase(0, start);
                    continue;
                }
                report(error, error_size, "The latest message is too long for this context. Shorten it or increase the context in Models.");
                return NL_ERROR;
            }
        } else if (used + reserve <= capacity || first + 1 == count) {
            break;
        }
        do { ++first; } while (first + 1 < count && std::strcmp(messages[first].role, "user") != 0);
    }

    llama_pos position = 0;
    int32_t status = 0;
    const auto prefill = clock::now();
    auto last_snapshot = clock::time_point{};
    auto first_sample = clock::time_point{};
    llama_neth_stream_stats before_decode{};
    bool memory_stop = false;
    std::string evaluation_error;
    const auto snapshot = [&](bool force) {
        if (!runtime->stream_budget) return;
        const auto now = clock::now();
        if (!force && now - last_snapshot < std::chrono::milliseconds(250)) return;
        last_snapshot = now;
        NLStreamSnapshot data{};
        data.available = nl_available_memory();
        data.footprint = nl_physical_footprint();
        runtime->peak = std::max(runtime->peak, size_t(data.footprint));
        data.peak = runtime->peak;
        memory_stop = data.footprint && (data.footprint + 96 * 1024 * 1024 > runtime->stream_budget
            || data.available < 96 * 1024 * 1024);
        data.context = capacity;
        data.position = position;
        data.generated = *generated;
        data.prompt_tokens = stats->prompt_tokens;
        data.evicted_layer = data.evicted_expert = -1;
        data.prefill_seconds = stats->prefill_ms / 1000;
        data.first_token_seconds = stats->first_token_ms / 1000;
        if (*generated > 0) data.generated_seconds = std::chrono::duration<double>(now - first_sample).count();
        llama_neth_stream_stats cache_stats{};
        if (llama_neth_stream_read(context, &cache_stats)) {
            data.hits = cache_stats.hits;
            data.misses = cache_stats.misses;
            data.evictions = cache_stats.evictions;
            data.cache_bytes = cache_stats.cache_bytes;
            data.occupied_bytes = cache_stats.occupied_bytes;
            data.read_bytes = cache_stats.read_bytes - before_decode.read_bytes;
            data.mapped_bytes = cache_stats.mapped_bytes - before_decode.mapped_bytes;
            data.read_us = cache_stats.read_us - before_decode.read_us;
            data.requested_bytes = cache_stats.requested_bytes;
            data.hit_bytes = cache_stats.hit_bytes;
            data.lru_hit_bytes = cache_stats.lru_hit_bytes;
            data.prefetch_bytes = cache_stats.prefetch_bytes - before_decode.prefetch_bytes;
            data.prefetch_used_bytes = cache_stats.prefetch_used_bytes - before_decode.prefetch_used_bytes;
            data.profile_restored = cache_stats.profile_restored;
            data.gpu_compute_us = cache_stats.gpu_compute_us - before_decode.gpu_compute_us;
            data.storage_wait_us = cache_stats.storage_wait_us - before_decode.storage_wait_us;
            data.cpu_experts = cache_stats.cpu_experts - before_decode.cpu_experts;
            data.direct = cache_stats.direct;
            data.layer = cache_stats.layer;
            data.active_count = cache_stats.active_count;
            data.loaded_mask = cache_stats.loaded_mask;
            data.evicted_layer = cache_stats.evicted_layer;
            data.evicted_expert = cache_stats.evicted_expert;
            std::copy_n(cache_stats.experts, 16, data.experts);
        }
        if (options->stream_progress) options->stream_progress(&data, user);
    };
    stats->prompt_tokens = used;
    const auto &previous = runtime->warm.tokens;
    if (reuse && !previous.empty() && previous.size() <= static_cast<size_t>(stable)
        && std::equal(previous.begin(), previous.end(), tokens.begin()) && rewind_prompt(*runtime)) {
        position = static_cast<llama_pos>(previous.size());
        stats->source = NL_PROMPT_MEMORY;
    } else {
        clear_context(runtime);
        if (reuse && !stopped(cancel)) {
            const auto saved = matching_checkpoint(options->checkpoint_path, tokens, stable);
            if (saved.tokens && has_headroom(saved.bytes / 8)) {
                std::vector<llama_token> persisted(saved.tokens);
                size_t restored = 0;
                const auto read = llama_state_seq_load_file(context, options->checkpoint_path, 0,
                    persisted.data(), persisted.size(), &restored);
                if (read == saved.bytes && restored == saved.tokens
                    && std::equal(persisted.begin(), persisted.end(), tokens.begin())
                    && llama_memory_seq_pos_max(llama_get_memory(context), 0) == static_cast<llama_pos>(restored) - 1) {
                    position = static_cast<llama_pos>(restored);
                    stats->source = NL_PROMPT_STORAGE;
                } else {
                    clear_context(runtime);
                    std::remove(options->checkpoint_path);
                }
            }
        }
    }
    stats->reused_tokens = position;

    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(context), llama_batch_ext_free);
    std::vector<llama_token> prefix_tokens;
    std::vector<float> activation;
    if (shared) {
        prefix_tokens.reserve(batch_size);
        activation.resize(size_t(batch_size) * neth::width);
    }
    const auto clear_batch = [&] {
        llama_batch_ext_clear(batch.get());
        prefix_tokens.clear();
    };
    const auto add_token = [&](llama_token token, bool logits) {
        if (shared) {
            prefix_tokens.push_back(token);
        } else if (!neth::add_token(batch.get(), token, position, logits)) {
            return false;
        }
        ++position;
        return true;
    };
    const auto evaluate_batch = [&](bool logits) -> int32_t {
        if (shared) {
            const auto count = static_cast<int32_t>(prefix_tokens.size());
            const auto start = position - count;
            if (!options->prefix(prefix_tokens.data(), count, start, activation.data(), options->prefix_user)) return -10;
            for (int32_t i = 0; i < count; ++i) {
                if (!neth::add_activation(batch.get(), activation.data() + size_t(i) * neth::width,
                                          start + i, logits && i + 1 == count)) return -1;
            }
        }
        if (memory_stop) return -11;
        try {
            const int result = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            snapshot(false);
            return memory_stop ? -11 : result;
        } catch (const std::exception &error) {
            evaluation_error = error.what();
            return -12;
        }
    };
    if (chunks) {
        if (!stopped(cancel)) {
            status = mtmd_helper_eval_chunks(runtime->vision, context, chunks.get(), 0, 0,
                                              batch_size, true, &position);
        }
    } else {
        const auto evaluate = [&](int32_t end) {
            while (position < end && !stopped(cancel)) {
                const auto size = std::min(batch_size, end - position);
                clear_batch();
                for (int32_t i = 0; i < size; ++i) {
                    if (!add_token(tokens[position], position + 1 == used)) return false;
                }
                status = evaluate_batch(position == used);
                if (status != 0) break;
            }
            return true;
        };
        bool prepared = stable == 0 || evaluate(stable);
        if (prepared && status == 0 && !stopped(cancel) && reuse
            && static_cast<size_t>(stable) >= minimum_warm_tokens && runtime->warm.tokens.size() != static_cast<size_t>(stable)) {
            remember_prompt(*runtime, tokens, stable);
        }
        if (prepared && status == 0) prepared = evaluate(used);
        if (!prepared) {
            report(error, error_size, "The engine could not prepare the prompt.");
            return NL_ERROR;
        }
    }
    if (status != 0) runtime->warm = {};
    if (memory_stop) {
        report(error, error_size, "Extreme Offload stopped at the app memory limit.");
        return NL_ERROR;
    }
    if (stopped(cancel)) return NL_STOPPED;
    if (status != 0) {
        report(error, error_size, evaluation_error.empty() ?
               "The engine could not evaluate the prompt. Try a shorter context or CPU mode." : evaluation_error.c_str());
        return NL_RETRY;
    }
    if (runtime->stream_budget) llama_synchronize(context);
    stats->prefill_ms = milliseconds_since(prefill);
    stats->prefill_headroom = nl_available_memory();
    if (runtime->stream_budget) llama_neth_stream_read(context, &before_decode);
    snapshot(true);

    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    if (structured) {
        auto *grammar = llama_sampler_init_grammar(vocab, options->grammar, "root");
        if (!grammar) {
            report(error, error_size, "The engine could not prepare the tool-call grammar.");
            return NL_ERROR;
        }
        llama_sampler_chain_add(sampler.get(), grammar);
    }
    if (options->deterministic) {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(20));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(thinking ? 0.95f : 0.80f, 1));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(structured ? 0.15f : thinking ? 0.60f : 0.70f));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    const int32_t window_left = capacity - used;
    const int32_t steps = std::min(output_limit, window_left);
    const int32_t reasoning_limit = std::min(options->reasoning_budget, steps / 3);
    const std::string closing = runtime->qwen4 ? "</think>" : "\n</think>\n\n";
    const auto closing_tokens = thinking ? tokenize(vocab, closing, false) : std::vector<llama_token>{};
    bool deliberating = thinking && !closing_tokens.empty();
    std::string thought_tail;
    std::string pending;
    if (thinking) {
        pending = "<think>\n";
        emit_text(pending, chunk, user);
    }
    *finish = window_left <= output_limit ? NL_FINISH_CONTEXT : NL_FINISH_OUTPUT;
    DecodeProgress decode{progress, user};
    int32_t charged = 0;
    while (charged < steps && !stopped(cancel)) {
        const bool force_close = deliberating && *generated >= reasoning_limit;
        const auto token = force_close ? LLAMA_TOKEN_NULL : llama_sampler_sample(sampler.get(), context, -1);
        const bool eog = !force_close && llama_vocab_is_eog(vocab, token);
        if (deliberating && (force_close || eog)) {
            if (static_cast<int32_t>(closing_tokens.size()) >= steps - charged) break;
            clear_batch();
            for (size_t i = 0; i < closing_tokens.size(); ++i) {
                if (!add_token(closing_tokens[i], i + 1 == closing_tokens.size())) {
                    report(error, error_size, "The engine could not finish reasoning.");
                    return NL_ERROR;
                }
            }
            if (evaluate_batch(true) != 0) {
                runtime->warm = {};
                if (stopped(cancel)) break;
                report(error, error_size, "The engine could not finish reasoning.");
                return NL_ERROR;
            }
            deliberating = false;
            charged += static_cast<int32_t>(closing_tokens.size());
            pending += closing;
            emit_text(pending, chunk, user);
            continue;
        }
        if (eog) {
            *finish = NL_FINISH_EOG;
            break;
        }
        std::string piece;
        char small[256];
        int32_t size = llama_token_to_piece(vocab, token, small, sizeof(small), 0, true);
        if (size >= 0) {
            piece.assign(small, size);
        } else {
            std::string large(-size, '\0');
            size = llama_token_to_piece(vocab, token, large.data(), static_cast<int32_t>(large.size()), 0, true);
            if (size > 0) piece.assign(large.data(), size);
        }
        if (deliberating) {
            thought_tail += piece;
            if (thought_tail.find("</think>") != std::string::npos) deliberating = false;
            if (thought_tail.size() > 16) thought_tail.erase(0, thought_tail.size() - 16);
        }
        pending += piece;
        const auto sampled_at = clock::now();
        if (*generated == 0) {
            first_sample = sampled_at;
            stats->first_token_ms = std::chrono::duration<double, std::milli>(sampled_at - start).count();
        }
        ++*generated;
        ++charged;
        decode.sample(sampled_at, *generated);
        emit_text(pending, chunk, user);
        if (charged >= steps) break;

        clear_batch();
        if (!add_token(token, true) || evaluate_batch(true) != 0) {
            runtime->warm = {};
            if (stopped(cancel)) break;
            report(error, error_size, memory_stop ? "Extreme Offload stopped at the app memory limit." :
                   evaluation_error.empty() ? "The engine stopped while generating. Try a shorter context or CPU mode." :
                   evaluation_error.c_str());
            return NL_ERROR;
        }
    }
    snapshot(true);
    // Continue can regenerate an unfinished UTF-8 scalar from the last valid text.
    emit_text(pending, chunk, user);
    if (stopped(cancel)) *finish = NL_FINISH_STOPPED;
    return stopped(cancel) ? NL_STOPPED : NL_OK;
}
