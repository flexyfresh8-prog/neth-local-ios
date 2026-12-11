#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NLRuntime NLRuntime;
typedef struct NLCancel NLCancel;

typedef struct {
    const char *role;
    const char *text;
    const char *image_path;
} NLMessage;

typedef void (*NLChunk)(const uint8_t *bytes, size_t count, void *user);
typedef void (*NLProgress)(int32_t generated, double seconds_since_first_token, void *user);
typedef bool (*NLPrefix)(const int32_t *tokens, int32_t count, int32_t position, float *activation, void *user);

enum { NL_OK = 0, NL_STOPPED = 1, NL_ERROR = 2, NL_RETRY = 3 };
enum { NL_FINISH_EOG = 0, NL_FINISH_OUTPUT = 1, NL_FINISH_CONTEXT = 2, NL_FINISH_STOPPED = 3 };
enum { NL_PROMPT_REBUILT = 0, NL_PROMPT_MEMORY = 1, NL_PROMPT_STORAGE = 2 };

typedef void (*NLLoadProgress)(float fraction, void *user);

typedef struct {
    int32_t cache_mib, budget_mib, threads, batch, read_depth;
    bool direct, predict, hybrid;
    const char *profile_path;
    NLLoadProgress loading;
    void *user;
} NLStreamOptions;

typedef struct {
    uint64_t available, footprint, peak;
    uint64_t hits, misses, evictions, cache_bytes, occupied_bytes;
    uint64_t read_bytes, mapped_bytes, read_us;
    uint64_t requested_bytes, hit_bytes, lru_hit_bytes, prefetch_bytes, prefetch_used_bytes;
    uint64_t gpu_compute_us, storage_wait_us, cpu_experts;
    int32_t layer, active_count, context, position, generated, prompt_tokens, evicted_layer, evicted_expert;
    uint16_t experts[16];
    uint16_t loaded_mask;
    bool direct, profile_restored;
    double prefill_seconds, first_token_seconds, generated_seconds;
} NLStreamSnapshot;

typedef void (*NLStreamProgress)(const NLStreamSnapshot *snapshot, void *user);

typedef struct {
    const char *projector_path;
    const char *reference;
    const char *assistant_prefix;
    const char *grammar;
    int32_t reasoning_budget;
    int32_t output_limit;
    bool reuse_prompt;
    const char *checkpoint_path;
    bool deterministic;
    NLPrefix prefix;
    void *prefix_user;
    NLStreamProgress stream_progress;
} NLGeneration;

typedef struct {
    int32_t source;
    int32_t prompt_tokens;
    int32_t reused_tokens;
    double prefill_ms;
    double first_token_ms;
    size_t prefill_headroom;
} NLPromptStats;

size_t nl_available_memory(void);
size_t nl_physical_footprint(void);
NLCancel *nl_cancel_create(void);
void nl_cancel_request(NLCancel *cancel);
bool nl_cancel_requested(const NLCancel *cancel);
void nl_cancel_free(NLCancel *cancel);

NLRuntime *nl_open(const char *model_path, int32_t context, bool metal, int32_t cache,
                  NLCancel *cancel, char *error, size_t error_size);
NLRuntime *nl_open_stream(const char *model_path, int32_t context, bool metal, int32_t cache,
                          const NLStreamOptions *options, NLCancel *cancel, char *error, size_t error_size);
NLRuntime *nl_open_shared(const char *model_path, int32_t context, bool metal, int32_t cache,
                         int32_t windows_layers, NLCancel *cancel, char *error, size_t error_size);
void nl_close(NLRuntime *runtime);
int32_t nl_context_window(const NLRuntime *runtime);
int32_t nl_context_cache(const NLRuntime *runtime);
void nl_forget_prompt(NLRuntime *runtime);
size_t nl_save_prompt(NLRuntime *runtime, const char *path, const char *temporary_path, size_t byte_limit);

int32_t nl_generate(NLRuntime *runtime, const NLMessage *messages, size_t message_count,
                    const NLGeneration *options,
                    NLCancel *cancel, NLChunk chunk, NLProgress progress, void *user, int32_t *generated,
                    int32_t *finish, NLPromptStats *stats, char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
