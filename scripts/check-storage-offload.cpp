// Storage offload equivalence check: a mixture-of-experts model must decode
// to the same logits whether its routed experts are prefetched with the rest
// of the weights or read from storage on demand.
//
// Build with the NETH_BUILD_CHECKS CMake option and run:
//   check-storage-offload path/to/qwen3moe-tiny.gguf

#include "../Shared/QwenPartition.hpp"

#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

#if __has_include(<llama/llama.h>)
#include <llama/llama.h>
#else
#include "llama.h"
#endif

namespace {

void require(bool condition, const char * error) {
    if (!condition) throw std::runtime_error(error);
}

// N_EMBD * N_FF_EXP * N_EXPERT * 4 bytes for each of gate, up and down,
// across the N_LAYER blocks of scripts/make-moe-fixture.py.
constexpr size_t expected_expert_bytes = 2 * 3 * 64 * 16 * 8 * 4;

class Model {
public:
    Model(const char * path, bool offload) {
        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = 0;
        model_params.neth_storage_offload = offload;
        model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
        model.reset(llama_model_load_from_file(path, model_params));
        require(model != nullptr, "Could not load the fixture model");
        storage_bytes = llama_model_neth_storage_bytes(model.get());

        auto params = llama_context_default_params();
        params.n_ctx = 256;
        params.n_batch = params.n_ubatch = 32;
        params.n_outputs_max = 1;
        params.n_threads = params.n_threads_batch = 2;
        context.reset(llama_init_from_model(model.get(), params));
        require(context != nullptr, "Could not allocate a context");
        batch.reset(llama_batch_ext_init(context.get()));
        require(batch != nullptr, "Could not allocate a batch");
    }

    // Decode one token and return the logits row for it.
    const float * step(llama_token token, llama_pos position) {
        llama_batch_ext_clear(batch.get());
        require(neth::add_token(batch.get(), token, position, true), "Invalid batch token");
        require(llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                "Fixture decode failed");
        return llama_get_logits_ith(context.get(), -1);
    }

    // Prefill a whole batch at once and return the logits row for its last token.
    const float * prefill(const std::vector<llama_token> & tokens, llama_pos position) {
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < tokens.size(); ++i) {
            require(neth::add_token(batch.get(), tokens[i], position + static_cast<llama_pos>(i),
                                    i + 1 == tokens.size()), "Invalid batch token");
        }
        require(llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                "Fixture prefill failed");
        return llama_get_logits_ith(context.get(), -1);
    }

    int32_t vocab() const { return llama_vocab_n_tokens(llama_model_get_vocab(model.get())); }
    size_t storage_bytes = 0;

private:
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> context{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
};

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    try {
        llama_backend_init();

        Model resident(argv[1], false);
        require(resident.storage_bytes == 0,
                "Storage offload engaged although it was not requested");

        Model offload(argv[1], true);
        require(offload.storage_bytes == expected_expert_bytes,
                "Storage offload did not mark exactly the routed experts");
        std::printf("routed experts on storage: %zu bytes\n", offload.storage_bytes);

        std::vector<llama_token> tokens = { 3, 11, 29, 5, 17, 23, 7, 13 };
        float largest_error = 0;
        llama_pos position = 0;
        int steps = 0;
        const auto compare = [&](const float * expected, const float * actual) {
            require(expected && actual, "Missing fixture logits");
            const int32_t n = resident.vocab();
            for (int32_t i = 0; i < n; ++i) {
                require(std::isfinite(actual[i]), "Nonfinite offload logit");
                largest_error = std::max(largest_error, std::abs(actual[i] - expected[i]));
            }
            require(largest_error < 1e-3f, "Offload logits drifted from the resident model");
        };
        compare(resident.prefill(tokens, position), offload.prefill(tokens, position));
        position += static_cast<llama_pos>(tokens.size());
        ++steps;
        for (int tail = 0; tail < 8; ++tail) {
            const auto * expected = resident.step(tokens.front(), position);
            const auto * actual = offload.step(tokens.front(), position);
            compare(expected, actual);
            // Follow the resident model's argmax token for the next step.
            int32_t best = 0;
            const int32_t n = resident.vocab();
            for (int32_t i = 0; i < n; ++i) {
                if (expected[i] > expected[best]) best = i;
            }
            tokens.front() = best;
            ++position;
            ++steps;
        }
        std::printf("storage offload matched %d decode steps; max logit difference %.9f\n",
                    steps, largest_error);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
