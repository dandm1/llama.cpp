#pragma once

// In-process imatrix accumulator for llama-quant-advisor.
// Hooks into ggml_backend_sched_eval_callback (composable with ring-stream prefetching)
// to collect exact llama-imatrix sum-of-squares, activation sums, and counts in a single pass
// and write standard GGUF .imatrix files compatible with llama-quantize & blend-imatrix.

#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct quant_advisor_imatrix_stats {
    std::vector<float>   activations;
    std::vector<float>   values;
    std::vector<int64_t> counts;
};

class quant_advisor_imatrix_collector {
public:
    bool    process_output = false;
    int32_t chunk_size     = 512;
    int32_t n_layer_nextn  = 0;

    // Telemetry counters (reset on reset())
    size_t  n_gpu_ops      = 0;
    size_t  n_cpu_ops      = 0;
    double  accum_sec      = 0.0;

    void reset();

    // ggml_backend_sched_eval_callback compatible entry point
    bool on_eval(struct ggml_tensor * t, bool ask);

    // Save collected statistics in standard llama.cpp GGUF imatrix format
    bool save_gguf(const std::string & path,
                   const std::string & dataset_label,
                   int32_t n_chunks,
                   std::string & err) const;

    const std::unordered_map<std::string, quant_advisor_imatrix_stats> & stats() const { return m_stats; }

private:
    std::unordered_map<std::string, quant_advisor_imatrix_stats> m_stats;
    std::mutex                                                   m_mutex;
    std::vector<char>                                            m_src1_buf;
    std::vector<char>                                            m_ids_buf;
};
