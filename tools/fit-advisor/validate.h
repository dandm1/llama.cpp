#pragma once

// validation of one allocation by a real load: allocate everything, run a prompt ubatch and a few generation steps,
// then read what the device actually holds. the difference to the projection is the memory no estimate covers, and
// becomes the margin the search needs

#include "probe.h"

#include <cstdint>
#include <string>
#include <vector>

struct fit_advisor_validate_device {
    std::string name;
    int64_t free_before = 0; // the projection's reading, before anything of this process ran on the device
    int64_t free_after  = 0; // after the prompt and generation steps, everything still allocated
    int64_t free_final  = 0; // after the model and context were freed
    size_t  model   = 0; // buffers actually allocated
    size_t  context = 0;
    size_t  compute = 0;
    size_t  proj_model   = 0; // what the probe projected
    size_t  proj_context = 0;
    size_t  proj_compute = 0;
    size_t  proj_scratch = 0;
    int64_t margin = 0; // the margin the probe applied

    int64_t used()       const { return free_before - free_after; }
    int64_t buffers()    const { return (int64_t) (model + context + compute); }
    int64_t overhead()   const { return used() - buffers(); }                // pool scratch + runtime state
    // what only the margin covered: the use beyond everything projected. not overhead - scratch, which counts a
    // buffer the projection has but the breakdown does not list (the draft's state rows) a second time
    int64_t unmodelled() const { return used() - projected(); }
    int64_t projected()  const { return (int64_t) (proj_model + proj_context + proj_compute + proj_scratch); }
};

struct fit_advisor_validate_result {
    bool ok = false;
    std::string error;
    std::vector<fit_advisor_validate_device> devices; // model device order, like the projection
    uint32_t n_prompt_tokens = 0;
    uint32_t n_gen_steps     = 0;

    // MoE models: share of a layer's experts a prompt ubatch routed to, averaged over layers and full ubatches of
    // the validation text (0 for dense models or when nothing was sampled); what the scheduler copies per ubatch
    double   expert_coverage = 0;
    uint32_t coverage_samples = 0;
    uint32_t coverage_ubatch  = 0; // tokens per ubatch the samples were taken at
    double   t_load_s = 0;
    double   t_run_s  = 0;

    // drafting (when the candidate drafts): measured decode times at the generation batch, microseconds, each the
    // median of a few repetitions after a warm-up. t_verify_us[d] is a step of 1 + d tokens per slot with logits for
    // every row (index 0 unused); t_draft_us one decode of the MTP draft context, one token per slot, logits read back
    double              t_prompt_us     = 0; // the whole validation prompt through the batch path, timed on a second, warm pass
    double              t_step_plain_us = 0;
    std::vector<double> t_verify_us;
    double              t_draft_us = 0;
    bool                draft_block = false; // t_draft_us is one decode of a whole draft block, not of one token per slot
    double              t_rollback_us = 0; // removing the rejected tail of a verification step from the memory (a
                                           // recurrent model restores a state snapshot); 0 when it could not be timed

    // the margin the search should use for each device: what the projection missed plus the pad, never negative
    int64_t suggested_margin(size_t device) const;
};

// n_prompt_tokens = 0 chooses two ubatches (or the whole per-slot context if smaller); the prompt is run in n_batch
// pieces through the same decode path as the server, then n_gen_steps single-token steps on every slot
fit_advisor_validate_result fit_advisor_validate(const common_params & params, const fit_advisor_candidate & cand,
                                                 const fit_advisor_projection & proj, uint32_t n_prompt_tokens, const std::string & prompt_file);

void fit_advisor_validate_print(const fit_advisor_validate_result & vr);
