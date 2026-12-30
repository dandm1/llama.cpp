#pragma once

// write a chosen allocation as an INI preset section that llama-server (router mode, --models-preset) and the
// system-level config.ini understand; built through the shared preset writer so the keys are always ones the parser accepts

#include "probe.h"

#include <cstdint>
#include <string>
#include <vector>

struct fit_advisor_emit_result {
    bool        ok = false;
    std::string error;
    std::string path;
    std::string section;
    std::string ini;      // the section text that was written
};

// options the user gave on the command line that every candidate was projected and priced with, and that the server
// must therefore be started with too: KV cache types, flash attention, threads, drafting, load mode, device order.
// each entry is the preset key, its value, and the equivalent command-line text
struct fit_advisor_passthrough_option {
    std::string env;
    std::string value;
    std::string cli;
};
struct fit_advisor_emit_compat {
    bool mainline_compat         = false; // master switch for stock mainline llama.cpp compatibility
    bool allow_old               = true;  // emit --override-layer-device (-old) when layer homes are non-contiguous
    bool allow_per_dev_op_offload = true; // emit comma-separated --op-offload-min-batch
    bool allow_load_mode         = true;  // emit --load-mode (false -> emit standard --no-mmap instead of load-mode=none)
};

// the speculative types follow the candidate: draft-mtp is added or removed according to its spec_mtp
std::vector<fit_advisor_passthrough_option> fit_advisor_passthrough(const common_params & params, const fit_advisor_candidate & cand,
                                                                    const fit_advisor_emit_compat & compat = {});

// the command-line text of every pass-through option, with a leading space, or empty
std::string fit_advisor_passthrough_cli(const common_params & params, const fit_advisor_candidate & cand);

// Format an INI preset section string without writing to disk (shared by fit-advisor and quant-advisor)
fit_advisor_emit_result fit_advisor_format_ini(const std::string & section, const common_params_model & model,
                                               const fit_advisor_candidate & cand, int32_t n_batch_base,
                                               const std::vector<fit_advisor_passthrough_option> & passthrough = {},
                                               const fit_advisor_emit_compat & compat = {});

// model: what the section loads (-m, -mu or -hf, as the user named it); n_batch_base: the -b to write when the candidate sets a ubatch
// the file is created if missing; an existing section with the same name is replaced, everything else is kept
// after writing, the file is reloaded and every written option compared, so a silent truncation cannot pass
fit_advisor_emit_result fit_advisor_emit_ini(const std::string & path, const std::string & section, const common_params_model & model,
                                             const fit_advisor_candidate & cand, int32_t n_batch_base,
                                             const std::vector<fit_advisor_passthrough_option> & passthrough = {});
