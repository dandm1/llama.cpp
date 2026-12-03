#pragma once

// planning from the GGUF headers alone: every GGUF file starts with its whole header (metadata, then the name, type,
// shape and offset of every tensor it holds) and keeps the weights after it. the header of every file of a model is
// fetched with a ranged request and written to a stub file of the real file's size, sparse where the filesystem
// allows, so that the no_alloc loads the advisor runs (projection, graph profile, placement check) work unchanged:
// they read the header and never the weights. the stubs live in their own cache folder, apart from real models

#include "common.h"

#include <string>

// the model as the user named it (-m, -mu or -hf), for emitting a plan that loads the real files
struct fit_advisor_model_origin {
    common_params_model model;
    common_params_model draft; // empty when the draft comes with -hf as an MTP sidecar, which the server fetches itself
};

// resolve -hf / -mu (and the MTP sidecar the repo ships) to header stubs and point params at them; local files are
// used as they are, as are files already downloaded in full, and nothing is fetched for them. false with error set
bool fit_advisor_fetch_headers(common_params & params, fit_advisor_model_origin & origin, std::string & error);

// download the model as the common parser would (the advisor defers it to choose between this and the headers)
void fit_advisor_download_models(common_params & params);
