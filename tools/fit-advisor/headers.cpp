#include "headers.h"

#include "arg.h"
#include "build-info.h"
#include "download.h"
#include "gguf.h"
#include "http.h"
#include "log.h"
#include "speculative.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <winioctl.h>
#endif

namespace fs = std::filesystem;

namespace {

// a file to stand in for: where to fetch its header, where its stub goes
struct remote_file {
    std::string url;
    std::string stub;     // stub path; split siblings share a folder and keep their names, as the loader finds them by name
    std::string source;   // what the stub was made from, to tell a stale stub from a current one
    bool        hf = false;
};

// the header is complete once the data section starts within what was fetched
// a header longer than what was fetched runs the parser into the zeros that stand in for the rest, which it reports
// as an error (an empty key, ...): that is the expected way to learn more is needed, so the parse is quiet unless the
// whole file is there and its message is the real one
bool header_complete(const std::string & path, size_t n_fetched, bool quiet) {
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    ggml_log_callback log_cb = nullptr;
    void * log_ud = nullptr;
    if (quiet) {
        ggml_log_get(&log_cb, &log_ud);
        ggml_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);
    }
    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (quiet) {
        ggml_log_set(log_cb, log_ud);
    }
    if (ctx == nullptr) {
        return false;
    }
    const size_t data_offset = gguf_get_data_offset(ctx);
    gguf_free(ctx);
    return data_offset <= n_fetched;
}

// extend the file to its real size without writing (or, where possible, allocating) the rest
bool extend_sparse(const std::string & path, uint64_t size, std::string & error) {
#ifdef _WIN32
    // NTFS allocates an extended file unless it is marked sparse first
    HANDLE h = CreateFileW(fs::path(path).wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        error = "cannot open " + path;
        return false;
    }
    DWORD n = 0;
    DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &n, nullptr); // not fatal: the stub is valid, only larger on disk
    CloseHandle(h);
#endif
    std::error_code ec;
    fs::resize_file(path, size, ec);
    if (ec) {
        error = "cannot size " + path + ": " + ec.message();
        return false;
    }
    return true;
}

std::string read_text(const std::string & path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool g_offline = false;

bool fetch_header(const remote_file & rf, const std::string & bearer_token, std::string & error) {
    if (fs::exists(rf.stub) && read_text(rf.stub + ".source") == rf.source) {
        return true; // made before from the same file
    }
    if (g_offline) {
        error = "the header of " + rf.url + " is not cached and --offline forbids fetching it";
        return false;
    }
    std::error_code ec;
    fs::create_directories(fs::path(rf.stub).parent_path(), ec);
    const std::string tmp = rf.stub + ".partial";

    size_t want = 4u << 20;
    for (int round = 0; round < 10; round++) {
        auto [cli, parts] = common_http_client(rf.url);
        httplib::Headers headers = {
            { "Range",      "bytes=0-" + std::to_string(want - 1) },
            { "User-Agent", "llama-cpp/" + std::string(llama_build_info()) },
        };
        if (rf.hf && !bearer_token.empty()) {
            headers.emplace("Authorization", "Bearer " + bearer_token);
        }

        int      status = 0;
        uint64_t total  = 0;
        std::vector<char> buf;
        auto res = cli.Get(parts.path, headers,
            [&](const httplib::Response & r) {
                status = r.status;
                if (r.status == 206) {
                    // Content-Range: bytes 0-N/TOTAL
                    const std::string cr = r.get_header_value("Content-Range");
                    const size_t slash = cr.rfind('/');
                    if (slash != std::string::npos && cr.substr(slash + 1) != "*") {
                        total = std::stoull(cr.substr(slash + 1));
                    }
                } else if (r.status == 200) {
                    // a server that ignores the range: the length is the file's, the body is cut off below
                    total = std::stoull(r.get_header_value("Content-Length", "0"));
                }
                return r.status == 200 || r.status == 206;
            },
            [&](const char * data, size_t len) {
                buf.insert(buf.end(), data, data + std::min(len, want - buf.size()));
                return buf.size() < want;
            });
        if (status != 200 && status != 206) {
            error = "cannot fetch the header of " + rf.url + (status ? " (HTTP " + std::to_string(status) + ")" : res ? "" : ": " + httplib::to_string(res.error()));
            return false;
        }
        if (total == 0) {
            error = "the server did not tell the size of " + rf.url;
            return false;
        }
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f.write(buf.data(), (std::streamsize) buf.size());
            if (!f.good()) {
                error = "cannot write " + tmp;
                return false;
            }
        }
        if (!extend_sparse(tmp, total, error)) {
            return false;
        }
        if (header_complete(tmp, buf.size(), /*quiet*/ buf.size() < total)) {
            fs::rename(tmp, rf.stub, ec);
            if (ec) {
                error = "cannot move " + tmp + " to " + rf.stub + ": " + ec.message();
                return false;
            }
            std::ofstream(rf.stub + ".source", std::ios::trunc) << rf.source;
            LOG_INF("%s: header of %s: %.1f of %.1f MiB fetched\n", __func__, fs::path(rf.stub).filename().string().c_str(),
                buf.size() / (1024.0 * 1024.0), total / (1024.0 * 1024.0));
            return true;
        }
        if (buf.size() >= total) {
            error = "not a GGUF file: " + rf.url;
            return false;
        }
        want *= 4; // a header larger than what was fetched: ask for more
    }
    error = "the header of " + rf.url + " is larger than expected";
    return false;
}

std::string stub_dir() {
    return (fs_get_cache_directory() / "fit-advisor" / "headers").string();
}

std::string safe_name(std::string s) {
    for (char & c : s) {
        if (c == '/' || c == '\\' || c == ':') {
            c = '_';
        }
    }
    return s;
}

// the files of an HF plan entry as stubs, or as the real files when every one of them is downloaded already
bool files_from_hf(const hf_cache::hf_files & files, const hf_cache::hf_file & primary, const std::string & bearer_token,
                   std::string & path_out, std::string & error) {
    if (files.empty()) {
        return true;
    }
    const bool all_local = std::all_of(files.begin(), files.end(), [](const hf_cache::hf_file & f) {
        return !f.final_path.empty() && fs::exists(f.final_path);
    });
    for (const auto & f : files) {
        std::string path = f.final_path;
        if (!all_local) {
            remote_file rf;
            rf.url    = f.url;
            rf.stub   = (fs::path(stub_dir()) / safe_name(f.repo_id) / fs::path(f.path).filename()).string();
            rf.source = f.url + "\n" + f.oid;
            rf.hf     = true;
            if (!fetch_header(rf, bearer_token, error)) {
                return false;
            }
            path = rf.stub;
        }
        if (f.path == primary.path) {
            path_out = path;
        }
    }
    return true;
}

// where a full download of -mu puts each part, as common's url download does (-m names the file or the folder)
std::string url_local_path(const common_params_model & model, const std::string & part, size_t n_parts) {
    if (model.path.empty()) {
        return common_get_default_local_path(part);
    }
    if (n_parts == 1) {
        return model.path;
    }
    const std::string local = common_get_default_local_path(part);
    const size_t pos = model.path.rfind('/');
    return (pos == std::string::npos ? std::string(".") : model.path.substr(0, pos)) + "/" + fs::path(local).filename().string();
}

bool files_from_url(const common_params_model & model, std::string & path_out, std::string & error) {
    const std::string & url = model.url;
    const std::vector<std::string> parts = common_download_get_all_parts(url);
    // downloaded in full already (an unfinished download carries another name): use the files
    if (std::all_of(parts.begin(), parts.end(), [&](const std::string & p) { return fs::exists(url_local_path(model, p, parts.size())); })) {
        path_out = url_local_path(model, parts[0], parts.size());
        return true;
    }
    for (size_t i = 0; i < parts.size(); i++) {
        remote_file rf;
        rf.url    = parts[i];
        rf.stub   = (fs::path(stub_dir()) / "url" / safe_name(fs::path(common_http_parse_url(url).path).parent_path().string())
                     / fs::path(common_http_parse_url(parts[i]).path).filename()).string();
        rf.source = parts[i];
        if (!fetch_header(rf, "", error)) {
            return false;
        }
        if (i == 0) {
            path_out = rf.stub;
        }
    }
    return true;
}

// the advisor decides about drafting itself, so the draft sidecars of a repo are asked for whatever the user's
// speculative types: the kinds the user named, or every kind
std::vector<common_speculative_type> sidecar_types(const common_params & params) {
    std::vector<common_speculative_type> types;
    for (const common_speculative_type t : params.speculative.types) {
        switch (t) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                types.push_back(t);
                break;
            default:
                break;
        }
    }
    if (types.empty()) {
        types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
                  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 };
    }
    return types;
}

// one draft is planned: of the sidecars a repo ships keep the first of MTP, DSpark, DFlash, EAGLE3, the order in which
// a draft repo's sidecar is chosen when no type is asked for. nullptr when it ships none
hf_cache::hf_file * keep_one_sidecar(common_download_hf_plan & plan) {
    hf_cache::hf_file * kept = nullptr;
    for (hf_cache::hf_file * f : { &plan.mtp, &plan.dspark, &plan.dflash, &plan.eagle3 }) {
        if (f->url.empty()) {
            continue;
        }
        if (kept) {
            *f = {};
        } else {
            kept = f;
        }
    }
    return kept;
}

} // namespace

bool fit_advisor_fetch_headers(common_params & params, fit_advisor_model_origin & origin, std::string & error) {
    origin.model = params.model;
    origin.draft = params.speculative.draft.mparams;
    g_offline    = params.offline;
    try {
        common_params pq = params;
        pq.speculative.types = sidecar_types(params);
        common_models_handler handler = common_models_handler_init(pq, LLAMA_EXAMPLE_FIT_ADVISOR);
        const std::string & token = handler.opts.bearer_token;
        const hf_cache::hf_file * sidecar      = keep_one_sidecar(handler.plan);
        const hf_cache::hf_file * sidecar_spec = params.speculative.draft.mparams.hf_file.empty() ? keep_one_sidecar(handler.plan_spec) : nullptr;

        if (!params.model.hf_repo.empty()) {
            if (!files_from_hf(handler.plan.model_files, handler.plan.primary, token, params.model.path, error)) {
                return false;
            }
            if (params.speculative.draft.mparams.empty() && sidecar) {
                // the repo's draft sidecar, which the server loads by itself for its --spec-type with -hf
                if (!files_from_hf({ *sidecar }, *sidecar, token, params.speculative.draft.mparams.path, error)) {
                    return false;
                }
                LOG_INF("%s: the repo ships a draft model: %s\n", __func__, sidecar->path.c_str());
            }
        } else if (!params.model.url.empty()) {
            if (!files_from_url(params.model, params.model.path, error)) {
                return false;
            }
        }

        if (!params.speculative.draft.mparams.hf_repo.empty()) {
            // a draft repo resolves to its sidecar when it ships one, else to its model files
            const hf_cache::hf_file & primary = sidecar_spec ? *sidecar_spec : handler.plan_spec.primary;
            const hf_cache::hf_files files = sidecar_spec ? hf_cache::hf_files{ *sidecar_spec } : handler.plan_spec.model_files;
            if (!files_from_hf(files, primary, token, params.speculative.draft.mparams.path, error)) {
                return false;
            }
        } else if (!params.speculative.draft.mparams.url.empty()) {
            if (!files_from_url(params.speculative.draft.mparams, params.speculative.draft.mparams.path, error)) {
                return false;
            }
        }
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
    return true;
}

void fit_advisor_download_models(common_params & params) {
    // the same draft sidecar as the header fetch plans with, and only that one
    const std::vector<common_speculative_type> types = params.speculative.types;
    params.speculative.types = sidecar_types(params);
    common_models_handler handler = common_models_handler_init(params, LLAMA_EXAMPLE_FIT_ADVISOR);
    keep_one_sidecar(handler.plan);
    keep_one_sidecar(handler.plan_spec);
    common_models_handler_apply(handler, params);
    params.speculative.types = types;
}
