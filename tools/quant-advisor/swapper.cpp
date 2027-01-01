#include "swapper.h"
#include "cuda_quantize.h"

#include "gguf.h"
#include "llama-ext.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using json = nlohmann::json;

namespace {

template <typename Fn>
void parallel_for_range(int n, int n_threads, Fn && fn) {
    if (n <= 1 || n_threads <= 1) {
        for (int i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }
    const int nt = std::min(n, n_threads);
    std::vector<std::thread> threads;
    threads.reserve(nt - 1);
    for (int t = 1; t < nt; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = t; i < n; i += nt) {
                fn(i);
            }
        });
    }
    for (int i = 0; i < n; i += nt) {
        fn(i);
    }
    for (auto & th : threads) {
        th.join();
    }
}

void dequantize_to_f32(ggml_type src_type, const uint8_t * src, float * dst, int64_t ne) {
    if (src_type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) ne * sizeof(float));
    } else if (src_type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, dst, ne);
    } else if (src_type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst, ne);
    } else {
        const auto * traits = ggml_get_type_traits(src_type);
        if (traits && traits->to_float) {
            traits->to_float(src, dst, ne);
        } else {
            std::memset(dst, 0, (size_t) ne * sizeof(float));
        }
    }
}

void convert_from_f32(ggml_type dst_type, const float * src, uint8_t * dst, int64_t ne) {
    if (dst_type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) ne * sizeof(float));
    } else if (dst_type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) dst, ne);
    } else if (dst_type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(src, (ggml_bf16_t *) dst, ne);
    } else {
        GGML_ABORT("convert_from_f32 only supports F32/F16/BF16");
    }
}

bool read_gguf_raw_rows(std::ifstream & fin, const quant_advisor_source_tensor & st, int64_t row0, int64_t nr, std::vector<uint8_t> & buf) {
    const size_t row_bytes = ggml_row_size(st.type, st.ne[0]);
    buf.resize((size_t) nr * row_bytes);
    fin.seekg((std::streamoff) (st.data_offset + (size_t) row0 * row_bytes));
    return (bool) fin.read((char *) buf.data(), (std::streamsize) buf.size());
}

void recompute_strides(ggml_tensor * t, ggml_type new_type) {
    t->type  = new_type;
    t->nb[0] = ggml_type_size(new_type);
    t->nb[1] = t->nb[0] * ((size_t) t->ne[0] / (size_t) ggml_blck_size(new_type));
    t->nb[2] = t->nb[1] * (size_t) t->ne[1];
    t->nb[3] = t->nb[2] * (size_t) t->ne[2];
}

#ifndef _WIN32
bool write_all(int fd, const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w <= 0) { return false; }
        p += w;
        n -= (size_t) w;
    }
    return true;
}

bool read_all(int fd, void * data, size_t n) {
    uint8_t * p = (uint8_t *) data;
    while (n > 0) {
        const ssize_t r = ::read(fd, p, n);
        if (r <= 0) { return false; }
        p += r;
        n -= (size_t) r;
    }
    return true;
}

bool read_line(int fd, std::string & out) {
    out.clear();
    char c = 0;
    while (true) {
        const ssize_t r = ::read(fd, &c, 1);
        if (r <= 0) { return !out.empty(); }
        if (c == '\n') { return true; }
        out.push_back(c);
    }
}
#endif

} // namespace

std::string quant_advisor_detect_python(const std::string & explicit_bin) {
    if (!explicit_bin.empty()) {
        return explicit_bin;
    }
    if (const char * env = std::getenv("QUANT_ADVISOR_PYTHON"); env && env[0] != '\0') {
        return env;
    }
    if (const char * home = std::getenv("HOME"); home && home[0] != '\0') {
        const std::vector<std::string> candidates = {
            std::string(home) + "/miniconda3/envs/vllm/bin/python",
            std::string(home) + "/miniconda3/envs/llamacpp/bin/python",
            std::string(home) + "/anaconda3/envs/vllm/bin/python",
        };
        for (const auto & c : candidates) {
            if (std::filesystem::exists(c)) {
                return c;
            }
        }
    }
    return "python3";
}

std::string quant_advisor_detect_repo_root(const std::string & explicit_root) {
    auto is_repo = [](const std::filesystem::path & p) {
        return std::filesystem::is_directory(p / "conversion") &&
               std::filesystem::is_regular_file(p / "tools" / "quant-advisor" / "safetensors_provider.py");
    };
    if (!explicit_root.empty() && is_repo(explicit_root)) {
        return explicit_root;
    }
    if (const char * env = std::getenv("QUANT_ADVISOR_REPO"); env && env[0] != '\0' && is_repo(env)) {
        return env;
    }
    std::filesystem::path cur = std::filesystem::current_path();
    for (int depth = 0; depth < 6; ++depth) {
        if (is_repo(cur)) {
            return cur.string();
        }
        if (!cur.has_parent_path() || cur.parent_path() == cur) {
            break;
        }
        cur = cur.parent_path();
    }
#ifndef _WIN32
    char exe_buf[4096] = {};
    const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        std::filesystem::path ep = std::filesystem::path(exe_buf).parent_path();
        for (int depth = 0; depth < 6; ++depth) {
            if (is_repo(ep)) {
                return ep.string();
            }
            if (!ep.has_parent_path() || ep.parent_path() == ep) {
                break;
            }
            ep = ep.parent_path();
        }
    }
#endif
    return ".";
}

struct quant_advisor_source_index::bridge_proc {
#ifndef _WIN32
    pid_t       pid      = -1;
    int         in_fd    = -1; // parent writes to child's stdin
    int         out_fd   = -1; // parent reads from child's stdout
    std::string shm_path;
    uint8_t   * shm_ptr  = nullptr;
    size_t      shm_size = 0;
    std::mutex  mu;
#endif

    ~bridge_proc() {
        stop();
    }

    void stop() {
#ifndef _WIN32
        if (in_fd >= 0) {
            const char quit[] = "QUIT\n";
            (void) write_all(in_fd, quit, sizeof(quit) - 1);
            ::close(in_fd);
            in_fd = -1;
        }
        if (out_fd >= 0) {
            ::close(out_fd);
            out_fd = -1;
        }
        if (pid > 0) {
            int st = 0;
            ::waitpid(pid, &st, 0);
            pid = -1;
        }
        if (shm_ptr) {
            ::munmap(shm_ptr, shm_size);
            shm_ptr  = nullptr;
            shm_size = 0;
        }
        if (!shm_path.empty()) {
            ::unlink(shm_path.c_str());
            shm_path.clear();
        }
#endif
    }
};

quant_advisor_source_index::quant_advisor_source_index()  = default;
quant_advisor_source_index::~quant_advisor_source_index() = default;

void quant_advisor_source_index::close() {
    clear_native_cache();
    tensors.clear();
    is_safetensors = false;
    has_lora       = false;
    if (bridge) {
        bridge->stop();
        bridge.reset();
    }
}

void quant_advisor_source_index::clear_native_cache() const {
    native_cache.clear();
    native_cache_bytes = 0;
}

const quant_advisor_source_index::native_cache_entry * quant_advisor_source_index::find_native_cache(const std::string & name) const {
    const auto it = native_cache.find(name);
    return it != native_cache.end() ? &it->second : nullptr;
}

bool quant_advisor_source_index::read_native_tensors_into(const std::vector<std::string> & names,
                                                          size_t max_bytes,
                                                          std::map<std::string, native_cache_entry> & out_map,
                                                          size_t & out_bytes,
                                                          std::string & err) const {
    out_map.clear();
    out_bytes = 0;
    if (max_bytes == 0) {
        return true;
    }
    for (size_t idx = 0; idx < names.size(); ++idx) {
        const auto & name = names[idx];
        const auto * st = find(name);
        if (!st) {
            continue;
        }
        const int64_t total_rows = st->ne[1] * st->ne[2] * st->ne[3];
        if (total_rows <= 0) {
            continue;
        }
        native_cache_entry e;
        e.n_rows = total_rows;
        e.ne0    = st->ne[0];
        // Slice reads at <= 1 GiB (worst-case 4 B/elem) so every transfer stays inside zero-copy /dev/shm IPC!
        const int64_t slice_rows = std::max<int64_t>(1, (int64_t) ((1024ull * 1024 * 1024) / std::max<size_t>(1, (size_t) st->ne[0] * 4u)));
        if (total_rows <= slice_rows) {
            if (!read_rows_native(name, 0, total_rows, e.fmt, e.data, e.scales, err)) {
                out_map.clear();
                out_bytes = 0;
                return false;
            }
            if (idx + 1 < names.size()) {
                prefetch(names[idx + 1]);
            }
        } else {
            std::vector<uint8_t> part_d;
            std::vector<uint8_t> part_s;
            for (int64_t r0 = 0; r0 < total_rows; r0 += slice_rows) {
                const int64_t nr = std::min(slice_rows, total_rows - r0);
                int pfmt = 0;
                if (!read_rows_native(name, r0, nr, pfmt, part_d, part_s, err)) {
                    out_map.clear();
                    out_bytes = 0;
                    return false;
                }
                if (r0 == 0) {
                    e.fmt = pfmt;
                    if (idx + 1 < names.size()) {
                        prefetch(names[idx + 1]);
                    }
                    const double scale_est = (double) total_rows / (double) std::max<int64_t>(1, nr);
                    e.data.reserve((size_t) ((double) part_d.size() * scale_est) + 1024);
                    if (!part_s.empty()) {
                        e.scales.reserve((size_t) ((double) part_s.size() * scale_est) + 1024);
                    }
                }
                e.data.insert(e.data.end(), part_d.begin(), part_d.end());
                if (!part_s.empty()) {
                    e.scales.insert(e.scales.end(), part_s.begin(), part_s.end());
                }
            }
        }
        const size_t entry_bytes = e.data.size() + e.scales.size();
        if (out_bytes + entry_bytes > max_bytes) {
            // Budget reached; stop caching remaining tensors without failing
            break;
        }
        out_bytes += entry_bytes;
        out_map[name] = std::move(e);
    }
    return true;
}

void quant_advisor_source_index::install_native_cache(std::map<std::string, native_cache_entry> && staged, size_t staged_bytes) const {
    native_cache       = std::move(staged);
    native_cache_bytes = staged_bytes;
}

bool quant_advisor_source_index::cache_native_tensors(const std::vector<std::string> & names,
                                                      size_t max_bytes,
                                                      std::string & err) const {
    clear_native_cache();
    std::map<std::string, native_cache_entry> staged;
    size_t staged_bytes = 0;
    if (!read_native_tensors_into(names, max_bytes, staged, staged_bytes, err)) {
        return false;
    }
    install_native_cache(std::move(staged), staged_bytes);
    return true;
}

bool quant_advisor_source_index::open(const std::string & path, std::string & err, const quant_advisor_source_options & opts) {
    close();

    if (std::filesystem::is_directory(path)) {
#ifdef _WIN32
        err = "safetensors bridge is currently implemented for POSIX platforms";
        return false;
#else
        const std::string repo = quant_advisor_detect_repo_root(opts.repo_root);
        const std::string script = (std::filesystem::path(repo) / "tools" / "quant-advisor" / "safetensors_provider.py").string();
        if (!std::filesystem::is_regular_file(script)) {
            err = "cannot locate safetensors_provider.py at " + script + " (set QUANT_ADVISOR_REPO)";
            return false;
        }
        const std::string py = quant_advisor_detect_python(opts.python_bin);

        int to_child[2]   = { -1, -1 };
        int from_child[2] = { -1, -1 };
        if (::pipe(to_child) != 0 || ::pipe(from_child) != 0) {
            err = "pipe() failed for safetensors bridge";
            return false;
        }

        const pid_t pid = ::fork();
        if (pid < 0) {
            err = "fork() failed for safetensors bridge";
            return false;
        }
        if (pid == 0) {
            ::dup2(to_child[0], STDIN_FILENO);
            ::dup2(from_child[1], STDOUT_FILENO);
            ::close(to_child[0]);
            ::close(to_child[1]);
            ::close(from_child[0]);
            ::close(from_child[1]);

            std::string lora_scale_str;
            std::vector<const char *> argv;
            argv.push_back(py.c_str());
            argv.push_back(script.c_str());
            argv.push_back("--model-dir");
            argv.push_back(path.c_str());
            argv.push_back("--repo-root");
            argv.push_back(repo.c_str());
            if (opts.no_merge_shared) {
                argv.push_back("--no-merge-shared");
            }
            if (!opts.lora_path.empty()) {
                lora_scale_str = std::to_string(opts.lora_scale);
                argv.push_back("--lora");
                argv.push_back(opts.lora_path.c_str());
                argv.push_back("--lora-scale");
                argv.push_back(lora_scale_str.c_str());
            }
            argv.push_back(nullptr);
            ::execvp(py.c_str(), const_cast<char * const *>(argv.data()));
            _exit(127);
        }

        ::close(to_child[0]);
        ::close(from_child[1]);

        bridge = std::make_unique<bridge_proc>();
        bridge->pid    = pid;
        bridge->in_fd  = to_child[1];
        bridge->out_fd = from_child[0];
        is_safetensors = true;
        has_lora       = !opts.lora_path.empty();

        const char cmd[] = "LIST\n";
        std::string line;
        if (!write_all(bridge->in_fd, cmd, sizeof(cmd) - 1) || !read_line(bridge->out_fd, line)) {
            err = "safetensors_provider.py failed to start or respond to LIST (python=" + py + ")";
            close();
            return false;
        }

        try {
            const json arr = json::parse(line);
            for (const auto & e : arr) {
                quant_advisor_source_tensor st;
                st.path        = path;
                st.type        = GGML_TYPE_F32;
                st.from_bridge = true;
                const auto & ne = e.at("ne");
                for (int d = 0; d < 4; ++d) {
                    st.ne[d] = ne[d].get<int64_t>();
                }
                st.nbytes = (size_t) (st.ne[0] * st.ne[1] * st.ne[2] * st.ne[3]) * sizeof(float);
                tensors[e.at("name").get<std::string>()] = std::move(st);
            }
        } catch (const std::exception & ex) {
            err = std::string("failed to parse safetensors_provider LIST: ") + ex.what();
            close();
            return false;
        }

        // Optional zero-copy /dev/shm IPC buffer (1.5 GiB) when >=4 GiB free on /dev/shm
        // Eliminates multi-GB kernel pipe copies while falling back cleanly to pipes on small /dev/shm.
        {
            struct statvfs sv{};
            const size_t want_shm = 1536ull * 1024 * 1024;
            if (::statvfs("/dev/shm", &sv) == 0 &&
                (size_t) sv.f_bavail * (size_t) sv.f_frsize >= 4ull * 1024 * 1024 * 1024) {
                static std::atomic<uint64_t> shm_seq{ 0 };
                const std::string spath = "/dev/shm/qa_ipc_" + std::to_string(::getpid()) + "_" +
                                          std::to_string(++shm_seq) + ".bin";
                const int sfd = ::open(spath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
                if (sfd >= 0) {
                    if (::ftruncate(sfd, (off_t) want_shm) == 0) {
                        void * ptr = ::mmap(nullptr, want_shm, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
                        ::close(sfd);
                        if (ptr != MAP_FAILED) {
                            const std::string attach_req = "SHM_ATTACH " + spath + " " + std::to_string(want_shm) + "\n";
                            std::string ack;
                            if (write_all(bridge->in_fd, attach_req.data(), attach_req.size()) &&
                                read_line(bridge->out_fd, ack) && ack == "OK") {
                                bridge->shm_path = spath;
                                bridge->shm_ptr  = static_cast<uint8_t *>(ptr);
                                bridge->shm_size = want_shm;
                                LOG_INF("%s: enabled zero-copy /dev/shm IPC (%zu MiB at %s)\n",
                                    __func__, want_shm / (1024 * 1024), spath.c_str());
                            } else {
                                ::munmap(ptr, want_shm);
                                ::unlink(spath.c_str());
                            }
                        } else {
                            ::unlink(spath.c_str());
                        }
                    } else {
                        ::close(sfd);
                        ::unlink(spath.c_str());
                    }
                }
            }
        }

        LOG_INF("%s: indexed %zu lazy tensors directly from safetensors dir %s (zero BF16 GGUF copy)\n",
            __func__, tensors.size(), path.c_str());
        return true;
#endif
    }

    // Standard single or split GGUF source
    std::vector<std::string> paths;
    {
        const gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * ctx = gguf_init_from_file(path.c_str(), gp);
        if (!ctx) {
            err = "failed to open source GGUF: " + path;
            return false;
        }
        const int64_t split_key = gguf_find_key(ctx, "split.count");
        const int n_split = (split_key >= 0 && gguf_get_kv_type(ctx, split_key) == GGUF_TYPE_UINT16)
            ? (int) gguf_get_val_u16(ctx, split_key)
            : 1;
        gguf_free(ctx);

        if (n_split <= 1) {
            paths.push_back(path);
        } else {
            std::vector<char> prefix(path.size() + 1);
            if (!llama_split_prefix(prefix.data(), prefix.size(), path.c_str(), 0, n_split)) {
                err = path + " is not shard 0 of " + std::to_string(n_split);
                return false;
            }
            for (int i = 0; i < n_split; ++i) {
                std::vector<char> p(path.size() + 64);
                llama_split_path(p.data(), p.size(), prefix.data(), i, n_split);
                paths.emplace_back(p.data());
            }
        }
    }

    for (const auto & p : paths) {
        ggml_context * ctx_meta = nullptr;
        const gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx_meta };
        gguf_context * gctx = gguf_init_from_file(p.c_str(), gp);
        if (!gctx) {
            err = "failed to read source GGUF shard: " + p;
            if (ctx_meta) { ggml_free(ctx_meta); }
            return false;
        }
        const size_t base_off = gguf_get_data_offset(gctx);
        const int64_t nt      = gguf_get_n_tensors(gctx);
        for (int64_t ti = 0; ti < nt; ++ti) {
            const char * name = gguf_get_tensor_name(gctx, ti);
            const ggml_tensor * mt = ggml_get_tensor(ctx_meta, name);
            if (!mt) {
                continue;
            }
            quant_advisor_source_tensor st;
            st.path        = p;
            st.data_offset = base_off + gguf_get_tensor_offset(gctx, ti);
            st.nbytes      = ggml_nbytes(mt);
            st.type        = mt->type;
            st.from_bridge = false;
            for (int d = 0; d < 4; ++d) {
                st.ne[d] = mt->ne[d];
            }
            tensors[name] = std::move(st);
        }
        gguf_free(gctx);
        if (ctx_meta) {
            ggml_free(ctx_meta);
        }
    }
    return true;
}

const quant_advisor_source_tensor * quant_advisor_source_index::find(const std::string & name) const {
    const auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

bool quant_advisor_source_index::read_rows_f32(const std::string & name, int64_t row0, int64_t nr, std::vector<float> & f32_out, std::string & err) const {
    const auto * st = find(name);
    if (!st) {
        err = "source tensor not found: " + name;
        return false;
    }
    const int64_t ne = nr * st->ne[0];
    f32_out.resize((size_t) ne);

    // Fast path: serve float formats directly from host-RAM raw native cache if present
    if (const auto cit = native_cache.find(name); cit != native_cache.end() && cit->second.n_rows > 0) {
        const auto & ce = cit->second;
        if (row0 >= 0 && row0 + nr <= ce.n_rows &&
            (ce.fmt == QA_CUDA_SRC_F32 || ce.fmt == QA_CUDA_SRC_BF16 || ce.fmt == QA_CUDA_SRC_F16 || ce.fmt == QA_CUDA_SRC_MXFP4)) {
            const size_t row_b = ce.data.size() / (size_t) ce.n_rows;
            const uint8_t * ptr = ce.data.data() + (size_t) row0 * row_b;
            const ggml_type src_t = ce.fmt == QA_CUDA_SRC_BF16  ? GGML_TYPE_BF16
                                  : ce.fmt == QA_CUDA_SRC_F16   ? GGML_TYPE_F16
                                  : ce.fmt == QA_CUDA_SRC_MXFP4 ? GGML_TYPE_MXFP4
                                                                : GGML_TYPE_F32;
            dequantize_to_f32(src_t, ptr, f32_out.data(), ne);
            return true;
        }
    }

    if (st->from_bridge) {
#ifdef _WIN32
        err = "safetensors bridge unsupported on Windows";
        return false;
#else
        if (!bridge || bridge->in_fd < 0 || bridge->out_fd < 0) {
            err = "safetensors bridge is not open";
            return false;
        }
        std::lock_guard<std::mutex> lk(bridge->mu);
        const std::string req = "GET " + name + " " + std::to_string(row0) + " " + std::to_string(nr) + "\n";
        uint64_t nbytes = 0;
        if (!write_all(bridge->in_fd, req.data(), req.size()) || !read_all(bridge->out_fd, &nbytes, sizeof(nbytes))) {
            err = "safetensors bridge I/O error reading " + name;
            return false;
        }
        if (nbytes != (size_t) ne * sizeof(float)) {
            err = "safetensors bridge returned " + std::to_string(nbytes) + " bytes for " + name + " (expected " + std::to_string((size_t) ne * sizeof(float)) + ")";
            return false;
        }
        if (!read_all(bridge->out_fd, f32_out.data(), (size_t) nbytes)) {
            err = "safetensors bridge truncated payload for " + name;
            return false;
        }
        return true;
#endif
    }

    std::ifstream fin(st->path, std::ios::binary);
    if (!fin) {
        err = "cannot open source shard: " + st->path;
        return false;
    }
    std::vector<uint8_t> raw;
    if (!read_gguf_raw_rows(fin, *st, row0, nr, raw)) {
        err = "failed reading rows of " + name + " from " + st->path;
        return false;
    }
    dequantize_to_f32(st->type, raw.data(), f32_out.data(), ne);
    return true;
}

bool quant_advisor_source_index::read_rows_native(const std::string & name,
                                                  int64_t row0,
                                                  int64_t nr,
                                                  int & fmt_out,
                                                  std::vector<uint8_t> & data_out,
                                                  std::vector<uint8_t> & scales_out,
                                                  std::string & err) const {
    const auto * st = find(name);
    if (!st) {
        err = "source tensor not found: " + name;
        return false;
    }
    scales_out.clear();

    // Fast path: serve directly from host-RAM raw native cache if present
    if (const auto cit = native_cache.find(name); cit != native_cache.end() && cit->second.n_rows > 0) {
        const auto & ce = cit->second;
        if (row0 >= 0 && row0 + nr <= ce.n_rows) {
            fmt_out = ce.fmt;
            if (row0 == 0 && nr == ce.n_rows) {
                data_out   = ce.data;
                scales_out = ce.scales;
            } else {
                const size_t data_row_b  = ce.data.size() / (size_t) ce.n_rows;
                const size_t scale_row_b = ce.scales.empty() ? 0 : (ce.scales.size() / (size_t) ce.n_rows);
                data_out.assign(
                    ce.data.begin() + (ptrdiff_t) ((size_t) row0 * data_row_b),
                    ce.data.begin() + (ptrdiff_t) ((size_t) (row0 + nr) * data_row_b));
                if (scale_row_b > 0) {
                    scales_out.assign(
                        ce.scales.begin() + (ptrdiff_t) ((size_t) row0 * scale_row_b),
                        ce.scales.begin() + (ptrdiff_t) ((size_t) (row0 + nr) * scale_row_b));
                }
            }
            return true;
        }
    }

    if (st->from_bridge) {
#ifdef _WIN32
        err = "safetensors bridge unsupported on Windows";
        return false;
#else
        if (!bridge || bridge->in_fd < 0 || bridge->out_fd < 0) {
            err = "safetensors bridge is not open";
            return false;
        }
        std::lock_guard<std::mutex> lk(bridge->mu);
        const std::string req = "GET_NATIVE " + name + " " + std::to_string(row0) + " " + std::to_string(nr) + "\n";
        struct __attribute__((packed)) native_hdr {
            uint32_t fmt_id;
            uint64_t data_bytes;
            uint64_t scale_bytes;
        } hdr{};
        if (!write_all(bridge->in_fd, req.data(), req.size()) || !read_all(bridge->out_fd, &hdr, sizeof(hdr))) {
            err = "safetensors bridge I/O error reading native " + name;
            return false;
        }
        if (hdr.data_bytes == 0) {
            err = "safetensors bridge returned empty native payload for " + name;
            return false;
        }
        const bool via_shm = (hdr.fmt_id & 0x80000000u) != 0u;
        fmt_out = (int) (hdr.fmt_id & 0x7FFFFFFFu);
        data_out.resize((size_t) hdr.data_bytes);
        if (via_shm && bridge->shm_ptr && hdr.data_bytes + hdr.scale_bytes <= bridge->shm_size) {
            std::memcpy(data_out.data(), bridge->shm_ptr, (size_t) hdr.data_bytes);
            if (hdr.scale_bytes > 0) {
                scales_out.resize((size_t) hdr.scale_bytes);
                std::memcpy(scales_out.data(), bridge->shm_ptr + (size_t) hdr.data_bytes, (size_t) hdr.scale_bytes);
            }
            return true;
        }
        if (!read_all(bridge->out_fd, data_out.data(), (size_t) hdr.data_bytes)) {
            err = "safetensors bridge truncated native data for " + name;
            return false;
        }
        if (hdr.scale_bytes > 0) {
            scales_out.resize((size_t) hdr.scale_bytes);
            if (!read_all(bridge->out_fd, scales_out.data(), (size_t) hdr.scale_bytes)) {
                err = "safetensors bridge truncated native scales for " + name;
                return false;
            }
        }
        return true;
#endif
    }

    // Direct GGUF native fast path for F32 / BF16 / F16 / MXFP4 (avoids CPU dequantization!)
    if (st->type == GGML_TYPE_F32 || st->type == GGML_TYPE_BF16 || st->type == GGML_TYPE_F16 || st->type == GGML_TYPE_MXFP4) {
        std::ifstream fin(st->path, std::ios::binary);
        if (!fin) {
            err = "cannot open source shard: " + st->path;
            return false;
        }
        if (!read_gguf_raw_rows(fin, *st, row0, nr, data_out)) {
            err = "failed reading native rows of " + name + " from " + st->path;
            return false;
        }
        fmt_out = (st->type == GGML_TYPE_BF16)  ? QA_CUDA_SRC_BF16
                : (st->type == GGML_TYPE_F16)   ? QA_CUDA_SRC_F16
                : (st->type == GGML_TYPE_MXFP4) ? QA_CUDA_SRC_MXFP4
                                                : QA_CUDA_SRC_F32;
        return true;
    }

    // Fallback: dequantize non-float GGUF source (e.g. Q8_0) to F32
    std::vector<float> f32_tmp;
    if (!read_rows_f32(name, row0, nr, f32_tmp, err)) {
        return false;
    }
    fmt_out = QA_CUDA_SRC_F32;
    data_out.resize(f32_tmp.size() * sizeof(float));
    std::memcpy(data_out.data(), f32_tmp.data(), data_out.size());
    return true;
}

void quant_advisor_source_index::prefetch(const std::string & name) const {
#ifndef _WIN32
    if (!is_safetensors || !bridge || bridge->in_fd < 0 || bridge->out_fd < 0) {
        return;
    }
    if (native_cache.find(name) != native_cache.end()) {
        return;
    }
    const auto * st = find(name);
    if (!st || !st->from_bridge) {
        return;
    }
    std::lock_guard<std::mutex> lk(bridge->mu);
    const std::string req = "PREFETCH " + name + "\n";
    std::string ack;
    if (write_all(bridge->in_fd, req.data(), req.size())) {
        (void) read_line(bridge->out_fd, ack);
    }
#else
    (void) name;
#endif
}

bool quant_advisor_source_index::compute_imatrix_mse(const std::string & name,
                                                     ggml_type target_type,
                                                     const std::vector<float> & importance,
                                                     double & mse_out,
                                                     size_t & qbytes_out,
                                                     std::string & err,
                                                     int n_threads) const {
    const auto * st = find(name);
    if (!st) {
        err = "source tensor not found: " + name;
        return false;
    }

    const ggml_type eff = quant_advisor_effective_type(st->ne, true, st->type, target_type);
    const int64_t n_per_row       = st->ne[0];
    const int64_t rows_per_expert = st->ne[1];
    const int64_t n_rows          = st->ne[1] * st->ne[2] * st->ne[3];
    const size_t  q_row_bytes     = ggml_row_size(eff, n_per_row);
    qbytes_out                    = q_row_bytes * (size_t) n_rows;

    const float * imat_ptr = nullptr;
    if (!importance.empty() && importance.size() == (size_t) (st->ne[0] * st->ne[2] * st->ne[3])) {
        imat_ptr = importance.data();
    }

    const int nt = n_threads > 0 ? n_threads : std::max(1, (int) std::thread::hardware_concurrency() - 1);
    constexpr size_t slice_bytes   = 32ull * 1024 * 1024;
    constexpr int64_t rows_per_job = 64;
    const int64_t rows_per_slice   = std::max<int64_t>(1, (int64_t) (slice_bytes / (sizeof(float) * (size_t) n_per_row)) / rows_per_job) * rows_per_job;

    std::vector<float>   f32_orig;
    std::vector<float>   f32_deq;
    std::vector<uint8_t> q_buf;

    double weighted_err = 0.0;
    double weight_sum   = 0.0;

    for (int64_t row0 = 0; row0 < n_rows; row0 += rows_per_slice) {
        const int64_t nr = std::min(rows_per_slice, n_rows - row0);
        const int64_t ne = nr * n_per_row;
        if (!read_rows_f32(name, row0, nr, f32_orig, err)) {
            return false;
        }

        q_buf.resize(q_row_bytes * (size_t) nr);
        std::vector<std::pair<int64_t, int64_t>> jobs;
        for (int64_t r = row0; r < row0 + nr; r = jobs.back().second) {
            jobs.emplace_back(r, std::min({ row0 + nr, r + rows_per_job, (r / rows_per_expert + 1) * rows_per_expert }));
        }

        ggml_quantize_init(eff);
        const std::vector<float> fallback_ones = imat_ptr ? std::vector<float>{} : std::vector<float>((size_t) n_per_row, 1.0f);
        parallel_for_range((int) jobs.size(), nt, [&](int j) {
            const int64_t r0 = jobs[j].first;
            const int64_t r1 = jobs[j].second;
            const float * im = imat_ptr ? imat_ptr + (r0 / rows_per_expert) * n_per_row : fallback_ones.data();
            ggml_quantize_chunk(eff, f32_orig.data(), q_buf.data(), (r0 - row0) * n_per_row, r1 - r0, n_per_row, im);
        });

        f32_deq.resize((size_t) ne);
        dequantize_to_f32(eff, q_buf.data(), f32_deq.data(), ne);

        for (int64_t r = 0; r < nr; ++r) {
            const int64_t global_r = row0 + r;
            const float * im = imat_ptr ? imat_ptr + (global_r / rows_per_expert) * n_per_row : nullptr;
            const float * a  = f32_orig.data() + r * n_per_row;
            const float * b  = f32_deq.data()  + r * n_per_row;
            for (int64_t c = 0; c < n_per_row; ++c) {
                const double d = (double) a[c] - (double) b[c];
                const double w = im ? (double) std::max(0.0f, im[c]) : 1.0;
                weighted_err += w * d * d;
                weight_sum   += w;
            }
        }
    }

    mse_out = weight_sum > 0.0 ? weighted_err / weight_sum : 0.0;
    return true;
}

bool quant_advisor_source_index::compute_imatrix_mse_multi(const std::string & name,
                                                           const std::vector<ggml_type> & types,
                                                           const std::vector<float> & importance,
                                                           std::vector<double> & mse_out,
                                                           std::vector<size_t> & qbytes_out,
                                                           std::string & err,
                                                           int n_threads) const {
    const auto * st = find(name);
    if (!st) {
        err = "source tensor not found: " + name;
        return false;
    }

    const size_t n_types = types.size();
    mse_out.assign(n_types, 0.0);
    qbytes_out.assign(n_types, 0);

    const int64_t n_per_row       = st->ne[0];
    const int64_t rows_per_expert = st->ne[1];
    const int64_t n_rows          = st->ne[1] * st->ne[2] * st->ne[3];

    std::vector<ggml_type> effs(n_types);
    std::vector<size_t>    q_row_bytes(n_types);
    for (size_t k = 0; k < n_types; ++k) {
        effs[k]        = quant_advisor_effective_type(st->ne, true, st->type, types[k]);
        q_row_bytes[k] = ggml_row_size(effs[k], n_per_row);
        qbytes_out[k]  = q_row_bytes[k] * (size_t) n_rows;
    }

    const float * imat_ptr = nullptr;
    if (!importance.empty() && importance.size() == (size_t) (st->ne[0] * st->ne[2] * st->ne[3])) {
        imat_ptr = importance.data();
    }

    const int nt = n_threads > 0 ? n_threads : std::max(1, (int) std::thread::hardware_concurrency() - 1);
    constexpr size_t slice_bytes   = 32ull * 1024 * 1024;
    constexpr int64_t rows_per_job = 64;
    const int64_t rows_per_slice   = std::max<int64_t>(1, (int64_t) (slice_bytes / (sizeof(float) * (size_t) n_per_row)) / rows_per_job) * rows_per_job;

    std::vector<float>   f32_orig;
    std::vector<float>   f32_deq;
    std::vector<uint8_t> q_buf;

    std::vector<double> weighted_err(n_types, 0.0);
    double weight_sum = 0.0;

    for (int64_t row0 = 0; row0 < n_rows; row0 += rows_per_slice) {
        const int64_t nr = std::min(rows_per_slice, n_rows - row0);
        const int64_t ne = nr * n_per_row;
        if (!read_rows_f32(name, row0, nr, f32_orig, err)) {
            return false;
        }

        // Accumulate weight_sum once for this slice
        for (int64_t r = 0; r < nr; ++r) {
            const int64_t global_r = row0 + r;
            const float * im = imat_ptr ? imat_ptr + (global_r / rows_per_expert) * n_per_row : nullptr;
            if (im) {
                for (int64_t c = 0; c < n_per_row; ++c) {
                    weight_sum += (double) std::max(0.0f, im[c]);
                }
            } else {
                weight_sum += (double) n_per_row;
            }
        }

        std::vector<std::pair<int64_t, int64_t>> jobs;
        for (int64_t r = row0; r < row0 + nr; r = jobs.back().second) {
            jobs.emplace_back(r, std::min({ row0 + nr, r + rows_per_job, (r / rows_per_expert + 1) * rows_per_expert }));
        }

        const std::vector<float> fallback_ones = imat_ptr ? std::vector<float>{} : std::vector<float>((size_t) n_per_row, 1.0f);
        for (size_t k = 0; k < n_types; ++k) {
            ggml_quantize_init(effs[k]);
            q_buf.resize(q_row_bytes[k] * (size_t) nr);
            parallel_for_range((int) jobs.size(), nt, [&](int j) {
                const int64_t r0 = jobs[j].first;
                const int64_t r1 = jobs[j].second;
                const float * im = imat_ptr ? imat_ptr + (r0 / rows_per_expert) * n_per_row : fallback_ones.data();
                ggml_quantize_chunk(effs[k], f32_orig.data(), q_buf.data(), (r0 - row0) * n_per_row, r1 - r0, n_per_row, im);
            });

            f32_deq.resize((size_t) ne);
            dequantize_to_f32(effs[k], q_buf.data(), f32_deq.data(), ne);

            double err_k = 0.0;
            for (int64_t r = 0; r < nr; ++r) {
                const int64_t global_r = row0 + r;
                const float * im = imat_ptr ? imat_ptr + (global_r / rows_per_expert) * n_per_row : nullptr;
                const float * a  = f32_orig.data() + r * n_per_row;
                const float * b  = f32_deq.data()  + r * n_per_row;
                for (int64_t c = 0; c < n_per_row; ++c) {
                    const double d = (double) a[c] - (double) b[c];
                    const double w = im ? (double) std::max(0.0f, im[c]) : 1.0;
                    err_k += w * d * d;
                }
            }
            weighted_err[k] += err_k;
        }
    }

    for (size_t k = 0; k < n_types; ++k) {
        mse_out[k] = weight_sum > 0.0 ? weighted_err[k] / weight_sum : 0.0;
    }
    return true;
}

quant_advisor_raw_scratch::~quant_advisor_raw_scratch() {
    release();
}

uint8_t * quant_advisor_raw_scratch::ensure(size_t need_bytes) {
    if (need_bytes == 0) {
        return data;
    }
    if (need_bytes <= cap && data != nullptr) {
        return data;
    }
    if (data) {
        std::free(data);
        data = nullptr;
        cap  = 0;
    }
    data = static_cast<uint8_t *>(std::malloc(need_bytes));
    if (data) {
        cap = need_bytes;
    }
    return data;
}

void quant_advisor_raw_scratch::release() {
    if (data) {
        std::free(data);
        data = nullptr;
        cap  = 0;
    }
}

void quant_advisor_swap_scratch::release() {
    quantized.release();
    f32_buf.clear();
    f32_buf.shrink_to_fit();
    nat_data.clear();
    nat_data.shrink_to_fit();
    nat_scales.clear();
    nat_scales.shrink_to_fit();
}

quant_advisor_swap_guard::~quant_advisor_swap_guard() {
    std::string ignore_err;
    restore(ignore_err);
    scratch.release();
}

namespace {

bool restore_saved_entry(quant_advisor_saved_tensor & sv,
                         const quant_advisor_source_index * source,
                         const std::function<bool(ggml_backend_buffer_t, ggml_backend_buffer_t)> & replace_owned_buffer,
                         std::string & err) {
    if (!sv.tensor) {
        return true;
    }
    if (sv.sparse_rows) {
        const size_t row_bytes = ggml_row_size(sv.tensor->type, sv.tensor->ne[0]);
        uint8_t * dst_base = (uint8_t *) sv.tensor->data;
        if (dst_base && sv.sparse_orig_bytes.size() == sv.sparse_row_ids.size() * row_bytes) {
            for (size_t k = 0; k < sv.sparse_row_ids.size(); ++k) {
                std::memcpy(dst_base + (size_t) sv.sparse_row_ids[k] * row_bytes,
                            sv.sparse_orig_bytes.data() + k * row_bytes,
                            row_bytes);
            }
        }
        sv.sparse_row_ids.clear();
        sv.sparse_orig_bytes.clear();
        return true;
    }
    if (sv.in_place) {
        if (source) {
            const auto * st = source->find(sv.src_name);
            if (st && !st->from_bridge) {
                std::ifstream fin(st->path, std::ios::binary);
                if (fin) {
                    const int64_t n_rows     = st->ne[1] * st->ne[2] * st->ne[3];
                    const size_t  row_bytes  = ggml_row_size(st->type, st->ne[0]);
                    const int64_t slice_rows = std::max<int64_t>(1, (int64_t) ((64ull * 1024 * 1024) / std::max<size_t>(1, row_bytes)));
                    std::vector<uint8_t> buf;
                    for (int64_t r0 = 0; r0 < n_rows; r0 += slice_rows) {
                        const int64_t nr = std::min(slice_rows, n_rows - r0);
                        if (read_gguf_raw_rows(fin, *st, r0, nr, buf)) {
                            ggml_backend_tensor_set(sv.tensor, buf.data(), (size_t) r0 * row_bytes, buf.size());
                        } else {
                            err = "swapper: failed restoring " + sv.src_name;
                            return false;
                        }
                    }
                }
            }
        }
    } else {
        if (sv.temp_buffer) {
            ggml_backend_buffer_free(sv.temp_buffer);
            sv.temp_buffer = nullptr;
        }
        sv.tensor->type = sv.orig_type;
        for (int d = 0; d < 4; ++d) {
            sv.tensor->nb[d] = sv.orig_nb[d];
        }
        if (sv.evicted_orig) {
            ggml_backend_buffer_type_t rbuft = sv.evicted_orig_buft ? sv.evicted_orig_buft : ggml_backend_cpu_buffer_type();
            const size_t alloc_sz = std::max(ggml_backend_buft_get_alloc_size(rbuft, sv.tensor), sv.evicted_orig_bytes.size() + 256);
            ggml_backend_buffer_t rbuf = ggml_backend_buft_alloc_buffer(rbuft, alloc_sz);
            if (!rbuf) {
                rbuft = ggml_backend_cpu_buffer_type();
                rbuf  = ggml_backend_buft_alloc_buffer(rbuft, std::max(ggml_backend_buft_get_alloc_size(rbuft, sv.tensor), sv.evicted_orig_bytes.size() + 256));
            }
            if (!rbuf) {
                err = "swapper: failed restoring evicted buffer for " + sv.src_name;
                return false;
            }
            ggml_backend_buffer_set_usage(rbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            sv.tensor->buffer = rbuf;
            sv.tensor->data   = ggml_backend_buffer_get_base(rbuf);
            ggml_backend_buffer_init_tensor(rbuf, sv.tensor);
            ggml_backend_tensor_set(sv.tensor, sv.evicted_orig_bytes.data(), 0, sv.evicted_orig_bytes.size());
            if (replace_owned_buffer) {
                replace_owned_buffer(nullptr, rbuf);
            }
            sv.evicted_orig_bytes.clear();
            sv.evicted_orig_bytes.shrink_to_fit();
            sv.evicted_orig = false;
        } else {
            sv.tensor->data   = sv.orig_data;
            sv.tensor->buffer = sv.orig_buffer;
        }
    }
    return true;
}

bool swap_single_tensor(const llama_model * model,
                        const quant_advisor_source_index & src,
                        const quant_advisor_blended_imatrix * imat,
                        const std::string & name,
                        ggml_type eff_type,
                        int nt,
                        std::vector<quant_advisor_saved_tensor> & saved,
                        bool & types_changed,
                        std::string & err,
                        const std::function<bool(ggml_backend_buffer_t, ggml_backend_buffer_t)> & replace_owned_buffer,
                        quant_advisor_swap_scratch & scratch,
                        const std::string & prefetch_next = "",
                        std::map<ggml_tensor *, quant_advisor_saved_tensor> * carried_evictions = nullptr,
                        const std::vector<int64_t> * sparse_rows_ptr = nullptr) {
    const auto * st = src.find(name);
    if (!st) {
        err = "swapper: source tensor missing in index: " + name;
        return false;
    }
    const std::vector<ggml_tensor *> copies = llama_quant_get_tensors(model, name.c_str());
    if (copies.empty()) {
        return true;
    }

    const int64_t n_per_row       = st->ne[0];
    const int64_t rows_per_expert = st->ne[1];
    const int64_t n_rows          = st->ne[1] * st->ne[2] * st->ne[3];
    const size_t  q_row_bytes     = ggml_row_size(eff_type, n_per_row);
    const size_t  q_total_bytes   = q_row_bytes * (size_t) n_rows;

    // Sparse active-row in-place fake-quant fast path for giant host-RAM lookup tables (e.g. 195 GiB Engram PLE):
    // quantizes and patches ONLY the exact active rows touched by the probe tokens (~10-50k rows vs 768M rows),
    // reducing swap RAM from ~300 GiB to ~12 MiB and swap latency from minutes to ~20 ms.
    const bool force_sparse = (std::getenv("QA_FORCE_SPARSE_PLE") != nullptr && std::atoi(std::getenv("QA_FORCE_SPARSE_PLE")) != 0);
    if (sparse_rows_ptr && !sparse_rows_ptr->empty() && copies.size() == 1 &&
        (q_total_bytes > (256ull * 1024 * 1024) || force_sparse)) {
        ggml_tensor * t = copies[0];
        const bool host_ok = t && t->data && t->buffer && ggml_backend_buffer_is_host(t->buffer);
        const bool type_ok = host_ok && (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_BF16 ||
                                         t->type == GGML_TYPE_F16  || t->type == GGML_TYPE_F32);
        if (type_ok) {
            std::vector<int64_t> active;
            active.reserve(sparse_rows_ptr->size());
            for (int64_t r : *sparse_rows_ptr) {
                if (r >= 0 && r < n_rows) {
                    active.push_back(r);
                }
            }
            if (!active.empty()) {
                const size_t orig_row_bytes = ggml_row_size(t->type, n_per_row);
                const size_t K = active.size();
                uint8_t * base = (uint8_t *) t->data;

                quant_advisor_saved_tensor sv;
                sv.tensor      = t;
                sv.in_place    = true;
                sv.sparse_rows = true;
                sv.src_name    = name;
                sv.sparse_row_ids = std::move(active);
                sv.sparse_orig_bytes.resize(K * orig_row_bytes);

                std::vector<float> f32_rows(K * (size_t) n_per_row);
                for (size_t k = 0; k < K; ++k) {
                    const uint8_t * src_row = base + (size_t) sv.sparse_row_ids[k] * orig_row_bytes;
                    std::memcpy(sv.sparse_orig_bytes.data() + k * orig_row_bytes, src_row, orig_row_bytes);
                    dequantize_to_f32(t->type, src_row, f32_rows.data() + k * (size_t) n_per_row, n_per_row);
                }

                std::vector<uint8_t> q_rows(K * q_row_bytes);
                if (eff_type == GGML_TYPE_F32 || eff_type == GGML_TYPE_BF16 || eff_type == GGML_TYPE_F16) {
                    convert_from_f32(eff_type, f32_rows.data(), q_rows.data(), (int64_t) K * n_per_row);
                } else {
                    ggml_quantize_init(eff_type);
                    const std::vector<float> ones((size_t) n_per_row, 1.0f);
                    const int64_t r_per_job = std::max<int64_t>(1, ((int64_t) K + nt - 1) / std::max(1, nt));
                    const int n_jobs = (int) (((int64_t) K + r_per_job - 1) / r_per_job);
                    parallel_for_range(n_jobs, nt, [&](int j) {
                        const int64_t r0 = (int64_t) j * r_per_job;
                        const int64_t r1 = std::min<int64_t>((int64_t) K, r0 + r_per_job);
                        if (r0 < r1) {
                            ggml_quantize_chunk(eff_type, f32_rows.data(), q_rows.data(), r0 * n_per_row, r1 - r0, n_per_row, ones.data());
                        }
                    });
                }

                dequantize_to_f32(eff_type, q_rows.data(), f32_rows.data(), (int64_t) K * n_per_row);

                std::vector<uint8_t> re_rows(K * orig_row_bytes);
                if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16) {
                    convert_from_f32(t->type, f32_rows.data(), re_rows.data(), (int64_t) K * n_per_row);
                } else {
                    ggml_quantize_init(t->type);
                    const std::vector<float> ones((size_t) n_per_row, 1.0f);
                    const int64_t r_per_job = std::max<int64_t>(1, ((int64_t) K + nt - 1) / std::max(1, nt));
                    const int n_jobs = (int) (((int64_t) K + r_per_job - 1) / r_per_job);
                    parallel_for_range(n_jobs, nt, [&](int j) {
                        const int64_t r0 = (int64_t) j * r_per_job;
                        const int64_t r1 = std::min<int64_t>((int64_t) K, r0 + r_per_job);
                        if (r0 < r1) {
                            ggml_quantize_chunk(t->type, f32_rows.data(), re_rows.data(), r0 * n_per_row, r1 - r0, n_per_row, ones.data());
                        }
                    });
                }

                for (size_t k = 0; k < K; ++k) {
                    std::memcpy(base + (size_t) sv.sparse_row_ids[k] * orig_row_bytes,
                                re_rows.data() + k * orig_row_bytes,
                                orig_row_bytes);
                }
                LOG_INF("swapper: sparse-row fake-quant %s -> %s (%zu / %lld active rows, %.1f MiB backup)\n",
                        name.c_str(), ggml_type_name(eff_type), K, (long long) n_rows,
                        (double) sv.sparse_orig_bytes.size() / (1024.0 * 1024.0));
                saved.push_back(std::move(sv));
                return true;
            }
        }
    }

    std::vector<float> imp = imat ? imat->importance_for(name) : std::vector<float>{};
    const int64_t n_experts = std::max<int64_t>(1, st->ne[2] * st->ne[3]);
    const float * imat_ptr = (!imp.empty() && imp.size() == (size_t) (st->ne[0] * st->ne[2] * st->ne[3])) ? imp.data() : nullptr;

    uint8_t * quantized_all = scratch.quantized.ensure(q_total_bytes);
    if (q_total_bytes > 0 && !quantized_all) {
        err = "swapper: failed to allocate host scratch (" + std::to_string(q_total_bytes) + " bytes) for " + name;
        return false;
    }
    constexpr size_t slice_bytes   = 256ull * 1024 * 1024;
    constexpr int64_t rows_per_job = 64;
    const int64_t rows_per_slice   = std::max<int64_t>(1, (int64_t) (slice_bytes / (sizeof(float) * (size_t) n_per_row)) / rows_per_job) * rows_per_job;

    std::vector<float> & f32_buf = scratch.f32_buf;

    // Unquantized float fast path (F32 / BF16 / F16 — supports native float windows & baselines without forcing Q8_0!)
    bool used_cuda = false;
    if (eff_type == GGML_TYPE_MXFP4) {
        // Native MXFP4 exact passthrough (avoids decode+re-encode roundtrip when restoring or probing mxfp4 on MXFP4 weights)
        const auto * cached_nat = src.find_native_cache(name);
        if (cached_nat && cached_nat->fmt == QA_CUDA_SRC_MXFP4 &&
            cached_nat->n_rows == n_rows && cached_nat->ne0 == n_per_row &&
            cached_nat->data.size() >= q_total_bytes) {
            std::memcpy(quantized_all, cached_nat->data.data(), q_total_bytes);
            if (!prefetch_next.empty()) {
                src.prefetch(prefetch_next);
            }
            used_cuda = true;
        } else {
            int src_fmt = QA_CUDA_SRC_F32;
            std::vector<uint8_t> & nat_data   = scratch.nat_data;
            std::vector<uint8_t> & nat_scales = scratch.nat_scales;
            std::string nat_err;
            if (src.read_rows_native(name, 0, n_rows, src_fmt, nat_data, nat_scales, nat_err) &&
                src_fmt == QA_CUDA_SRC_MXFP4 && nat_data.size() >= q_total_bytes) {
                std::memcpy(quantized_all, nat_data.data(), q_total_bytes);
                if (!prefetch_next.empty()) {
                    src.prefetch(prefetch_next);
                }
                used_cuda = true;
            }
        }
    }
    if (!used_cuda && (eff_type == GGML_TYPE_F32 || eff_type == GGML_TYPE_BF16 || eff_type == GGML_TYPE_F16)) {
        int src_fmt = QA_CUDA_SRC_F32;
        std::vector<uint8_t> & nat_data   = scratch.nat_data;
        std::vector<uint8_t> & nat_scales = scratch.nat_scales;
        std::string nat_err;
        const bool got_nat = src.read_rows_native(name, 0, n_rows, src_fmt, nat_data, nat_scales, nat_err);
        const bool exact_match = got_nat && (
            (eff_type == GGML_TYPE_F32  && src_fmt == QA_CUDA_SRC_F32)  ||
            (eff_type == GGML_TYPE_BF16 && src_fmt == QA_CUDA_SRC_BF16) ||
            (eff_type == GGML_TYPE_F16  && src_fmt == QA_CUDA_SRC_F16));
        if (exact_match && nat_data.size() >= q_total_bytes) {
            std::memcpy(quantized_all, nat_data.data(), q_total_bytes);
            if (!prefetch_next.empty()) {
                src.prefetch(prefetch_next);
            }
            used_cuda = true;
        } else {
            for (int64_t row0 = 0; row0 < n_rows; row0 += rows_per_slice) {
                const int64_t nr = std::min(rows_per_slice, n_rows - row0);
                if (!src.read_rows_f32(name, row0, nr, f32_buf, err)) {
                    return false;
                }
                if (row0 == 0 && !prefetch_next.empty()) {
                    src.prefetch(prefetch_next);
                }
                uint8_t * dst_slice = quantized_all + (size_t) row0 * q_row_bytes;
                convert_from_f32(eff_type, f32_buf.data(), dst_slice, nr * n_per_row);
            }
            used_cuda = true;
        }
    }

    // Phase 2 & 2b fast path: direct native (MXFP8/BF16/F16/F32) -> multi-GPU CUDA quantization
    if (!used_cuda && qa_cuda_quant_available() > 0 && qa_cuda_quant_supports_type((int) eff_type)) {
        // Zero-copy fast path when full native tensor is already resident in host-RAM native_cache
        const auto * cached_nat = src.find_native_cache(name);
        if (cached_nat && cached_nat->fmt != QA_CUDA_SRC_MXFP4 &&
            cached_nat->n_rows == n_rows && cached_nat->ne0 == n_per_row) {
            const int rc = qa_cuda_quantize_rows(
                (int) eff_type,
                cached_nat->fmt,
                cached_nat->data.data(),
                cached_nat->scales.empty() ? nullptr : cached_nat->scales.data(),
                quantized_all,
                n_rows,
                n_per_row,
                rows_per_expert,
                imat_ptr,
                imat_ptr ? n_experts : 0,
                0);
            if (rc == 0) {
                used_cuda = true;
            }
        }
    }
    if (!used_cuda && qa_cuda_quant_available() > 0 && qa_cuda_quant_supports_type((int) eff_type)) {
        // Align slice rows to rows_per_expert when n_experts > 1 so imatrix indexing per slice is exact
        const int64_t target_rows_cuda = std::max<int64_t>(rows_per_slice, (int64_t) ((512ull * 1024 * 1024) / std::max<size_t>(1, (size_t) n_per_row)));
        int64_t cuda_rows_per_slice = target_rows_cuda;
        if (n_experts > 1 && rows_per_expert > 0) {
            const int64_t exp_per_slice = std::max<int64_t>(1, target_rows_cuda / rows_per_expert);
            cuda_rows_per_slice = exp_per_slice * rows_per_expert;
        }

        std::vector<uint8_t> & nat_data   = scratch.nat_data;
        std::vector<uint8_t> & nat_scales = scratch.nat_scales;
        used_cuda = true;
        for (int64_t row0 = 0; row0 < n_rows; row0 += cuda_rows_per_slice) {
            const int64_t nr = std::min(cuda_rows_per_slice, n_rows - row0);
            int src_fmt = QA_CUDA_SRC_F32;
            if (!src.read_rows_native(name, row0, nr, src_fmt, nat_data, nat_scales, err)) {
                return false;
            }
            if (row0 == 0 && !prefetch_next.empty()) {
                src.prefetch(prefetch_next);
            }
            const int64_t exp0   = (n_experts > 1) ? (row0 / rows_per_expert) : 0;
            const float * im_sub = imat_ptr ? (imat_ptr + exp0 * n_per_row) : nullptr;
            const int64_t im_exp = imat_ptr ? std::max<int64_t>(1, n_experts - exp0) : 0;
            uint8_t * dst_slice  = quantized_all + (size_t) row0 * q_row_bytes;

            const void    * cuda_src_ptr = nat_data.data();
            const uint8_t * cuda_scl_ptr = nat_scales.empty() ? nullptr : nat_scales.data();
            int          cuda_src_fmt = src_fmt;
            if (src_fmt == QA_CUDA_SRC_MXFP4) {
                f32_buf.resize((size_t) nr * (size_t) n_per_row);
                const size_t src_row_bytes = ggml_row_size(GGML_TYPE_MXFP4, n_per_row);
                const int64_t r_per_job = std::max<int64_t>(1, (nr + nt - 1) / std::max(1, nt));
                const int n_jobs = (int) ((nr + r_per_job - 1) / r_per_job);
                parallel_for_range(n_jobs, nt, [&](int j) {
                    const int64_t r0 = (int64_t) j * r_per_job;
                    const int64_t r1 = std::min(nr, r0 + r_per_job);
                    if (r0 < r1) {
                        dequantize_to_f32(
                            GGML_TYPE_MXFP4,
                            nat_data.data() + (size_t) r0 * src_row_bytes,
                            f32_buf.data() + (size_t) r0 * (size_t) n_per_row,
                            (r1 - r0) * n_per_row);
                    }
                });
                cuda_src_ptr = f32_buf.data();
                cuda_scl_ptr = nullptr;
                cuda_src_fmt = QA_CUDA_SRC_F32;
            }

            const int rc = qa_cuda_quantize_rows(
                (int) eff_type,
                cuda_src_fmt,
                cuda_src_ptr,
                cuda_scl_ptr,
                dst_slice,
                nr,
                n_per_row,
                rows_per_expert,
                im_sub,
                im_exp,
                0);
            if (rc != 0) {
                // GPU headroom unavailable or runtime error -> cleanly fall back to CPU path for full tensor
                used_cuda = false;
                break;
            }
        }
    }

    if (!used_cuda) {
        ggml_quantize_init(eff_type);
        const std::vector<float> fallback_ones = imat_ptr ? std::vector<float>{} : std::vector<float>((size_t) n_per_row, 1.0f);
        for (int64_t row0 = 0; row0 < n_rows; row0 += rows_per_slice) {
            const int64_t nr = std::min(rows_per_slice, n_rows - row0);
            if (!src.read_rows_f32(name, row0, nr, f32_buf, err)) {
                return false;
            }
            if (row0 == 0 && !prefetch_next.empty()) {
                // Current tensor is now materialized in provider cache; overlap next tensor's MXFP8 dequant with C++ quantization!
                src.prefetch(prefetch_next);
            }

            std::vector<std::pair<int64_t, int64_t>> jobs;
            for (int64_t r = row0; r < row0 + nr; r = jobs.back().second) {
                jobs.emplace_back(r, std::min({ row0 + nr, r + rows_per_job, (r / rows_per_expert + 1) * rows_per_expert }));
            }

            uint8_t * dst_slice = quantized_all + (size_t) row0 * q_row_bytes;
            parallel_for_range((int) jobs.size(), nt, [&](int j) {
                const int64_t r0 = jobs[j].first;
                const int64_t r1 = jobs[j].second;
                const float * im = imat_ptr ? imat_ptr + (r0 / rows_per_expert) * n_per_row : fallback_ones.data();
                ggml_quantize_chunk(eff_type, f32_buf.data(), dst_slice, (r0 - row0) * n_per_row, r1 - r0, n_per_row, im);
            });
        }
    }

    for (ggml_tensor * t : copies) {
        quant_advisor_saved_tensor * carried = nullptr;
        if (carried_evictions) {
            auto cit = carried_evictions->find(t);
            if (cit != carried_evictions->end()) {
                carried = &cit->second;
            }
        }
        const bool loaded_is_float = !carried && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16);
        if (loaded_is_float && !st->from_bridge && st->type == t->type) {
            // Path A: fake-quantize in-place on BF16/F16 GGUF
            const size_t dst_row_bytes = ggml_row_size(t->type, n_per_row);
            std::vector<uint8_t> staged;
            const bool use_staged = !ggml_backend_buffer_is_host(t->buffer);
            if (use_staged) {
                staged.resize(ggml_nbytes(t));
            }
            std::vector<uint8_t> deq_slice;
            for (int64_t row0 = 0; row0 < n_rows; row0 += rows_per_slice) {
                const int64_t nr = std::min(rows_per_slice, n_rows - row0);
                const int64_t ne = nr * n_per_row;
                f32_buf.resize((size_t) ne);
                dequantize_to_f32(eff_type, quantized_all + (size_t) row0 * q_row_bytes, f32_buf.data(), ne);
                deq_slice.resize((size_t) nr * dst_row_bytes);
                convert_from_f32(t->type, f32_buf.data(), deq_slice.data(), ne);
                if (use_staged) {
                    std::memcpy(staged.data() + (size_t) row0 * dst_row_bytes, deq_slice.data(), deq_slice.size());
                } else {
                    ggml_backend_tensor_set(t, deq_slice.data(), (size_t) row0 * dst_row_bytes, deq_slice.size());
                }
            }
            if (use_staged) {
                ggml_backend_tensor_set(t, staged.data(), 0, staged.size());
            }

            quant_advisor_saved_tensor sv;
            sv.tensor   = t;
            sv.in_place = true;
            sv.src_name = name;
            saved.push_back(std::move(sv));
        } else {
            // Path B: standalone backend buffer swap (handles quantized working models & safetensors sources!)
            quant_advisor_saved_tensor sv;
            ggml_backend_buffer_type_t buft = nullptr;
            size_t orig_nbytes = 0;
            if (carried) {
                // Reuse already-evicted host backup directly (skipping redundant H2D+D2H round-trip!)
                sv = std::move(*carried);
                carried_evictions->erase(t);
                sv.temp_buffer = nullptr;
                buft = sv.evicted_orig_buft ? sv.evicted_orig_buft : ggml_backend_cpu_buffer_type();
            } else {
                sv.tensor      = t;
                sv.in_place    = false;
                sv.src_name    = name;
                sv.orig_type   = t->type;
                for (int d = 0; d < 4; ++d) {
                    sv.orig_nb[d] = t->nb[d];
                }
                sv.orig_data   = t->data;
                sv.orig_buffer = t->buffer;
                orig_nbytes    = ggml_nbytes(t);
                buft           = ggml_backend_buffer_get_type(sv.orig_buffer);
            }

            recompute_strides(t, eff_type);
            const size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, t);
            const size_t need_size  = std::max(alloc_size, q_total_bytes + 256);

            // Leave generous headroom on GPUs (especially CUDA0, which hosts packed compute + op_offload buffers)
            constexpr size_t gpu_reserve = 4096ull * 1024 * 1024;
            ggml_backend_buffer_t tmp_buf = nullptr;
            ggml_backend_dev_t orig_dev   = ggml_backend_buft_get_device(buft);
            ggml_backend_dev_t gpu0_dev   = nullptr;
            for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
                ggml_backend_dev_t d = ggml_backend_dev_get(di);
                if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    gpu0_dev = d;
                    break;
                }
            }
            const bool orig_is_gpu = orig_dev && ggml_backend_dev_type(orig_dev) == GGML_BACKEND_DEVICE_TYPE_GPU;
            bool orig_has_room = orig_is_gpu;
            if (orig_is_gpu) {
                size_t free_b = 0, total_b = 0;
                ggml_backend_dev_memory(orig_dev, &free_b, &total_b);
                const size_t res = sv.evicted_orig
                    ? ((orig_dev == gpu0_dev) ? (6144ull * 1024 * 1024) : (2048ull * 1024 * 1024))
                    : ((orig_dev == gpu0_dev) ? (10240ull * 1024 * 1024) : gpu_reserve);
                if (free_b < need_size + res) {
                    orig_has_room = false;
                }
            }
            // Tight-VRAM eviction: when swapping a standalone stream-loaded GPU weight buffer
            // (e.g. full-recipe `verify` on 1xH100 or 6xH200) and free VRAM is tight, evict the
            // old larger weight buffer to host RAM and free its GPU allocation FIRST so the
            // smaller quantized replacement stays 100% on GPU (splits=1 instead of spilling to CPU!).
            if (orig_is_gpu && !orig_has_room && !sv.evicted_orig && replace_owned_buffer && sv.orig_buffer && orig_nbytes > 0) {
                t->type = sv.orig_type;
                for (int d = 0; d < 4; ++d) {
                    t->nb[d] = sv.orig_nb[d];
                }
                sv.evicted_orig_bytes.resize(orig_nbytes);
                ggml_backend_tensor_get(t, sv.evicted_orig_bytes.data(), 0, orig_nbytes);
                if (replace_owned_buffer(sv.orig_buffer, nullptr)) {
                    sv.evicted_orig      = true;
                    sv.evicted_orig_buft = buft;
                    sv.orig_buffer       = nullptr;
                    sv.orig_data         = nullptr;
                    recompute_strides(t, eff_type);
                    size_t free_after = 0, total_after = 0;
                    ggml_backend_dev_memory(orig_dev, &free_after, &total_after);
                    const size_t evict_res = (orig_dev == gpu0_dev) ? (6144ull * 1024 * 1024) : (2048ull * 1024 * 1024);
                    if (free_after >= need_size + evict_res) {
                        orig_has_room = true;
                    }
                } else {
                    sv.evicted_orig_bytes.clear();
                    sv.evicted_orig_bytes.shrink_to_fit();
                    recompute_strides(t, eff_type);
                }
            }
            if (orig_has_room) {
                tmp_buf = ggml_backend_buft_alloc_buffer(buft, need_size);
            }
            if (!tmp_buf && orig_is_gpu) {
                for (size_t di = 0; di < ggml_backend_dev_count() && !tmp_buf; ++di) {
                    ggml_backend_dev_t dev = ggml_backend_dev_get(di);
                    if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || dev == orig_dev || dev == gpu0_dev) {
                        continue;
                    }
                    size_t free_b = 0, total_b = 0;
                    ggml_backend_dev_memory(dev, &free_b, &total_b);
                    if (free_b >= need_size + gpu_reserve) {
                        ggml_backend_buffer_type_t alt_buft = ggml_backend_dev_buffer_type(dev);
                        const size_t alt_size = std::max(ggml_backend_buft_get_alloc_size(alt_buft, t), q_total_bytes + 256);
                        tmp_buf = ggml_backend_buft_alloc_buffer(alt_buft, alt_size);
                        if (tmp_buf) {
                            types_changed = true;
                        }
                    }
                }
            }
            if (!tmp_buf) {
                ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
                const size_t cpu_size = std::max(ggml_backend_buft_get_alloc_size(cpu_buft, t), q_total_bytes + 256);
                tmp_buf = ggml_backend_buft_alloc_buffer(cpu_buft, cpu_size);
                if (tmp_buf) {
                    types_changed = true;
                }
            }
            if (!tmp_buf) {
                if (sv.evicted_orig) {
                    std::string r_err;
                    restore_saved_entry(sv, &src, replace_owned_buffer, r_err);
                } else {
                    t->type = sv.orig_type;
                    for (int d = 0; d < 4; ++d) {
                        t->nb[d] = sv.orig_nb[d];
                    }
                }
                err = "swapper: failed to allocate standalone buffer (" + std::to_string(need_size) + " bytes) on " + ggml_backend_buft_name(buft);
                return false;
            }
            ggml_backend_buffer_set_usage(tmp_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            sv.temp_buffer = tmp_buf;

            if (sv.orig_type != eff_type) {
                types_changed = true;
            }
            t->buffer = tmp_buf;
            t->data   = ggml_backend_buffer_get_base(tmp_buf);
            ggml_backend_buffer_init_tensor(tmp_buf, t);
            ggml_backend_tensor_set(t, quantized_all, 0, q_total_bytes);

            saved.push_back(std::move(sv));
        }
    }
    return true;
}

} // namespace

bool quant_advisor_swap_guard::apply(const llama_model * model,
                                     const quant_advisor_source_index & src,
                                     const quant_advisor_blended_imatrix * imat,
                                     const std::map<std::string, ggml_type> & overrides,
                                     std::string & err,
                                     int n_threads) {
    if (!saved.empty()) {
        if (!restore(err)) {
            return false;
        }
    }
    source        = &src;
    types_changed = false;

    const int nt = n_threads > 0 ? n_threads : std::max(1, (int) std::thread::hardware_concurrency());

    std::vector<std::pair<std::string, ggml_type>> to_swap;
    to_swap.reserve(overrides.size());
    for (const auto & [name, req_type] : overrides) {
        const auto * st = src.find(name);
        if (!st) {
            err = "swapper: source tensor missing in index: " + name;
            restore(err);
            return false;
        }
        const std::vector<ggml_tensor *> copies = llama_quant_get_tensors(model, name.c_str());
        if (copies.empty()) {
            continue;
        }

        const ggml_type eff_type = quant_advisor_effective_type(st->ne, true, st->type, req_type);
        // Q8_0 is imatrix-independent (when no LoRA is merged): skip redundant Q8_0->Q8_0 swaps
        if (eff_type == GGML_TYPE_Q8_0 && !src.has_lora) {
            bool all_same = true;
            for (ggml_tensor * t : copies) {
                if (t->type != GGML_TYPE_Q8_0) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                continue;
            }
        }
        to_swap.emplace_back(name, eff_type);
    }

    for (size_t i = 0; i < to_swap.size(); ++i) {
        const auto & [name, eff_type] = to_swap[i];
        const std::string next_name = (i + 1 < to_swap.size()) ? to_swap[i + 1].first : std::string{};
        const auto sit = sparse_active_rows.find(name);
        const std::vector<int64_t> * srows = (sit != sparse_active_rows.end()) ? &sit->second : nullptr;
        if (!swap_single_tensor(model, src, imat, name, eff_type, nt, saved, types_changed, err, replace_owned_buffer, scratch, next_name, nullptr, srows)) {
            restore(err);
            return false;
        }
        applied_types[name] = eff_type;
    }
    return true;
}

bool quant_advisor_swap_guard::apply_delta(const llama_model * model,
                                           const quant_advisor_source_index & src,
                                           const quant_advisor_blended_imatrix * imat,
                                           const std::map<std::string, ggml_type> & target_overrides,
                                           bool & any_type_changed,
                                           size_t & n_tensors_swapped,
                                           std::string & err,
                                           int n_threads) {
    any_type_changed  = false;
    n_tensors_swapped = 0;

    if (source && source != &src && !saved.empty()) {
        if (!restore(err)) {
            return false;
        }
        any_type_changed = true;
    }
    source = &src;

    const int nt = n_threads > 0 ? n_threads : std::max(1, (int) std::thread::hardware_concurrency() - 1);

    // 1. Resolve effective target types for all loaded tensors in target_overrides
    std::map<std::string, ggml_type> desired;
    for (const auto & [name, req_type] : target_overrides) {
        const auto * st = src.find(name);
        if (!st) {
            err = "swapper: source tensor missing in index: " + name;
            return false;
        }
        const std::vector<ggml_tensor *> copies = llama_quant_get_tensors(model, name.c_str());
        if (copies.empty()) {
            continue;
        }
        const ggml_type eff_type = quant_advisor_effective_type(st->ne, true, st->type, req_type);
        if (!src.has_lora && applied_types.find(name) == applied_types.end()) {
            bool all_same = true;
            for (ggml_tensor * t : copies) {
                if (t->type != eff_type) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                continue;
            }
        }
        desired[name] = eff_type;
    }

    // 2. Restore any previously swapped tensor that was removed or changed type (freeing its VRAM first!)
    // For replaced tensors whose original GPU buffer was already evicted to host RAM, keep the host backup
    // directly instead of re-uploading to GPU only to re-evict 1ms later!
    std::vector<std::string> to_restore;
    for (const auto & [name, cur_type] : applied_types) {
        const auto it = desired.find(name);
        if (it == desired.end() || it->second != cur_type) {
            to_restore.push_back(name);
        }
    }
    std::map<ggml_tensor *, quant_advisor_saved_tensor> carried_evictions;
    if (!to_restore.empty()) {
        std::vector<quant_advisor_saved_tensor> kept;
        kept.reserve(saved.size());
        for (auto & sv : saved) {
            const bool drop = std::binary_search(to_restore.begin(), to_restore.end(), sv.src_name);
            if (drop) {
                if (!sv.in_place) {
                    any_type_changed = true;
                }
                const bool will_replace = desired.find(sv.src_name) != desired.end();
                if (will_replace && !sv.in_place && sv.evicted_orig && sv.tensor) {
                    if (sv.temp_buffer) {
                        ggml_backend_buffer_free(sv.temp_buffer);
                        sv.temp_buffer = nullptr;
                    }
                    carried_evictions[sv.tensor] = std::move(sv);
                } else {
                    if (!restore_saved_entry(sv, source, replace_owned_buffer, err)) {
                        for (auto & [_, cev] : carried_evictions) {
                            std::string ce_err;
                            restore_saved_entry(cev, source, replace_owned_buffer, ce_err);
                        }
                        return false;
                    }
                }
            } else {
                kept.push_back(std::move(sv));
            }
        }
        saved = std::move(kept);
        for (const auto & name : to_restore) {
            applied_types.erase(name);
        }
    }

    // 3. Swap only added or changed tensors (with async prefetch of the next tensor)
    std::vector<std::pair<std::string, ggml_type>> to_swap;
    for (const auto & [name, eff_type] : desired) {
        const auto it = applied_types.find(name);
        if (it != applied_types.end() && it->second == eff_type) {
            continue; // already loaded at exact target quant type!
        }
        to_swap.emplace_back(name, eff_type);
    }
    for (size_t i = 0; i < to_swap.size(); ++i) {
        const auto & [name, eff_type] = to_swap[i];
        const std::string next_name = (i + 1 < to_swap.size()) ? to_swap[i + 1].first : std::string{};
        const auto sit = sparse_active_rows.find(name);
        const std::vector<int64_t> * srows = (sit != sparse_active_rows.end()) ? &sit->second : nullptr;
        bool local_changed = false;
        if (!swap_single_tensor(model, src, imat, name, eff_type, nt, saved, local_changed, err, replace_owned_buffer, scratch, next_name, &carried_evictions, srows)) {
            for (auto & [_, cev] : carried_evictions) {
                std::string ce_err;
                restore_saved_entry(cev, source, replace_owned_buffer, ce_err);
            }
            return false;
        }
        if (local_changed) {
            any_type_changed = true;
            types_changed    = true;
        }
        applied_types[name] = eff_type;
        ++n_tensors_swapped;
    }
    // Safety net: restore any unconsumed carried evictions
    for (auto & [_, cev] : carried_evictions) {
        std::string ce_err;
        restore_saved_entry(cev, source, replace_owned_buffer, ce_err);
    }
    return true;
}

bool quant_advisor_swap_guard::restore(std::string & err) {
    bool all_ok = true;
    for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
        if (!restore_saved_entry(*it, source, replace_owned_buffer, err)) {
            all_ok = false;
        }
    }
    saved.clear();
    applied_types.clear();
    types_changed = false;
    return all_ok;
}

void quant_advisor_swap_guard::discard_for_teardown() {
    for (auto & sv : saved) {
        if (sv.temp_buffer) {
            ggml_backend_buffer_free(sv.temp_buffer);
            sv.temp_buffer = nullptr;
        }
        sv.evicted_orig_bytes.clear();
        sv.evicted_orig_bytes.shrink_to_fit();
    }
    saved.clear();
    applied_types.clear();
    types_changed = false;
    scratch.release();
}
