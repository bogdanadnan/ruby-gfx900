// Compatibility path for DeepSeek-Coder-V2-Lite-Instruct. No Qwen graph assumptions.
#include "gguf_file.h"
#include "llama.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <fstream>
#include <memory>
#include <stdexcept>

using json = nlohmann::json;
using Tokens = std::vector<llama_token>;

static json inspect(const std::string & path) {
    g9::GGUFFile f;
    f.open(path);
    if (f.arch() == "deepseek41") {
        if (f.get_int(".block_count") != 6 || f.get_int(".embedding_length") != 128 ||
            f.get_int(".expert_count") != 32 || f.get_int(".expert_used_count") != 6 ||
            f.get_int("tokenizer.ggml.bos_token_id") != 0)
            throw std::runtime_error("expected tiny-random DeepSeek V4.1 text fixture");
        return {{"architecture", f.arch()}, {"bytes", f.file_size()}, {"random_weights", true}};
    }
    if (f.arch() != "deepseek2") throw std::runtime_error("expected deepseek2, got " + f.arch());
    for (auto [key, expected] : std::initializer_list<std::pair<const char *, int>>{
        {".block_count", 27}, {".embedding_length", 2048}, {".attention.head_count", 16},
        {".attention.kv_lora_rank", 512}, {".expert_count", 64}, {".expert_used_count", 6},
        {".expert_shared_count", 2}, {".leading_dense_block_count", 1},
        {"tokenizer.ggml.bos_token_id", 100000}, {"tokenizer.ggml.eos_token_id", 100001}
    }) {
        if (f.get_int(key) != expected) throw std::runtime_error(std::string("unexpected Lite metadata: ") + key);
    }
    for (int i = 0; i < 27; ++i) {
        auto prefix = "blk." + std::to_string(i) + ".";
        if (!f.find(prefix + "attn_kv_b.weight")) {
            f.at(prefix + "attn_k_b.weight");
            f.at(prefix + "attn_v_b.weight");
        }
        f.at(prefix + (i ? "ffn_down_exps.weight" : "ffn_down.weight"));
    }
    return {{"architecture", f.arch()}, {"name", f.get_str("general.name")},
            {"bytes", f.file_size()}, {"context", f.get_int(".context_length")},
            {"experts", f.get_int(".expert_count")}, {"active", f.get_int(".expert_used_count")}};
}

static int number(const char * s, int min, int max) {
    int n;
    auto end = s + std::char_traits<char>::length(s);
    auto r = std::from_chars(s, end, n);
    if (r.ec != std::errc{} || r.ptr != end || n < min || n > max)
        throw std::invalid_argument(std::string("invalid number: ") + s);
    return n;
}

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

struct Runner {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    const llama_vocab * vocab;
    int capacity;
    int chunk = 256;

    Runner(const char * path, int gpu, int size, int threads, bool tokenize_only, int cache_mib, bool lazy) : capacity(size) {
        bool available = false;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
            available |= ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU;
        if (gpu && !available) throw std::runtime_error("GPU offload requested but no GPU backend available");
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = gpu;
        mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
        mp.use_extra_bufts = false;
        mp.vocab_only = tokenize_only;
        auto host = ggml_backend_cpu_buffer_type();
        llama_model_tensor_buft_override placement[] = {
            {"blk[.][0-9]+[.]ffn_.*_exps[.]weight", host}, {nullptr, nullptr}
        };
        if (cache_mib) mp.tensor_buft_overrides = placement;
        if (lazy || cache_mib) mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        if (lazy) mp.lazy_mode = LLAMA_LAZY_MODE_ON;
        model.reset(llama_model_load_from_file(path, mp));
        if (!model) throw std::runtime_error("model load failed");
        vocab = llama_model_get_vocab(model.get());
        if (tokenize_only) return;
        auto cp = llama_context_default_params();
        cp.n_ctx = size;
        cp.moe_cache_size = size_t(cache_mib) << 20;
        cp.n_batch = 256;
        cp.n_ubatch = 128;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx) throw std::runtime_error("context creation failed");
    }

    Tokens encode(const json & messages, bool raw) const {
        Tokens ids{llama_vocab_bos(vocab)};
        auto append = [&](std::string s) {
            if (s.size() > 65536) throw std::invalid_argument("message too long");
            Tokens tmp(s.size() + 16);
            int n = llama_tokenize(vocab, s.data(), s.size(), tmp.data(), tmp.size(), false, false);
            if (n < 0) throw std::invalid_argument("tokenization failed");
            ids.insert(ids.end(), tmp.begin(), tmp.begin() + n);
            if (ids.size() > size_t(capacity)) throw std::invalid_argument("prompt exceeds context");
        };
        if (!messages.is_array() || messages.empty()) throw std::invalid_argument("messages required");
        bool user = true;
        for (size_t i = 0; i < messages.size(); ++i) {
            auto role = messages[i].at("role").get<std::string>();
            auto s = messages[i].at("content").get<std::string>();
            if (raw) append(s);
            else if (i == 0 && role == "system") append(s + "\n\n");
            else if (user && role == "user") {
                append("User: " + s + "\n\n");
                user = false;
            } else if (!user && role == "assistant") {
                append("Assistant: " + s);
                ids.push_back(llama_vocab_eos(vocab));
                user = true;
            } else throw std::invalid_argument("expected alternating user and assistant messages");
        }
        if (!raw) {
            if (user) throw std::invalid_argument("last message must be user");
            append("Assistant:");
        }
        return ids;
    }

    json generate(Tokens prompt, int limit, std::ostream * trace = nullptr) {
        if (prompt.size() + limit > size_t(capacity)) throw std::invalid_argument("prompt + output exceeds context");
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        auto decode = [&](llama_token * p, int n) {
            if (llama_decode(ctx.get(), llama_batch_get_one(p, n)) != 0)
                throw std::runtime_error("decode failed");
        };
        for (int i = 0; i < int(prompt.size()); i += chunk)
            decode(prompt.data() + i, std::min(chunk, int(prompt.size()) - i));
        Tokens out;
        bool stopped = false;
        for (int i = 0; i < limit; ++i) {
            if (i) decode(&out.back(), 1);
            auto logits = llama_get_logits_ith(ctx.get(), -1);
            if (trace && !trace->write(reinterpret_cast<const char *>(logits),
                                       sizeof(float) * llama_vocab_n_tokens(vocab)))
                throw std::runtime_error("cannot write logits");
            int best = 0;
            for (int j = 0; j < llama_vocab_n_tokens(vocab); ++j) {
                if (!std::isfinite(logits[j])) throw std::runtime_error("nonfinite logits");
                if (logits[j] > logits[best]) best = j;
            }
            if (llama_vocab_is_eog(vocab, best)) { stopped = true; break; }
            out.push_back(best);
        }
        std::string s(out.size() * 16 + 1, '\0');
        int n = llama_detokenize(vocab, out.data(), out.size(), s.data(), s.size(), false, false);
        if (n < 0) {
            s.resize(-n);
            n = llama_detokenize(vocab, out.data(), out.size(), s.data(), s.size(), false, false);
        }
        if (n < 0) throw std::runtime_error("detokenization failed");
        s.resize(n);
        return {{"text", s}, {"tokens", out}, {"prompt_tokens", prompt.size()},
                {"finish_reason", stopped ? "stop" : "length"}};
    }
};

#include "../src/models/deepseek2/server.inc"
#include "../src/models/deepseek41/probe.inc"

int main(int argc, char ** argv) try {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::cerr << "g9-deepseek MODEL.gguf (--inspect | --port PORT | --prompt TEXT [--raw] [--tokens | --json]) "
                     "[-n N] [--ctx N] [--threads N] [--gpu-layers 0..28] [--serial] [--lazy] [--expert-cache-mib N] [--logits FILE]\n";
        return argc < 2;
    }
    int port = 0, size = 2048, threads = 4, gpu = 0, limit = 64;
    bool info = false, raw = false, tokens = false, structured = false;
    int cache = 0;
    bool lazy = false, serial = false;
    const char * trace = nullptr;
    const char * prompt = nullptr;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto value = [&]() {
            if (++i >= argc) throw std::invalid_argument("missing value for " + arg);
            return argv[i];
        };
        if (arg == "--inspect") info = true;
        else if (arg == "--serial") serial = true;
        else if (arg == "--lazy") lazy = true;
        else if (arg == "--expert-cache-mib") cache = number(value(), 1, 32768);
        else if (arg == "--logits") trace = value();
        else if (arg == "--tokens") tokens = true;
        else if (arg == "--raw") raw = true;
        else if (arg == "--json") structured = true;
        else if (arg == "--prompt") prompt = value();
        else if (arg == "--port") port = number(value(), 1, 65535);
        else if (arg == "--ctx") size = number(value(), 256, 32768);
        else if (arg == "--threads") threads = number(value(), 1, 256);
        else if (arg == "--gpu-layers") gpu = number(value(), 0, 28);
        else if (arg == "-n") limit = number(value(), 1, 32768);
        else throw std::invalid_argument("unknown option " + arg);
    }
    if (info + bool(prompt) + bool(port) != 1 || (!prompt && (raw || tokens || structured)))
        throw std::invalid_argument("choose --inspect, --port or --prompt");
    auto meta = inspect(argv[1]);
    if (info) { std::cout << meta.dump() << '\n'; return 0; }
    const bool tiny = meta.at("architecture") == "deepseek41";
    if (tiny && gpu > 7) throw std::invalid_argument("tiny fixture has six layers plus output");
    if (cache && (!gpu || tokens)) throw std::invalid_argument("expert cache requires GPU inference");
    if (trace && (!prompt || tokens)) throw std::invalid_argument("logit dump requires generation");
    if (tiny) raw = true;
    Backend backend;
    Runner runner(argv[1], gpu, size, threads, tokens, cache, lazy);
    if (serial) runner.chunk = 1;
    if (port) {
        if (tiny) serve_probe(runner, port, gpu);
        else serve(runner, port);
        return 0;
    }
    auto ids = runner.encode(json::array({{{"role","user"},{"content",prompt}}}), raw);
    if (tokens) { std::cout << json(ids).dump() << '\n'; return 0; }
    std::ofstream dump;
    if (trace) {
        dump.open(trace, std::ios::binary);
        if (!dump) throw std::runtime_error("cannot open logit file");
    }
    auto result = runner.generate(ids, limit, trace ? &dump : nullptr);
    if (trace && !dump.flush()) throw std::runtime_error("cannot flush logit file");
    std::cout << (structured ? result.dump(-1, ' ', false, json::error_handler_t::replace)
                             : result.at("text").get<std::string>()) << '\n';
    return 0;
} catch (const std::exception & e) {
    std::cerr << "g9-deepseek: " << e.what() << '\n';
    return 1;
}
