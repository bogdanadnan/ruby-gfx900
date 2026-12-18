// Standalone CPU reference linked against upstream llama.cpp, without Ruby.
#include <llama.h>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4 || argc > 5) return 2;
    const std::string mode = argc == 5 ? argv[4] : "batch";
    if (mode != "batch" && mode != "serial" && mode != "stress") return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = mode == "stress" ? 2048 : 512;
    cp.n_ubatch = 128;
    cp.n_batch = 256;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 4;
    const auto * vocab = llama_model_get_vocab(model);
    std::string prompt(argv[2]);
    std::vector<llama_token> tokens(cp.n_ctx);
    int count = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data() + 1, tokens.size() - 1, false, false);
    if (count <= 0 || count > int(cp.n_ctx) - 8) return 5;
    tokens[0] = llama_vocab_bos(vocab);
    ++count;
    std::ofstream out(argv[3], std::ios::binary);
    std::cout << count;
    if (mode != "batch") {
        for (int j = 0; j < count - 1; ++j)
            if (llama_decode(ctx, llama_batch_get_one(tokens.data() + j, 1))) return 6;
        tokens[0] = tokens[count - 1];
        count = 1;
    } else if (count > 256) {
        if (llama_decode(ctx, llama_batch_get_one(tokens.data(), 256))) return 6;
        tokens.erase(tokens.begin(), tokens.begin()+256);
        count -= 256;
    }
    for (int i = 0; i < 8; ++i) {
        if (llama_decode(ctx, llama_batch_get_one(tokens.data(), count))) return 6;
        const float * logits = llama_get_logits_ith(ctx, -1);
        int best = 0;
        for (int j = 1; j < llama_vocab_n_tokens(vocab); ++j)
            if (logits[j] > logits[best]) best = j;
        out.write(reinterpret_cast<const char *>(logits), sizeof(float) * llama_vocab_n_tokens(vocab));
        std::cout << ' ' << best;
        tokens[0] = best;
        count = 1;
    }
    std::cout << '\n';
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return out.flush() ? 0 : 7;
}
