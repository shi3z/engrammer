// Test-only reference dump for Qwen4-35B-A3B (llama.cpp, CPU backend). Not a runtime dependency.
// Usage: refdump <model-shard1.gguf> <tokens.txt (one id per line)> <out_dir>
// Writes, as raw little-endian f32:
//   <out>/hc_init.bin          [T, hc, n_embd]  (token-major, stream-major inside a token, matches Rust layout)
//   <out>/l_last_<L>.bin       [T, hc, n_embd]  residual after block L (after cvec), L = 0..n_layer-1
//   <out>/ple_embd.bin         [T, 16*128]       gathered PLE rows, if present
//   <out>/logits.bin           [T, n_vocab]      final logits
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
#include <map>

static std::string g_out;
static int g_T = 0;
static int g_want_T_ok = 1;

static void save(const std::string & name, const void * data, size_t bytes) {
    std::string p = g_out + "/" + name;
    FILE * f = fopen(p.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", p.c_str()); exit(1); }
    fwrite(data, 1, bytes, f);
    fclose(f);
    fprintf(stderr, "wrote %s (%zu bytes)\n", p.c_str(), bytes);
}

// capture every tensor we want by name; ggml_tensor ne: [n_embd, hc, T] for l_last, [n_embd, T]-like for others
static bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    const char * n = t->name;
    bool want = strncmp(n, "l_last-", 7) == 0 || strcmp(n, "hc_init") == 0 || strcmp(n, "ple_embd") == 0 ||
                strcmp(n, "result_output") == 0 || strcmp(n, "result_norm") == 0;
    if (ask) return want;
    if (!want) return true;
    std::vector<char> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    std::string file;
    if (strncmp(n, "l_last-", 7) == 0) file = std::string("l_last_") + (n + 7) + ".bin";
    else file = std::string(n) + ".bin";
    save(file, buf.data(), buf.size());
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s <model.gguf> <tokens.txt> <out_dir>\n", argv[0]); return 2; }
    g_out = argv[3];
    FILE * tf = fopen(argv[2], "r");
    std::vector<llama_token> toks;
    int id;
    while (fscanf(tf, "%d", &id) == 1) toks.push_back(id);
    fclose(tf);
    g_T = (int) toks.size();

    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;                       // CPU backend only: deterministic reference
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = 512;
    cp.cb_eval = cb_eval; cp.cb_eval_user_data = nullptr;
    cp.embeddings = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }

    llama_batch b = llama_batch_init(g_T, 0, 1);
    for (int i = 0; i < g_T; ++i) {
        b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
    }
    b.n_tokens = g_T;
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }

    const float * logits = llama_get_logits(ctx);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    save("logits.bin", logits, sizeof(float) * (size_t) g_T * n_vocab);
    fprintf(stderr, "T=%d n_vocab=%d\n", g_T, n_vocab);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
