// Question-independent, position-indexed residual memory built from the document alone.
// For every document token position p: r_p = log p_T(.|doc[:p+1]) - log p_S(.|doc[max(0,p+1-WIN):p+1]),
// teacher = the full document (seq 0, incremental); student = window of WIN tokens ending at p (seq 1, relative positions;
// RoPE attention depends only on relative offsets, so this equals the WIN-token view).
// Stored sparsely: top K/2 positive and K/2 negative entries per position.
// Output: <out>.ids (int32 doc tokens), <out>.res (per position: K int32 indices, K f16 values).
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <chrono>

static std::string slurp(const char* p) { FILE* f = fopen(p, "rb"); std::string s; char buf[1 << 16]; size_t n; while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n); fclose(f); return s; }

static void decode_tokens(llama_context* ctx, int32_t seq, const std::vector<llama_token>& toks, int32_t pos0) {
    llama_batch b = llama_batch_init((int32_t)toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i]; b.pos[i] = pos0 + (int32_t)i; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = 1;
    }
    b.n_tokens = (int32_t)toks.size();
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
    llama_batch_free(b);
}

// log-softmax of one logits row (float) into out
static void lsm(const float* lg, int V, float* out) {
    float m = -1e30f; for (int v = 0; v < V; ++v) m = std::max(m, lg[v]);
    double s = 0; for (int v = 0; v < V; ++v) s += std::exp((double)lg[v] - m);
    float lse = m + (float)std::log(s);
    for (int v = 0; v < V; ++v) out[v] = lg[v] - lse;
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: pos_resid model.gguf doc.txt out_prefix K WIN [BLOCK]\n"); return 1; }
    const int K = atoi(argv[4]), WIN = atoi(argv[5]), BLOCK = argc > 6 ? atoi(argv[6]) : 64;
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    static llama_model_tensor_buft_override ov[2];
    ov[0].pattern = "blk\\.[0-9]+\\.ffn_.*_exps"; ov[0].buft = ggml_backend_cpu_buffer_type();
    ov[1].pattern = nullptr; ov[1].buft = nullptr;
    mp.tensor_buft_overrides = ov;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 16384; cp.n_batch = 1024; cp.n_ubatch = 512; cp.n_seq_max = 2;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);

    std::string doc = slurp(argv[2]);
    std::vector<llama_token> ids(doc.size() + 64);
    int n = llama_tokenize(vocab, doc.data(), (int32_t)doc.size(), ids.data(), (int32_t)ids.size(), false, true);
    ids.resize(n);
    fprintf(stderr, "doc tokens %d, V %d, K %d, WIN %d, BLOCK %d\n", n, V, K, WIN, BLOCK);
    { std::string o = std::string(argv[3]) + ".ids"; FILE* f = fopen(o.c_str(), "wb"); fwrite(ids.data(), 4, n, f); fclose(f); }
    FILE* fr = fopen((std::string(argv[3]) + ".res").c_str(), "wb");

    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    std::vector<float> lt((size_t)BLOCK * V), ls((size_t)BLOCK * V);
    std::vector<int> topi(K); std::vector<float> topv(K);
    auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < n; b += BLOCK) {
        int B = std::min(BLOCK, n - b);
        // teacher: incremental over the full document (seq 0)
        std::vector<llama_token> tb(ids.begin() + b, ids.begin() + b + B);
        decode_tokens(ctx, 0, tb, b);
        for (int i = 0; i < B; ++i) lsm(llama_get_logits_ith(ctx, i), V, &lt[(size_t)i * V]);
        // student: WIN-token window ending right before the block, then the block (seq 1, relative positions)
        int W = std::min(WIN, b);
        llama_memory_seq_rm(mem, 1, -1, -1);
        std::vector<llama_token> w(ids.begin() + (b - W), ids.begin() + b);
        std::vector<llama_token> sb = w; sb.insert(sb.end(), tb.begin(), tb.end());
        decode_tokens(ctx, 1, sb, 0);
        for (int i = 0; i < B; ++i) lsm(llama_get_logits_ith(ctx, W + i), V, &ls[(size_t)i * V]);
        // residual per position, top K/2 positive and top K/2 negative
        for (int i = 0; i < B; ++i) {
            const float* a = &lt[(size_t)i * V]; const float* c = &ls[(size_t)i * V];
            std::vector<std::pair<float,int>> r(V);
            for (int v = 0; v < V; ++v) r[v] = {a[v] - c[v], v};
            int h = K / 2;
            std::partial_sort(r.begin(), r.begin() + h, r.end(), [](auto& x, auto& y){ return x.first > y.first; });
            std::vector<std::pair<float,int>> neg(r.begin(), r.begin() + 0);
            std::partial_sort(r.begin(), r.begin() + h, r.end(), [](auto& x, auto& y){ return x.first > y.first; });
            std::vector<std::pair<float,int>> rn = r;   // copy for the negative side
            std::partial_sort(rn.begin(), rn.begin() + h, rn.end(), [](auto& x, auto& y){ return x.first < y.first; });
            std::vector<int32_t> idx(K); std::vector<uint16_t> val(K);
            for (int j = 0; j < h; ++j) { idx[j] = r[j].second; val[j] = ggml_fp32_to_fp16(r[j].first); }
            for (int j = 0; j < h; ++j) { idx[h + j] = rn[j].second; val[h + j] = ggml_fp32_to_fp16(rn[j].first); }
            fwrite(idx.data(), 4, K, fr); fwrite(val.data(), 2, K, fr);
        }
        if ((b / BLOCK) % 16 == 0) fprintf(stderr, "block at %d/%d  %.0fs\n", b, n, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    fclose(fr);
    fprintf(stderr, "done %.0fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    llama_free(ctx); llama_model_free(model);
    return 0;
}
