// Path-separated verification of Qwen4 KV eviction (see README for the definitions of A-E).
//  A full KV, no eviction (reference)         B save/restore of the full state
//  C evict directly (live), then answer        D evict, save, restore, answer
//  E evict, restore the full state, answer
// For each path: first-question logits (hash, L2, cosine, KL vs A, top-1 / top-10 agreement), recurrent checksum before
// the question and after its first token, and the physical cell dump of the attention cache.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <numeric>
static std::string slurp(const char* p) { FILE* f = fopen(p, "rb"); if (!f) { fprintf(stderr, "no %s\n", p); exit(1); } std::string s; char b[1 << 16]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s; }
static std::vector<llama_token> tokz(const llama_vocab* v, const std::string& s) {
    std::vector<llama_token> t(s.size() + 64);
    int n = llama_tokenize(v, s.data(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, true);
    t.resize(n); return t;
}
static void decode(llama_context* ctx, int seq, const std::vector<llama_token>& toks, int pos0) {
    const size_t CH = 512;
    for (size_t c0 = 0; c0 < toks.size(); c0 += CH) {
        size_t n = std::min(CH, toks.size() - c0);
        llama_batch b = llama_batch_init((int32_t) n, 0, 1);
        for (size_t i = 0; i < n; ++i) { size_t k = c0 + i; b.token[i] = toks[k]; b.pos[i] = pos0 + (int32_t) k; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = k + 1 == toks.size(); }
        b.n_tokens = (int32_t) n;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
        llama_batch_free(b);
    }
}
static uint64_t fnv(const void * p, size_t n, uint64_t h = 1469598103934665603ull) { const unsigned char * c = (const unsigned char *) p; for (size_t i = 0; i < n; ++i) { h ^= c[i]; h *= 1099511628211ull; } return h; }
static void metrics(const char* name, const std::vector<float>& A, const std::vector<float>& X) {
    double dot = 0, na = 0, nx = 0, l2 = 0, kl = 0;
    double mA = *std::max_element(A.begin(), A.end()), mX = *std::max_element(X.begin(), X.end());
    double sA = 0, sX = 0; for (size_t v = 0; v < A.size(); ++v) { sA += std::exp(A[v] - mA); sX += std::exp(X[v] - mX); }
    double lsA = mA + std::log(sA), lsX = mX + std::log(sX);
    for (size_t v = 0; v < A.size(); ++v) {
        dot += (double) A[v] * X[v]; na += (double) A[v] * A[v]; nx += (double) X[v] * X[v];
        double d = A[v] - X[v]; l2 += d * d;
        double pa = std::exp(A[v] - lsA), lpx = X[v] - lsX, lpa = A[v] - lsA;
        kl += pa * (lpa - lpx);
    }
    std::vector<int> oa(A.size()), ox(X.size()); std::iota(oa.begin(), oa.end(), 0); std::iota(ox.begin(), ox.end(), 0);
    std::partial_sort(oa.begin(), oa.begin() + 10, oa.end(), [&](int a, int b){ return A[a] > A[b]; });
    std::partial_sort(ox.begin(), ox.begin() + 10, ox.end(), [&](int a, int b){ return X[a] > X[b]; });
    int top1 = oa[0] == ox[0], top10 = 0; for (int i = 0; i < 10; ++i) for (int j = 0; j < 10; ++j) top10 += oa[i] == ox[j];
    printf("  METRICS %-3s hash %016llx L2 %.4f cos %.6f KL %.6f top1 %d top10_overlap %d/10\n", name,
           (unsigned long long) fnv(X.data(), X.size() * 4), std::sqrt(l2), dot / std::sqrt(na * nx), kl, top1, top10);
}
int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: kvpaths model prefix.txt question.txt keep_spec(ranges a-b,a-b) cell_dump_prefix\n"); return 1; }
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
    cp.n_ctx = 81920; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 2;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);
    auto P = tokz(vocab, slurp(argv[2]));
    const int T = (int) P.size();
    auto Qv = tokz(vocab, slurp(argv[3]));
    llama_memory_t mem = llama_get_memory(ctx);
    // keep ranges (prefix positions) from argv[4]: "a-b,c-d"; everything else in [0,T) is evicted
    std::vector<std::pair<int,int>> keep; { std::stringstream ss(argv[4]); std::string r; while (std::getline(ss, r, ',')) { if (r.empty() || r == "none") continue; int a, b; sscanf(r.c_str(), "%d-%d", &a, &b); keep.push_back({a, b}); } }
    std::sort(keep.begin(), keep.end());
    auto evict = [&]() {
        int cur = 0;
        for (auto& r : keep) { if (r.first > cur) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, r.first); cur = std::max(cur, r.second); }
        if (cur < T) llama_memory_hybrid_attn_seq_rm(mem, 0, cur, T);
    };
    auto recr = [&]() { uint64_t c; size_t b; llama_memory_hybrid_recr_checksum(mem, 0, &c, &b); return c; };
    auto logits = [&](std::vector<float>& out) { out.assign(llama_get_logits_ith(ctx, -1), llama_get_logits_ith(ctx, -1) + V); };
    // prefill and states
    llama_memory_clear(mem, true);
    decode(ctx, 0, P, 0);
    size_t szF = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> F(szF); llama_state_seq_get_data(ctx, F.data(), szF, 0);
    uint64_t cs0 = recr();
    printf("PREFILL T=%d state_bytes=%zu recr_checksum=%016llx\\n", T, szF, (unsigned long long) cs0);
    // A: reference, answer straight after the prefill (question positions T..)
    std::vector<float> LA, LB, LC, LD, LE;
    decode(ctx, 0, Qv, T); logits(LA);
    uint64_t csA_after = recr();
    printf("  recr after question first token (A) %016llx\n", (unsigned long long) csA_after);
    // B: restore the full state, answer
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0);
    printf("  recr after full restore (B, before question) %016llx match=%s\n", (unsigned long long) recr(), recr() == cs0 ? "YES" : "NO");
    decode(ctx, 0, Qv, T); logits(LB); uint64_t csB_after = recr();
    // C: restore full state, evict live, answer
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0);
    evict();
    uint64_t csC_pre = recr();
    printf("  recr after live eviction (C, before question) %016llx match=%s\n", (unsigned long long) csC_pre, csC_pre == cs0 ? "YES" : "NO");
    std::string cellC = std::string(argv[5]) + "_C.txt"; FILE* fc = fopen(cellC.c_str(), "w"); llama_memory_hybrid_dump_cells(mem, 0, fc); fclose(fc);
    decode(ctx, 0, Qv, T); logits(LC); uint64_t csC_after = recr();
    // D: restore full, evict, save, restore, answer
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0);
    evict();
    size_t szD = llama_state_seq_get_size(ctx, 0); std::vector<uint8_t> D(szD); llama_state_seq_get_data(ctx, D.data(), szD, 0);
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, D.data(), szD, 0);
    uint64_t csD_pre = recr();
    printf("  saved evicted state bytes %zu; recr after its restore (D, before question) %016llx match=%s\n", szD, (unsigned long long) csD_pre, csD_pre == cs0 ? "YES" : "NO");
    std::string cellD = std::string(argv[5]) + "_D.txt"; FILE* fd = fopen(cellD.c_str(), "w"); llama_memory_hybrid_dump_cells(mem, 0, fd); fclose(fd);
    decode(ctx, 0, Qv, T); logits(LD); uint64_t csD_after = recr();
    // E: restore full, evict, restore full state again, answer
    llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0);
    evict(); llama_memory_clear(mem, true); llama_state_seq_set_data(ctx, F.data(), szF, 0);
    decode(ctx, 0, Qv, T); logits(LE);
    printf("  recr after first question token: A %016llx B %016llx C %016llx D %016llx\n", (unsigned long long) csA_after, (unsigned long long) csB_after, (unsigned long long) csC_after, (unsigned long long) csD_after);
    metrics("B", LA, LB); metrics("C", LA, LC); metrics("D", LA, LD); metrics("E", LA, LE);
    printf("  C vs D direct: "); metrics("CvD", LC, LD);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
