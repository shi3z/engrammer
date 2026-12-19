// Teacher-forced log-probabilities of a long-context teacher (seq 0) and a short-context student (seq 1),
// plus the student's final hidden state at the question's last token (retrieval key).
// Prefix states are saved once and restored for every item (hybrid/linear-attention KV cannot be cut at arbitrary depth).
// Input (binary): i32 n_items; [i32 len, bytes] teacher text; [i32 len, bytes] student text;
//                 per item: [i32 len, bytes] suffix text (question + instruction + template tail), [i32 len, bytes] gold text.
// Output (binary): i32 V, i32 E, i32 n_items; per item: i32 L, L*V f16 teacher logsoftmax, L*V f16 student logsoftmax, E f32 key.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <cmath>
#include <chrono>
#include <cstdint>

static std::string rd_str(FILE* f) { int32_t n; fread(&n, 4, 1, f); std::string s(n, '\0'); fread(&s[0], 1, n, f); return s; }

static void decode_range(llama_context* ctx, int32_t seq, const std::vector<llama_token>& toks, int32_t pos0, bool all_logits, int n_batch) {
    size_t i0 = 0;
    while (i0 < toks.size()) {
        size_t n = std::min((size_t)n_batch, toks.size() - i0);
        llama_batch b = llama_batch_init((int32_t)n, 0, 1);
        for (size_t i = 0; i < n; ++i) {
            size_t k = i0 + i;
            b.token[i] = toks[k]; b.pos[i] = pos0 + (int32_t)k; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq;
            b.logits[i] = all_logits || (k + 1 == toks.size());
        }
        b.n_tokens = (int32_t)n;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
        llama_batch_free(b);
        i0 += n;
    }
}

static std::vector<llama_token> tok(const llama_vocab* v, const std::string& s) {
    std::vector<llama_token> t(s.size() + 64);
    int n = llama_tokenize(v, s.data(), (int32_t)s.size(), t.data(), (int32_t)t.size(), false, true);
    if (n < 0) { t.resize(-n); n = llama_tokenize(v, s.data(), (int32_t)s.size(), t.data(), (int32_t)t.size(), false, true); }
    t.resize(n); return t;
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: tf_dump model.gguf jobs.bin out.bin\n"); return 1; }
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    static llama_model_tensor_buft_override ov[2];
    ov[0].pattern = "blk\\.[0-9]+\\.ffn_.*_exps"; ov[0].buft = ggml_backend_cpu_buffer_type();
    ov[1].pattern = nullptr; ov[1].buft = nullptr;
    mp.tensor_buft_overrides = ov;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 24576; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 2;
    cp.embeddings = true;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);
    const int E = llama_model_n_embd(model);

    FILE* fi = fopen(argv[2], "rb");
    int32_t n_items; fread(&n_items, 4, 1, fi);
    std::string tp = rd_str(fi), sp = rd_str(fi);
    std::vector<std::pair<std::string, std::string>> items(n_items);
    for (int i = 0; i < n_items; ++i) { items[i].first = rd_str(fi); items[i].second = rd_str(fi); }
    fclose(fi);

    auto T = tok(vocab, tp), S = tok(vocab, sp);
    fprintf(stderr, "V %d E %d teacher prefix %zu student prefix %zu items %d\n", V, E, T.size(), S.size(), n_items);
    llama_memory_t mem = llama_get_memory(ctx);
    auto t0 = std::chrono::steady_clock::now();
    llama_memory_clear(mem, true);
    decode_range(ctx, 0, T, 0, false, 512);
    auto t1 = std::chrono::steady_clock::now();
    fprintf(stderr, "teacher prefill %.1fs (%.1f tok/s)\n", std::chrono::duration<double>(t1 - t0).count(), T.size() / std::chrono::duration<double>(t1 - t0).count());
    size_t sz0 = llama_state_seq_get_size(ctx, 0);
    std::vector<uint8_t> st0(sz0); llama_state_seq_get_data(ctx, st0.data(), sz0, 0);
    llama_memory_clear(mem, true);
    decode_range(ctx, 1, S, 0, false, 512);
    size_t sz1 = llama_state_seq_get_size(ctx, 1);
    std::vector<uint8_t> st1(sz1); llama_state_seq_get_data(ctx, st1.data(), sz1, 1);
    fprintf(stderr, "state bytes teacher %zu student %zu\n", sz0, sz1);

    FILE* fo = fopen(argv[3], "wb");
    int32_t hdr[3] = {V, E, n_items}; fwrite(hdr, 4, 3, fo);
    for (int i = 0; i < n_items; ++i) {
        auto suf = tok(vocab, items[i].first), gold = tok(vocab, items[i].second);
        const int L = (int)gold.size();
        std::vector<llama_token> sg = suf; sg.insert(sg.end(), gold.begin(), gold.end());
        // teacher
        llama_memory_clear(mem, true);
        llama_state_seq_set_data(ctx, st0.data(), sz0, 0);
        decode_range(ctx, 0, sg, (int32_t)T.size(), true, 512);
        std::vector<uint16_t> tl((size_t)L * V);
        for (int j = 0; j < L; ++j) {
            const float* lg = llama_get_logits_ith(ctx, (int32_t)(suf.size() - 1 + j));
            double m = -1e30; for (int v = 0; v < V; ++v) m = std::max(m, (double)lg[v]);
            double s = 0; for (int v = 0; v < V; ++v) s += std::exp((double)lg[v] - m);
            double lse = m + std::log(s);
            for (int v = 0; v < V; ++v) {
                float x = (float)(lg[v] - lse);
                tl[(size_t)j * V + v] = ggml_fp32_to_fp16(x);
            }
        }
        // student (seq 1 state restored on top of a cleared memory)
        llama_memory_clear(mem, true);
        llama_state_seq_set_data(ctx, st0.data(), sz0, 0);
        llama_state_seq_set_data(ctx, st1.data(), sz1, 1);
        decode_range(ctx, 1, sg, (int32_t)S.size(), true, 512);
        std::vector<uint16_t> sl((size_t)L * V);
        for (int j = 0; j < L; ++j) {
            const float* lg = llama_get_logits_ith(ctx, (int32_t)(suf.size() - 1 + j));
            double m = -1e30; for (int v = 0; v < V; ++v) m = std::max(m, (double)lg[v]);
            double s = 0; for (int v = 0; v < V; ++v) s += std::exp((double)lg[v] - m);
            double lse = m + std::log(s);
            for (int v = 0; v < V; ++v) {
                float x = (float)(lg[v] - lse);
                sl[(size_t)j * V + v] = ggml_fp32_to_fp16(x);
            }
        }
        // key: student hidden state at the last suffix token (position suf.size()-1 of the student pass)
        const float* emb = llama_get_embeddings_ith(ctx, (int32_t)(suf.size() - 1));
        std::vector<float> key(emb, emb + E);
        fwrite(&L, 4, 1, fo); fwrite(tl.data(), 2, tl.size(), fo); fwrite(sl.data(), 2, sl.size(), fo); fwrite(key.data(), 4, E, fo);
        if (i % 20 == 0) fprintf(stderr, "item %d L %d suf %zu\n", i, L, suf.size());
    }
    fclose(fo);
    fprintf(stderr, "done\n");
    llama_free(ctx); llama_model_free(model);
    return 0;
}
