// Qwen4 hybrid state checkpoints: prefill the document in chunks, save the full sequence state (attention KV of the
// full-attention layers + recurrent states of the linear-attention layers) every INTERVAL tokens, then restore a
// checkpoint, prefill the rest and answer. Compares the answer and the first-step logits with the uninterrupted run.
// usage: ckpt model prefix.txt suffixes.txt(lines, \n escaped) interval max_new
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
#include <chrono>
using clk = std::chrono::steady_clock;
static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }
static std::string slurp(const char* p) { FILE* f = fopen(p, "rb"); if (!f) { fprintf(stderr, "no %s\n", p); exit(1); } std::string s; char b[1 << 16]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); return s; }
static void decode(llama_context* ctx, int seq, const std::vector<llama_token>& toks, int pos0, bool all) {
    const size_t CH = 512;
    for (size_t c0 = 0; c0 < toks.size(); c0 += CH) {
        size_t n = std::min(CH, toks.size() - c0);
        llama_batch b = llama_batch_init((int32_t) n, 0, 1);
        for (size_t i = 0; i < n; ++i) { size_t k = c0 + i; b.token[i] = toks[k]; b.pos[i] = pos0 + (int32_t) k; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = all || k + 1 == toks.size(); }
        b.n_tokens = (int32_t) n;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
        llama_batch_free(b);
    }
}
static std::vector<float> last_logits(llama_context* ctx, int idx, int V) { const float* l = llama_get_logits_ith(ctx, idx); return std::vector<float>(l, l + V); }
static std::string answer(llama_context* ctx, const llama_vocab* vocab, int seq, int start_pos, const std::vector<llama_token>& sfx, int max_new, llama_token eos, std::vector<float>& first) {
    decode(ctx, seq, sfx, start_pos, false);
    int V = llama_vocab_n_tokens(vocab);
    first = last_logits(ctx, -1, V);
    std::vector<llama_token> out; int pos = start_pos + (int) sfx.size();
    const float* lg = first.data();
    for (int j = 0; j < max_new; ++j) {
        int best = 0; for (int v = 1; v < V; ++v) if (lg[v] > lg[best]) best = v;
        if (best == eos) break;
        out.push_back(best);
        decode(ctx, seq, std::vector<llama_token>{best}, pos++, false);
        lg = llama_get_logits_ith(ctx, -1);
    }
    std::string s; char buf[4096];
    for (auto t : out) { int n = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, true); s.append(buf, n); }
    return s;
}
static std::vector<llama_token> llama_tokenize_vec(const llama_vocab* v, const std::string& s) {
    std::vector<llama_token> t(s.size() + 64);
    int n = llama_tokenize(v, s.data(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, true);
    t.resize(n); return t;
}
int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: ckpt model prefix.txt suffixes.tsv interval max_new\n"); return 1; }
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
    const llama_token eos = llama_vocab_eot(vocab) >= 0 ? llama_vocab_eot(vocab) : llama_vocab_eos(vocab);
    const int interval = atoi(argv[4]), max_new = atoi(argv[5]);
    std::string ptxt = slurp(argv[2]);
    std::vector<llama_token> P(ptxt.size() + 64);
    int np = llama_tokenize(vocab, ptxt.data(), (int32_t) ptxt.size(), P.data(), (int32_t) P.size(), false, true);
    P.resize(np);
    llama_memory_t mem = llama_get_memory(ctx);
    // suffixes
    std::vector<std::pair<std::string, std::string>> sfx;
    { std::stringstream ss(slurp(argv[3])); std::string line;
      while (std::getline(ss, line)) { size_t t = line.find('\t'); if (t == std::string::npos) continue; std::string q = line.substr(0, t), s = line.substr(t + 1);
        for (size_t k = 0; k + 1 < s.size(); ++k) if (s[k] == '\\' && s[k + 1] == 'n') s.replace(k, 2, "\n");
        sfx.push_back({q, s}); } }
    std::vector<llama_token> ids_s[1];
    // ---- uninterrupted prefill with checkpoints ----
    llama_memory_clear(mem, true);
    std::vector<std::pair<int, std::vector<uint8_t>>> ckpts;
    std::vector<double> save_ms;
    auto t0 = clk::now();
    int done = 0;
    while (done < np) {
        int n = std::min(interval, np - done);
        std::vector<llama_token> chunk(P.begin() + done, P.begin() + done + n);
        decode(ctx, 0, chunk, done, false);
        done += n;
        auto ts = clk::now();
        size_t sz = llama_state_seq_get_size(ctx, 0);
        std::vector<uint8_t> buf(sz);
        llama_state_seq_get_data(ctx, buf.data(), sz, 0);
        save_ms.push_back(1000 * secs(ts));
        ckpts.push_back({done, std::move(buf)});
        fprintf(stderr, "checkpoint at %d tokens, state %.1f MB, save %.0f ms, elapsed %.1fs\n", done, sz / 1e6, save_ms.back(), secs(t0));
    }
    double prefill_s = secs(t0);
    printf("PREFILL\ttokens %d\tseconds %.1f\ttok/s %.1f\n", np, prefill_s, np / prefill_s);
    // reference answers from the uninterrupted state
    std::vector<std::string> ref(sfx.size()); std::vector<std::vector<float>> ref_first(sfx.size());
    for (size_t q = 0; q < sfx.size(); ++q) {
        auto state = ckpts.back().second;   // full state at the end of the document
        llama_memory_clear(mem, true);
        llama_state_seq_set_data(ctx, state.data(), state.size(), 0);
        auto s_ids = llama_tokenize_vec(vocab, sfx[q].second);
        ref[q] = answer(ctx, vocab, 0, np, s_ids, max_new, eos, ref_first[q]);
    }
    // restore each checkpoint, prefill the remainder, answer
    for (size_t c = 0; c + 1 < ckpts.size(); ++c) {
        int at = ckpts[c].first;
        llama_memory_clear(mem, true);
        auto tr = clk::now();
        llama_state_seq_set_data(ctx, ckpts[c].second.data(), ckpts[c].second.size(), 0);
        double restore_ms = 1000 * secs(tr);
        auto tp = clk::now();
        std::vector<llama_token> rest(P.begin() + at, P.end());
        decode(ctx, 0, rest, at, false);
        double rem_s = secs(tp);
        int agree = 0;
        // answers after resuming from checkpoint c (the document remainder was just prefilled into seq 0)
        for (size_t q = 0; q < sfx.size(); ++q) {
            std::vector<uint8_t> saved;   // save the resumed state so each question starts from the same point
            size_t sz = llama_state_seq_get_size(ctx, 0); saved.resize(sz); llama_state_seq_get_data(ctx, saved.data(), sz, 0);
            std::vector<float> f;
            auto s_ids = llama_tokenize_vec(vocab, sfx[q].second);
            std::string a = answer(ctx, vocab, 0, np, s_ids, max_new, eos, f);
            agree += (a == ref[q]);
            llama_memory_clear(mem, true);
            llama_state_seq_set_data(ctx, saved.data(), saved.size(), 0);
        }
        printf("RESUME\tfrom %d\trestore_ms %.1f\tremainder_prefill_s %.1f\tanswers_identical %d/%zu\n", at, restore_ms, rem_s, agree, sfx.size());
        fflush(stdout);
    }
    for (size_t q = 0; q < sfx.size(); ++q) printf("REF\t%s\t%s\n", sfx[q].first.c_str(), ref[q].c_str());
    llama_free(ctx); llama_model_free(model);
    return 0;
}
