// token ids of a whole file, tokenized exactly as the evaluation tools do (parse_special = true, no BOS)
#include "llama.h"
#include <cstdio>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    const llama_vocab* v = llama_model_get_vocab(model);
    FILE* f = fopen(argv[2], "rb"); std::string s; char b[65536]; size_t n;
    while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f);
    std::vector<llama_token> t(s.size() + 64);
    int k = llama_tokenize(v, s.data(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, true);
    for (int i = 0; i < k; ++i) printf("%d\n", t[i]);
    return 0;
}
