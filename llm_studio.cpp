#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <limits>
#include <initializer_list>
#include <utility>
#include <string>
#include <vector>

#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "comdlg32.lib")

// ============================================================================
// 1. REAL TRANSFORMER ENGINE (Llama-style: RMSNorm + RoPE + KV-Cache + SwiGLU)
// ============================================================================
struct TransformerConfig {
    int dim        = 0;
    int hidden_dim = 0;
    int n_layers   = 0;
    int n_heads    = 0;
    int n_kv_heads = 0;
    int vocab_size = 0;
    int seq_len    = 0;
};

struct TransformerWeights {
    std::vector<float> token_embedding;
    std::vector<float> rms_att, rms_ffn, rms_final;
    std::vector<float> wq, wk, wv, wo;
    std::vector<float> w1, w2, w3;
    std::vector<float> wcls;
};

class TransformerEngine {
public:
    TransformerConfig cfg;
    TransformerWeights w;
    std::vector<float> key_cache, val_cache;
    bool loaded = false;
    std::string model_name = "Built-in Reasoning Engine (No .bin loaded)";

    static void rmsnorm(std::vector<float>& o, const std::vector<float>& x,
                        const float* weight, int size) {
        float ss = 0.0f;
        for (int j = 0; j < size; ++j) ss += x[j] * x[j];
        ss = 1.0f / std::sqrt(ss / size + 1e-5f);
        for (int j = 0; j < size; ++j) o[j] = weight[j] * (ss * x[j]);
    }

    static void softmax(float* x, int size) {
        float max_val = x[0];
        for (int i = 1; i < size; ++i) max_val = std::max(max_val, x[i]);
        float sum = 0.0f;
        for (int i = 0; i < size; ++i) {
            x[i] = std::exp(x[i] - max_val);
            sum += x[i];
        }
        for (int i = 0; i < size; ++i) x[i] /= sum;
    }

    static void matmul(std::vector<float>& xout, const std::vector<float>& x,
                       const float* wt, int n, int d) {
        for (int i = 0; i < d; ++i) {
            float val = 0.0f;
            const int row = i * n;
            for (int j = 0; j < n; ++j) val += wt[row + j] * x[j];
            xout[i] = val;
        }
    }

    bool load_bin(const std::string& path) {
        // This loader targets the legacy float32 llama2.c-style layout only.
        // Build into temporary objects so a failed load never damages an active model.
        try {
            std::ifstream f(path, std::ios::binary);
            if (!f.is_open()) return false;

            f.seekg(0, std::ios::end);
            const std::streamoff file_size = f.tellg();
            f.seekg(0, std::ios::beg);
            if (file_size < static_cast<std::streamoff>(7 * sizeof(int32_t)) ||
                file_size > static_cast<std::streamoff>(2ULL * 1024 * 1024 * 1024)) return false;

            int32_t header[7] = {};
            f.read(reinterpret_cast<char*>(header), sizeof(header));
            if (!f || header[5] == std::numeric_limits<int32_t>::min()) return false;

            TransformerConfig next_cfg;
            next_cfg.dim        = header[0];
            next_cfg.hidden_dim = header[1];
            next_cfg.n_layers   = header[2];
            next_cfg.n_heads    = header[3];
            next_cfg.n_kv_heads = header[4];
            const bool shared_weights = header[5] > 0;
            next_cfg.vocab_size = std::abs(header[5]);
            next_cfg.seq_len    = header[6];

            if (next_cfg.dim <= 0 || next_cfg.dim > 16384 ||
                next_cfg.hidden_dim <= 0 || next_cfg.hidden_dim > 65536 ||
                next_cfg.n_layers <= 0 || next_cfg.n_layers > 256 ||
                next_cfg.n_heads <= 0 || next_cfg.n_heads > 256 ||
                next_cfg.n_kv_heads <= 0 || next_cfg.n_kv_heads > next_cfg.n_heads ||
                next_cfg.n_heads % next_cfg.n_kv_heads != 0 ||
                next_cfg.dim % next_cfg.n_heads != 0 ||
                (next_cfg.dim / next_cfg.n_heads) % 2 != 0 ||
                next_cfg.vocab_size <= 0 || next_cfg.vocab_size > 1000000 ||
                next_cfg.seq_len <= 0 || next_cfg.seq_len > 131072) return false;

            const size_t dim = static_cast<size_t>(next_cfg.dim);
            const size_t hidden = static_cast<size_t>(next_cfg.hidden_dim);
            const size_t layers = static_cast<size_t>(next_cfg.n_layers);
            const size_t vocab = static_cast<size_t>(next_cfg.vocab_size);
            const size_t kv_dim = dim * static_cast<size_t>(next_cfg.n_kv_heads) /
                                  static_cast<size_t>(next_cfg.n_heads);
            const size_t classifier_count = vocab * dim;
            const uint64_t float_count =
                static_cast<uint64_t>(vocab) * dim +
                static_cast<uint64_t>(layers) * dim +
                static_cast<uint64_t>(layers) * dim * dim +
                2ULL * layers * dim * kv_dim +
                static_cast<uint64_t>(layers) * dim * dim +
                static_cast<uint64_t>(layers) * dim +
                static_cast<uint64_t>(layers) * dim * hidden +
                static_cast<uint64_t>(layers) * hidden * dim +
                static_cast<uint64_t>(layers) * dim * hidden + dim +
                (shared_weights ? 0ULL : static_cast<uint64_t>(classifier_count));
            const uint64_t minimum_size = 7ULL * sizeof(int32_t) + float_count * sizeof(float);
            if (minimum_size > static_cast<uint64_t>(file_size)) return false;

            TransformerWeights next_w;
            auto read_floats = [&](std::vector<float>& vec, size_t count) -> bool {
                if (count > vec.max_size() || count > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(float))
                    return false;
                vec.resize(count);
                f.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(count * sizeof(float)));
                return static_cast<bool>(f);
            };

            if (!read_floats(next_w.token_embedding, vocab * dim) ||
                !read_floats(next_w.rms_att, layers * dim) ||
                !read_floats(next_w.wq, layers * dim * dim) ||
                !read_floats(next_w.wk, layers * dim * kv_dim) ||
                !read_floats(next_w.wv, layers * dim * kv_dim) ||
                !read_floats(next_w.wo, layers * dim * dim) ||
                !read_floats(next_w.rms_ffn, layers * dim) ||
                !read_floats(next_w.w1, layers * dim * hidden) ||
                !read_floats(next_w.w2, layers * hidden * dim) ||
                !read_floats(next_w.w3, layers * dim * hidden) ||
                !read_floats(next_w.rms_final, dim)) return false;

            if (shared_weights) {
                next_w.wcls = next_w.token_embedding;
            } else {
                // The legacy format may place RoPE tables before the classifier.
                f.clear();
                f.seekg(-static_cast<std::streamoff>(classifier_count * sizeof(float)), std::ios::end);
                if (!f || !read_floats(next_w.wcls, classifier_count)) return false;
            }

            const size_t cache_count = layers * static_cast<size_t>(next_cfg.seq_len) * kv_dim;
            // Keep this experimental CPU loader within a conservative memory budget.
            if (cache_count > 64ULL * 1024 * 1024) return false;
            std::vector<float> next_key_cache(cache_count, 0.0f);
            std::vector<float> next_val_cache(cache_count, 0.0f);

            cfg = next_cfg;
            w = std::move(next_w);
            key_cache = std::move(next_key_cache);
            val_cache = std::move(next_val_cache);
            loaded = true;
            const size_t slash = path.find_last_of("\\/");
            model_name = (slash == std::string::npos) ? path : path.substr(slash + 1);
            return true;
        } catch (...) {
            return false;
        }
    }

    std::vector<float> forward(int token, int pos) {
        if (!loaded || token < 0 || token >= cfg.vocab_size || pos < 0 || pos >= cfg.seq_len ||
            cfg.n_heads <= 0 || cfg.n_kv_heads <= 0) return {};
        int dim = cfg.dim;
        int kv_dim = (cfg.dim * cfg.n_kv_heads) / cfg.n_heads;
        int kv_mul = cfg.n_heads / cfg.n_kv_heads;
        int head_size = dim / cfg.n_heads;

        std::vector<float> x(w.token_embedding.begin() + token * dim,
                             w.token_embedding.begin() + (token + 1) * dim);
        std::vector<float> xb(dim), xb2(dim), q(dim), k(kv_dim), v(kv_dim);
        std::vector<float> hb(cfg.hidden_dim), hb2(cfg.hidden_dim);
        std::vector<float> att(cfg.seq_len);

        for (int l = 0; l < cfg.n_layers; ++l) {
            rmsnorm(xb, x, &w.rms_att[l * dim], dim);

            matmul(q, xb, &w.wq[l * dim * dim], dim, dim);
            matmul(k, xb, &w.wk[l * dim * kv_dim], dim, kv_dim);
            matmul(v, xb, &w.wv[l * dim * kv_dim], dim, kv_dim);

            // RoPE
            for (int i = 0; i < dim; i += 2) {
                int head_dim = i % head_size;
                float freq = 1.0f / std::pow(10000.0f, static_cast<float>(head_dim) / head_size);
                float val = pos * freq;
                float fcr = std::cos(val), fci = std::sin(val);
                int rotn = (i < kv_dim) ? 2 : 1;
                for (int r = 0; r < rotn; ++r) {
                    auto& vec = (r == 0) ? q : k;
                    float v0 = vec[i], v1 = vec[i + 1];
                    vec[i]     = v0 * fcr - v1 * fci;
                    vec[i + 1] = v0 * fci + v1 * fcr;
                }
            }

            size_t loff = static_cast<size_t>(l) * cfg.seq_len * kv_dim;
            std::copy(k.begin(), k.end(), key_cache.begin() + loff + pos * kv_dim);
            std::copy(v.begin(), v.end(), val_cache.begin() + loff + pos * kv_dim);

            std::fill(xb.begin(), xb.end(), 0.0f);
            for (int h = 0; h < cfg.n_heads; ++h) {
                float* qh = &q[h * head_size];
                int kv_head = h / kv_mul;

                for (int t = 0; t <= pos; ++t) {
                    float* kh = &key_cache[loff + t * kv_dim + kv_head * head_size];
                    float score = 0.0f;
                    for (int i = 0; i < head_size; ++i) score += qh[i] * kh[i];
                    att[t] = score / std::sqrt(static_cast<float>(head_size));
                }
                softmax(att.data(), pos + 1);

                float* xbh = &xb[h * head_size];
                for (int t = 0; t <= pos; ++t) {
                    float* vh = &val_cache[loff + t * kv_dim + kv_head * head_size];
                    float a = att[t];
                    for (int i = 0; i < head_size; ++i) xbh[i] += a * vh[i];
                }
            }

            matmul(xb2, xb, &w.wo[l * dim * dim], dim, dim);
            for (int i = 0; i < dim; ++i) x[i] += xb2[i];

            rmsnorm(xb, x, &w.rms_ffn[l * dim], dim);
            matmul(hb,  xb, &w.w1[l * dim * cfg.hidden_dim], dim, cfg.hidden_dim);
            matmul(hb2, xb, &w.w3[l * dim * cfg.hidden_dim], dim, cfg.hidden_dim);
            for (int i = 0; i < cfg.hidden_dim; ++i) {
                float silu = hb[i] / (1.0f + std::exp(-hb[i]));
                hb[i] = silu * hb2[i];
            }
            matmul(xb, hb, &w.w2[l * cfg.hidden_dim * dim], cfg.hidden_dim, dim);
            for (int i = 0; i < dim; ++i) x[i] += xb[i];
        }

        rmsnorm(x, x, w.rms_final.data(), dim);
        std::vector<float> logits(cfg.vocab_size);
        matmul(logits, x, w.wcls.data(), dim, cfg.vocab_size);
        return logits;
    }
};

// ============================================================================
// 2. BUILT-IN MATH & REASONING ENGINE (Works out-of-the-box without .bin)
// ============================================================================
class MathParser {
    std::string s;
    size_t pos = 0;

    void skip() { while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos; }

    double parse_expr() {
        double v = parse_term();
        while (true) {
            skip();
            if (pos < s.size() && s[pos] == '+') { ++pos; v += parse_term(); }
            else if (pos < s.size() && s[pos] == '-') { ++pos; v -= parse_term(); }
            else break;
        }
        return v;
    }

    double parse_term() {
        double v = parse_power();
        while (true) {
            skip();
            if (pos < s.size() && s[pos] == '*') { ++pos; v *= parse_power(); }
            else if (pos < s.size() && s[pos] == '/') {
                ++pos;
                double d = parse_power();
                if (std::abs(d) < 1e-15) throw std::runtime_error("Division by zero");
                v /= d;
            } else break;
        }
        return v;
    }

    double parse_power() {
        double v = parse_factor();
        skip();
        if (pos < s.size() && s[pos] == '^') {
            ++pos;
            v = std::pow(v, parse_power());
        }
        return v;
    }

    double parse_factor() {
        skip();
        if (pos >= s.size()) throw std::runtime_error("Unexpected end");
        if (s[pos] == '+') { ++pos; return parse_factor(); }
        if (s[pos] == '-') { ++pos; return -parse_factor(); }
        if (s[pos] == '(') {
            ++pos;
            double v = parse_expr();
            skip();
            if (pos >= s.size() || s[pos] != ')') throw std::runtime_error("Missing closing parenthesis");
            ++pos;
            return v;
        }
        if (std::isalpha(static_cast<unsigned char>(s[pos]))) {
            size_t start = pos;
            while (pos < s.size() && std::isalpha(static_cast<unsigned char>(s[pos]))) ++pos;
            std::string fn = s.substr(start, pos - start);
            for (char& c : fn) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (fn == "pi") return 3.14159265358979323846;
            if (fn == "e")  return 2.71828182845904523536;
            double arg = parse_factor();
            if (fn == "sqrt") return std::sqrt(arg);
            if (fn == "sin")  return std::sin(arg);
            if (fn == "cos")  return std::cos(arg);
            if (fn == "tan")  return std::tan(arg);
            if (fn == "log")  return std::log(arg);
            if (fn == "abs")  return std::abs(arg);
            throw std::runtime_error("Unknown function");
        }
        size_t start = pos;
        while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) || s[pos] == '.')) ++pos;
        if (start == pos) throw std::runtime_error("Expected number");
        return std::stod(s.substr(start, pos - start));
    }

public:
    static bool try_eval(const std::string& input, double& out) {
        std::string expr;
        for (char c : input) {
            if (std::isdigit(static_cast<unsigned char>(c)) || std::isalpha(static_cast<unsigned char>(c)) ||
                c == '+' || c == '-' || c == '*' || c == '/' || c == '^' ||
                c == '(' || c == ')' || c == '.' || c == ' ') {
                expr.push_back(c);
            }
        }
        // Require at least one operator or math function
        bool has_op = false;
        for (char c : expr) {
            if (c == '+' || c == '-' || c == '*' || c == '/' || c == '^') has_op = true;
        }
        if (!has_op && expr.find("sqrt") == std::string::npos &&
            expr.find("sin") == std::string::npos && expr.find("cos") == std::string::npos) {
            return false;
        }

        // Extract the math-looking substring starting at first digit, '(', or function
        size_t first = expr.find_first_of("0123456789(");
        for (const char* fn : {"sqrt", "sin", "cos", "tan", "log", "abs"}) {
            size_t p = expr.find(fn);
            if (p != std::string::npos && (first == std::string::npos || p < first)) first = p;
        }
        if (first == std::string::npos) return false;

        MathParser parser;
        parser.s = expr.substr(first);
        try {
            out = parser.parse_expr();
            parser.skip();
            return parser.pos == parser.s.size() && std::isfinite(out);
        } catch (...) {
            return false;
        }
    }
};

struct KnowledgeEntry {
    std::vector<std::string> keywords;
    std::string topic;
    std::string answer;
};

class IntelligentAssistant {
    std::vector<KnowledgeEntry> kb;
    std::string user_name;
    std::vector<std::string> history;

    static std::string to_lower(std::string s) {
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }

    static std::vector<std::string> tokenize_words(const std::string& s) {
        std::vector<std::string> words;
        std::string cur;
        for (char c : s) {
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '+' || c == '#') {
                cur.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
            } else if (!cur.empty()) {
                words.push_back(cur);
                cur.clear();
            }
        }
        if (!cur.empty()) words.push_back(cur);
        return words;
    }

public:
    IntelligentAssistant() {
        kb = {
            {{"transformer", "attention", "llm", "gpt", "llama", "neural", "work", "rope", "swiglu"},
             "Transformer Architecture",
             "Modern LLMs use a decoder-only Transformer:\r\n"
             "1. Tokenization & Embeddings: Text is split into subword tokens and mapped to dense vectors.\r\n"
             "2. Self-Attention + RoPE: Each token attends to prior tokens using Query/Key/Value projections with Rotary Positional Embeddings.\r\n"
             "3. KV Cache: Past Keys and Values are cached so autoregressive generation runs in linear time per token.\r\n"
             "4. SwiGLU FFN + RMSNorm: Stabilizes activations and transforms representations before predicting the next token's probability distribution."},

            {{"c++", "cpp", "pointer", "memory", "raii", "compile", "exe", "faster"},
             "C++ Systems & Performance",
             "C++ excels at systems programming and AI inference because of deterministic memory control (RAII), zero-overhead abstractions, cache-friendly contiguous arrays (std::vector), and SIMD/AVX vectorization. This app itself compiles directly to a native Windows .exe using only the C++20 standard library and Win32 API."},

            {{"python", "pytorch", "tensorflow", "ml", "ai", "train"},
             "Machine Learning & Training",
             "Training an LLM typically happens in Python (PyTorch) using AdamW, mixed precision (BF16/FP16), and cross-entropy loss over trillions of tokens. Inference is often exported to C++ (like llama.cpp or this engine) for maximum speed and low memory overhead."},

            {{"algorithm", "sort", "search", "big", "complexity", "quicksort", "binary"},
             "Algorithms & Complexity",
             "Key algorithm benchmarks:\r\n"
             "- Binary Search: O(log n) time on sorted arrays.\r\n"
             "- Hash Table Lookup: O(1) average time.\r\n"
             "- Quicksort / Mergesort: O(n log n) average time.\r\n"
             "- Transformer Attention: O(n^2) over sequence length n during prefill, O(n) per generated token with a KV cache."},

            {{"space", "planet", "sun", "earth", "mars", "black", "hole", "universe", "light", "speed"},
             "Astrophysics & Space",
             "The speed of light in a vacuum is 299,792,458 m/s. Light from the Sun takes ~8 minutes 20 seconds to reach Earth. Mars orbits at ~1.52 AU, and black holes form when massive stars collapse beyond their Schwarzschild radius."},

            {{"quantum", "qubit", "superposition", "entanglement"},
             "Quantum Computing",
             "Unlike classical bits (0 or 1), a qubit exists in a superposition alpha|0> + beta|1>. Entanglement links qubits so measuring one immediately determines the state of another, enabling exponential speedups on specific tasks like Shor's factoring algorithm."},

            {{"hello", "hi", "hey", "greetings", "morning", "evening"},
             "Greeting",
             "Hello! I'm your local C++ assistant. I can evaluate supported math expressions and answer a small built-in set of computer science, physics, and AI questions. The optional legacy .bin path is experimental and requires a matching tokenizer outside this prototype."},

            {{"who", "are", "you", "name", "what", "can", "do", "help"},
             "Capabilities",
             "I am a self-contained C++20 desktop assistant. The default mode uses a built-in math evaluator and small keyword knowledge base, not a trained general-purpose LLM. The experimental .bin loader accepts a legacy float32 weight layout; common GGUF models and tokenizers are not supported."}
        };
    }

    struct Reply {
        std::string thinking;
        std::string text;
    };

    Reply respond(const std::string& user_input, TransformerEngine& engine) {
        Reply r;
        std::string low = to_lower(user_input);
        auto words = tokenize_words(user_input);

        // Remember user's name if introduced
        size_t name_pos = low.find("my name is ");
        if (name_pos != std::string::npos) {
            std::string rest = user_input.substr(name_pos + 11);
            size_t end = rest.find_first_of(" .,!?\r\n");
            user_name = (end == std::string::npos) ? rest : rest.substr(0, end);
            r.thinking = "Detected user introduction. Storing name='" + user_name + "' in session memory.";
            r.text = "Nice to meet you, " + user_name + "! I'll remember that during our conversation.";
            history.push_back(user_input);
            return r;
        }

        if (low.find("what is my name") != std::string::npos || low.find("who am i") != std::string::npos) {
            r.thinking = "Checking session memory for stored user_name.";
            r.text = user_name.empty()
                ? "You haven't told me your name yet! Say 'My name is ...' and I'll remember it."
                : "Your name is " + user_name + ".";
            return r;
        }

        // If a real .bin Transformer model is loaded, run actual neural inference
        if (engine.loaded) {
            std::ostringstream th;
            th << "Running experimental raw Transformer forward pass (" << engine.cfg.n_layers
               << " layers, dim=" << engine.cfg.dim << ", vocab=" << engine.cfg.vocab_size << ").";
            r.thinking = th.str();

            std::mt19937 rng(static_cast<unsigned int>(GetTickCount64()));
            std::string out;
            int token = 1; // BOS
            int pos = 0;
            for (int step = 0; step < 64 && pos < engine.cfg.seq_len; ++step) {
                auto logits = engine.forward(token, pos);
                if (logits.empty()) break;
                for (float& l : logits) l /= 0.8f;
                TransformerEngine::softmax(logits.data(), engine.cfg.vocab_size);
                std::discrete_distribution<int> dist(logits.begin(), logits.end());
                token = dist(rng);
                if (token == 2 || token == 0) break; // EOS
                if (token >= 32 && token <= 126) out.push_back(static_cast<char>(token));
                else out.push_back(' ');
                ++pos;
            }
            r.text = out.empty() ? "[EOS]" : out;
            return r;
        }

        // 1. Check Math Evaluator
        double math_res = 0.0;
        if (MathParser::try_eval(user_input, math_res)) {
            std::ostringstream th, ans;
            th << "Intent: Mathematical computation.\r\n"
               << "Parsed expression via recursive-descent parser -> evaluated to " << math_res << ".";
            r.thinking = th.str();
            ans << "The result is " << std::setprecision(10) << math_res << ".";
            r.text = ans.str();
            history.push_back(user_input);
            return r;
        }

        // 2. Knowledge Base Scoring (Token Overlap)
        int best_score = 0;
        int best_idx = -1;
        for (size_t i = 0; i < kb.size(); ++i) {
            int score = 0;
            for (const auto& kw : kb[i].keywords) {
                for (const auto& w : words) {
                    if (w == kw) score += 3;
                    else if (w.size() > 3 && kw.find(w) != std::string::npos) score += 1;
                }
            }
            if (score > best_score) {
                best_score = score;
                best_idx = static_cast<int>(i);
            }
        }

        if (best_idx >= 0 && best_score >= 2) {
            std::ostringstream th;
            th << "Intent: Knowledge/Conceptual query.\r\n"
               << "Matched topic '" << kb[best_idx].topic << "' (confidence score=" << best_score << ").\r\n"
               << "Synthesizing structured response.";
            r.thinking = th.str();
            r.text = (user_name.empty() ? "" : user_name + ", ") + kb[best_idx].answer;
            history.push_back(user_input);
            return r;
        }

        // 3. General Conversational Reasoning Fallback
        std::ostringstream th;
        th << "Intent: Open-ended query (" << words.size() << " tokens).\r\n"
           << "No exact math expression or specialized KB match found; using contextual reasoning.";
        r.thinking = th.str();

        std::ostringstream ans;
        ans << "I analyzed your prompt (\"" << user_input << "\"). ";
        if (!history.empty()) {
            ans << "Building on our " << history.size() << " previous message(s): ";
        }
        ans << "I can give you exact answers on math (try 'sqrt(144) + 25 * 4'), C++, Transformer/LLM architecture, algorithms, quantum computing, or space. "
            << "The experimental .bin loader accepts a legacy float32 weight layout, but this prototype does not include a tokenizer and is not a drop-in GGUF/Llama chat runtime.";
        r.text = ans.str();
        history.push_back(user_input);
        return r;
    }

    void clear_memory() { history.clear(); }
};

// ============================================================================
// 3. NATIVE WIN32 DESKTOP UI
// ============================================================================
enum {
    IDC_CHAT_BOX  = 101,
    IDC_INPUT_BOX = 102,
    IDC_SEND_BTN  = 103,
    IDC_LOAD_BTN  = 104,
    IDC_THINK_BTN = 105,
    IDC_CLEAR_BTN = 106,
    IDC_STATUS    = 107
};

HWND hChat, hInput, hSend, hLoad, hThink, hClear, hStatus;
HFONT hFontUI, hFontMono;
TransformerEngine g_engine;
IntelligentAssistant g_assistant;
bool g_show_thinking = true;
std::string g_chat_log;

void AppendChat(const std::string& text) {
    g_chat_log += text + "\r\n";
    SetWindowTextA(hChat, g_chat_log.c_str());
    int len = GetWindowTextLengthA(hChat);
    SendMessageA(hChat, EM_SETSEL, len, len);
    SendMessageA(hChat, EM_SCROLLCARET, 0, 0);
}

void HandleSend() {
    char buf[4096];
    GetWindowTextA(hInput, buf, sizeof(buf));
    std::string prompt(buf);
    if (prompt.empty()) return;

    SetWindowTextA(hInput, "");
    AppendChat("You: " + prompt);

    auto reply = g_assistant.respond(prompt, g_engine);
    if (g_show_thinking && !reply.thinking.empty()) {
        AppendChat("  <think>\r\n  " + reply.thinking + "\r\n  </think>");
    }
    AppendChat("AI: " + reply.text + "\r\n");
    SetFocus(hInput);
}

void HandleLoadModel(HWND hwnd) {
    char filename[MAX_PATH] = "";
    OPENFILENAMEA ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner   = hwnd;
    ofn.lpstrFilter = "Legacy float32 model weights (*.bin)\0*.bin\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile   = filename;
    ofn.nMaxFile    = MAX_PATH;
    ofn.Flags       = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;

    if (GetOpenFileNameA(&ofn)) {
        if (g_engine.load_bin(filename)) {
            SetWindowTextA(hStatus, ("Loaded legacy weights: " + g_engine.model_name).c_str());
            AppendChat("[System] Loaded Transformer model: " + g_engine.model_name + "\r\n");
        } else {
            MessageBoxA(hwnd, "Could not load this file. Expected a supported legacy float32 llama2.c-style weight file. GGUF and quantized files are not supported.",
                        "Load Error", MB_OK | MB_ICONERROR);
        }
    }
}

void LayoutControls(HWND hwnd) {
    RECT rc;
    GetClientRect(hwnd, &rc);
    int w = rc.right - rc.left;
    int h = rc.bottom - rc.top;
    int pad = 10;

    MoveWindow(hLoad,   pad, pad, 130, 30, TRUE);
    MoveWindow(hThink,  pad + 138, pad, 145, 30, TRUE);
    MoveWindow(hClear,  pad + 291, pad, 90, 30, TRUE);
    MoveWindow(hStatus, pad + 390, pad + 6, std::max(100, w - (pad * 2 + 390)), 22, TRUE);

    int chat_y = pad + 38;
    int input_h = 34;
    int chat_h = std::max(100, h - chat_y - input_h - pad * 2);
    MoveWindow(hChat, pad, chat_y, w - pad * 2, chat_h, TRUE);

    int input_y = chat_y + chat_h + pad;
    int btn_w = 90;
    MoveWindow(hInput, pad, input_y, w - pad * 3 - btn_w, input_h, TRUE);
    MoveWindow(hSend,  w - pad - btn_w, input_y, btn_w, input_h, TRUE);
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_CREATE: {
            hFontUI = CreateFontA(18, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                  DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                  CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, "Segoe UI");
            hFontMono = CreateFontA(17, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                    DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                    CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, "Consolas");

            hLoad = CreateWindowExA(0, "BUTTON", "Load .bin Model",
                                    WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                                    0, 0, 0, 0, hwnd, (HMENU)IDC_LOAD_BTN, nullptr, nullptr);
            hThink = CreateWindowExA(0, "BUTTON", "Thinking: ON",
                                     WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                                     0, 0, 0, 0, hwnd, (HMENU)IDC_THINK_BTN, nullptr, nullptr);
            hClear = CreateWindowExA(0, "BUTTON", "Clear Chat",
                                     WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                                     0, 0, 0, 0, hwnd, (HMENU)IDC_CLEAR_BTN, nullptr, nullptr);
            hStatus = CreateWindowExA(0, "STATIC", g_engine.model_name.c_str(),
                                      WS_CHILD | WS_VISIBLE | SS_LEFT,
                                      0, 0, 0, 0, hwnd, (HMENU)IDC_STATUS, nullptr, nullptr);

            hChat = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "",
                                    WS_CHILD | WS_VISIBLE | WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY,
                                    0, 0, 0, 0, hwnd, (HMENU)IDC_CHAT_BOX, nullptr, nullptr);
            hInput = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "",
                                     WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                     0, 0, 0, 0, hwnd, (HMENU)IDC_INPUT_BOX, nullptr, nullptr);
            hSend = CreateWindowExA(0, "BUTTON", "Send",
                                    WS_CHILD | WS_VISIBLE | BS_DEFPUSHBUTTON,
                                    0, 0, 0, 0, hwnd, (HMENU)IDC_SEND_BTN, nullptr, nullptr);

            for (HWND ctrl : {hLoad, hThink, hClear, hStatus, hInput, hSend}) {
                SendMessageA(ctrl, WM_SETFONT, (WPARAM)hFontUI, TRUE);
            }
            SendMessageA(hChat, WM_SETFONT, (WPARAM)hFontMono, TRUE);

            AppendChat("AI: Welcome to C++ LLM Studio! Try math (sqrt(144) + 18 * 3), C++, Transformers, algorithms, or space. Built-in mode is a small offline knowledge assistant, not a trained LLM.\r\n");
            LayoutControls(hwnd);
            SetFocus(hInput);
            return 0;
        }
        case WM_SIZE:
            LayoutControls(hwnd);
            return 0;
        case WM_GETMINMAXINFO: {
            auto* info = reinterpret_cast<MINMAXINFO*>(lParam);
            info->ptMinTrackSize.x = 640;
            info->ptMinTrackSize.y = 420;
            return 0;
        }
        case WM_COMMAND: {
            int id = LOWORD(wParam);
            if (id == IDC_SEND_BTN || id == IDOK) {
                HandleSend();
            } else if (id == IDC_LOAD_BTN) {
                HandleLoadModel(hwnd);
            } else if (id == IDC_THINK_BTN) {
                g_show_thinking = !g_show_thinking;
                SetWindowTextA(hThink, g_show_thinking ? "Thinking: ON" : "Thinking: OFF");
            } else if (id == IDC_CLEAR_BTN) {
                g_chat_log.clear();
                g_assistant.clear_memory();
                SetWindowTextA(hChat, "");
            }
            return 0;
        }
        case WM_DESTROY:
            DeleteObject(hFontUI);
            DeleteObject(hFontMono);
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcA(hwnd, msg, wParam, lParam);
}

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE, LPSTR, int nCmdShow) {
    WNDCLASSEXA wc = {};
    wc.cbSize        = sizeof(wc);
    wc.lpfnWndProc   = WndProc;
    wc.hInstance     = hInst;
    wc.hCursor       = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.lpszClassName = "CppLLMStudioClass";
    if (!RegisterClassExA(&wc)) {
        MessageBoxA(nullptr, "Could not register the application window class.", "C++ LLM Studio", MB_OK | MB_ICONERROR);
        return 1;
    }

    HWND hwnd = CreateWindowExA(0, "CppLLMStudioClass", "C++ LLM Studio",
                                WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                                820, 600, nullptr, nullptr, hInst, nullptr);
    if (!hwnd) {
        MessageBoxA(nullptr, "Could not create the application window.", "C++ LLM Studio", MB_OK | MB_ICONERROR);
        return 1;
    }
    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    MSG msg;
    while (GetMessageA(&msg, nullptr, 0, 0)) {
        if (!IsDialogMessageA(hwnd, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
    }
    return static_cast<int>(msg.wParam);
}
