#include "server.hpp"
#include "json_util.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

namespace gemma {

namespace {

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_all(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

bool send_http_chunk(int fd, const std::string& s) {
    if (s.empty()) return true;
    char hdr[32];
    int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", s.size());
    return send_all(fd, hdr, static_cast<size_t>(n)) &&
           send_all(fd, s.data(), s.size()) &&
           send_all(fd, "\r\n", 2);
}

bool send_http_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

void send_json_response(int fd, int status_code, const char* status_text,
                        const std::string& body, bool keep_alive) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n"
        << "\r\n";
    std::string h = hdr.str();
    send_all(fd, h);
    send_all(fd, body);
}

void send_error(int fd, int code, const char* status_text, const std::string& msg, bool keep_alive) {
    JsonValue err = JsonValue::make_object();
    JsonValue inner = JsonValue::make_object();
    inner.obj["message"] = JsonValue::make_string(msg);
    inner.obj["type"] = JsonValue::make_string("invalid_request_error");
    err.obj["error"] = std::move(inner);
    send_json_response(fd, code, status_text, json_dump(err), keep_alive);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
};

std::string to_lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool read_http_request(int fd, std::string& leftover, HttpRequest& req) {
    char buf[8192];
    size_t header_end = std::string::npos;
    while ((header_end = leftover.find("\r\n\r\n")) == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        leftover.append(buf, static_cast<size_t>(n));
        if (leftover.size() > 16 * 1024 * 1024) return false;
    }

    std::string header_block = leftover.substr(0, header_end);
    leftover.erase(0, header_end + 4);

    std::istringstream hs(header_block);
    std::string request_line;
    if (!std::getline(hs, request_line)) return false;
    if (!request_line.empty() && request_line.back() == '\r') request_line.pop_back();

    std::istringstream rls(request_line);
    std::string version;
    rls >> req.method >> req.path >> version;
    if (req.method.empty() || req.path.empty()) return false;

    // Strip query string
    auto qpos = req.path.find('?');
    if (qpos != std::string::npos) {
        req.path = req.path.substr(0, qpos);
    }

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = (version != "HTTP/1.0");

    std::string line;
    while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = to_lower(line.substr(0, colon));
        std::string val = line.substr(colon + 1);
        size_t s = 0;
        while (s < val.size() && (val[s] == ' ' || val[s] == '\t')) ++s;
        val = val.substr(s);

        if (key == "content-length") {
            content_length = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
        } else if (key == "transfer-encoding" && to_lower(val).find("chunked") != std::string::npos) {
            chunked = true;
        } else if (key == "connection") {
            std::string lv = to_lower(val);
            if (lv.find("close") != std::string::npos) req.keep_alive = false;
            else if (lv.find("keep-alive") != std::string::npos) req.keep_alive = true;
        }
    }

    req.body.clear();
    if (chunked) {
        // Basic chunked transfer decoding
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = leftover.find("\r\n")) == std::string::npos) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                leftover.append(buf, static_cast<size_t>(n));
            }
            size_t chunk_sz = static_cast<size_t>(std::strtoull(leftover.substr(0, crlf).c_str(), nullptr, 16));
            leftover.erase(0, crlf + 2);
            if (chunk_sz == 0) {
                while (leftover.size() < 2) {
                    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                    if (n <= 0) break;
                    leftover.append(buf, static_cast<size_t>(n));
                }
                if (leftover.size() >= 2) leftover.erase(0, 2);
                break;
            }
            while (leftover.size() < chunk_sz + 2) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                leftover.append(buf, static_cast<size_t>(n));
            }
            req.body.append(leftover.data(), chunk_sz);
            leftover.erase(0, chunk_sz + 2);
        }
    } else if (content_length > 0) {
        while (leftover.size() < content_length) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            leftover.append(buf, static_cast<size_t>(n));
        }
        req.body.assign(leftover.data(), content_length);
        leftover.erase(0, content_length);
    }

    return true;
}

struct SamplingConfig {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    int max_tokens = 128;
    int min_tokens = 0;
    bool ignore_eos = false;
    bool cache_prompt = true;
    bool stream = false;
    bool include_usage = false;
    bool return_token_ids = false;
    int logprobs_k = 0;
    uint64_t seed = 42;
    std::vector<std::string> stop;
};

SamplingConfig parse_sampling_config(const JsonValue& j) {
    SamplingConfig sc;
    if (j.has("temperature") && j.get("temperature")->is_number()) {
        sc.temperature = static_cast<float>(j.get_number("temperature", 0.0));
    }
    if (j.has("top_p") && j.get("top_p")->is_number()) {
        sc.top_p = static_cast<float>(j.get_number("top_p", 1.0));
    }
    if (j.has("top_k") && j.get("top_k")->is_number()) {
        sc.top_k = static_cast<int>(j.get_int("top_k", 0));
    }
    if (j.has("max_tokens") && j.get("max_tokens")->is_number()) {
        sc.max_tokens = static_cast<int>(j.get_int("max_tokens", 128));
    } else if (j.has("max_completion_tokens") && j.get("max_completion_tokens")->is_number()) {
        sc.max_tokens = static_cast<int>(j.get_int("max_completion_tokens", 128));
    }
    if (j.has("min_tokens") && j.get("min_tokens")->is_number()) {
        sc.min_tokens = static_cast<int>(j.get_int("min_tokens", 0));
    }
    sc.ignore_eos = j.get_bool("ignore_eos", false);
    if (j.has("cache_prompt") && j.get("cache_prompt")->is_bool()) {
        sc.cache_prompt = j.get_bool("cache_prompt", true);
    }
    sc.stream = j.get_bool("stream", false);
    sc.return_token_ids = j.get_bool("return_token_ids", false);
    if (const auto* so = j.get("stream_options"); so && so->is_object()) {
        sc.include_usage = so->get_bool("include_usage", false);
    }
    if (const auto* lp = j.get("logprobs")) {
        if (lp->is_number()) sc.logprobs_k = static_cast<int>(lp->num);
        else if (lp->is_bool() && lp->b) sc.logprobs_k = static_cast<int>(j.get_int("top_logprobs", 5));
    }
    if (j.has("top_logprobs") && j.get("top_logprobs")->is_number()) {
        sc.logprobs_k = std::max(sc.logprobs_k, static_cast<int>(j.get_int("top_logprobs", 0)));
    }
    if (j.has("seed") && j.get("seed")->is_number()) {
        sc.seed = static_cast<uint64_t>(j.get_int("seed", 42));
    }
    if (const auto* st = j.get("stop")) {
        if (st->is_string() && !st->str.empty()) {
            sc.stop.push_back(st->str);
        } else if (st->is_array()) {
            for (const auto& elem : st->arr) {
                if (elem.is_string() && !elem.str.empty()) sc.stop.push_back(elem.str);
            }
        }
    }
    return sc;
}

struct SampleOut {
    int32_t token = 0;
    float logprob = 0.0f;
    std::vector<std::pair<int32_t, float>> top_logprobs;
};

SampleOut sample_from_logits(const float* logits, int vocab_size,
                             const SamplingConfig& sc, std::mt19937& rng,
                             bool forbid_eog, const Tokenizer& tok,
                             int32_t gpu_argmax = -1) {
    SampleOut out;

    if (sc.temperature <= 1e-6f && sc.logprobs_k == 0 &&
        gpu_argmax >= 0 && !(forbid_eog && tok.is_eog(gpu_argmax))) {
        out.token = gpu_argmax;
        return out;
    }

    // Find max logit (for numerical stability and greedy argmax)
    float max_val = -1e30f;
    int32_t best_id = 0;
    for (int i = 0; i < vocab_size; ++i) {
        if (forbid_eog && tok.is_eog(i)) continue;
        float v = logits[i];
        if (v > max_val) {
            max_val = v;
            best_id = i;
        }
    }

    auto compute_logprobs = [&](int32_t chosen, int k) {
        double sum_exp = 0.0;
        for (int i = 0; i < vocab_size; ++i) {
            sum_exp += std::exp(static_cast<double>(logits[i] - max_val));
        }
        float log_z = max_val + static_cast<float>(std::log(sum_exp));
        out.logprob = logits[chosen] - log_z;
        if (k > 0) {
            int kk = std::min(k, vocab_size);
            std::vector<std::pair<float, int32_t>> top;
            top.reserve(kk + 1);
            for (int i = 0; i < vocab_size; ++i) {
                float v = logits[i];
                if (static_cast<int>(top.size()) < kk) {
                    top.push_back({v, i});
                    if (static_cast<int>(top.size()) == kk) {
                        std::make_heap(top.begin(), top.end(),
                                       [](const auto& a, const auto& b) { return a.first > b.first; });
                    }
                } else if (v > top.front().first) {
                    std::pop_heap(top.begin(), top.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                    top.back() = {v, i};
                    std::push_heap(top.begin(), top.end(),
                                   [](const auto& a, const auto& b) { return a.first > b.first; });
                }
            }
            std::sort(top.begin(), top.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            out.top_logprobs.reserve(top.size());
            for (const auto& p : top) {
                out.top_logprobs.push_back({p.second, p.first - log_z});
            }
        }
    };

    if (sc.temperature <= 1e-6f) {
        out.token = best_id;
        if (sc.logprobs_k > 0) {
            compute_logprobs(best_id, sc.logprobs_k);
        }
        return out;
    }

    // Temperature + optional top-k + top-p sampling
    int k = (sc.top_k > 0 && sc.top_k < vocab_size) ? sc.top_k : std::min(vocab_size, 256);
    std::vector<std::pair<float, int32_t>> cands;
    cands.reserve(k + 1);
    for (int i = 0; i < vocab_size; ++i) {
        if (forbid_eog && tok.is_eog(i)) continue;
        float v = logits[i];
        if (static_cast<int>(cands.size()) < k) {
            cands.push_back({v, i});
            if (static_cast<int>(cands.size()) == k) {
                std::make_heap(cands.begin(), cands.end(),
                               [](const auto& a, const auto& b) { return a.first > b.first; });
            }
        } else if (v > cands.front().first) {
            std::pop_heap(cands.begin(), cands.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
            cands.back() = {v, i};
            std::push_heap(cands.begin(), cands.end(),
                           [](const auto& a, const auto& b) { return a.first > b.first; });
        }
    }
    std::sort(cands.begin(), cands.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    float inv_t = 1.0f / sc.temperature;
    float top_logit = cands[0].first;
    std::vector<float> probs(cands.size());
    float sum_p = 0.0f;
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp((cands[i].first - top_logit) * inv_t);
        sum_p += probs[i];
    }
    float cum = 0.0f;
    size_t keep = cands.size();
    if (sc.top_p > 0.0f && sc.top_p < 1.0f) {
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += probs[i] / sum_p;
            if (cum >= sc.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    float keep_sum = 0.0f;
    for (size_t i = 0; i < keep; ++i) keep_sum += probs[i];
    std::uniform_real_distribution<float> dist(0.0f, keep_sum);
    float r = dist(rng);
    float acc = 0.0f;
    int32_t chosen = cands[0].second;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) {
            chosen = cands[i].second;
            break;
        }
    }
    out.token = chosen;
    if (sc.logprobs_k > 0) {
        compute_logprobs(chosen, sc.logprobs_k);
    }
    return out;
}

// Extract valid UTF-8 prefix from buffer, leaving incomplete trailing bytes in `pending`.
std::string pop_valid_utf8(std::string& pending) {
    size_t i = 0;
    size_t n = pending.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(pending[i]);
        size_t need = 1;
        if ((c & 0x80) == 0x00) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else need = 1;
        if (i + need > n) break;
        i += need;
    }
    std::string ready = pending.substr(0, i);
    pending.erase(0, i);
    return ready;
}

int64_t unix_timestamp() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

} // namespace

HttpServer::HttpServer(Gemma3Model& model,
                       Tokenizer& tokenizer,
                       MetalRuntime& runtime,
                       const ServerConfig& cfg)
    : model_(model), tokenizer_(tokenizer), runtime_(runtime), cfg_(cfg) {}

int HttpServer::run() {
    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::perror("socket");
        return 1;
    }

    int yes = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) <= 0) {
        std::fprintf(stderr, "Invalid host address: %s\n", cfg_.host.c_str());
        ::close(srv_fd);
        return 1;
    }

    if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(srv_fd);
        return 1;
    }

    if (::listen(srv_fd, 64) < 0) {
        std::perror("listen");
        ::close(srv_fd);
        return 1;
    }

    std::fprintf(stderr, "[Server] Listening on http://%s:%d (model=%s, ctx=%d)\n",
                 cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str(), model_.max_ctx());
    std::fflush(stderr);

    while (true) {
        sockaddr_in cli_addr{};
        socklen_t cli_len = sizeof(cli_addr);
        int cli_fd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli_fd < 0) continue;

        int nodelay = 1;
        ::setsockopt(cli_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        struct timeval tv{};
        tv.tv_sec = 60;
        tv.tv_usec = 0;
        ::setsockopt(cli_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        std::thread([this, cli_fd]() {
            handle_client(cli_fd);
            ::close(cli_fd);
        }).detach();
    }

    ::close(srv_fd);
    return 0;
}

void HttpServer::handle_client(int client_fd) {
    std::string leftover;
    while (true) {
        HttpRequest req;
        if (!read_http_request(client_fd, leftover, req)) {
            break;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            handle_models(client_fd, req.keep_alive);
        } else if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            handle_health(client_fd, req.keep_alive);
        } else if (req.method == "POST" && req.path == "/tokenize") {
            handle_tokenize(client_fd, req.body, req.keep_alive);
        } else if (req.method == "POST" && req.path == "/logits") {
            handle_logits(client_fd, req.body, req.keep_alive);
        } else if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
            handle_chat_completions(client_fd, req.body, req.keep_alive);
        } else if (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions")) {
            handle_completions(client_fd, req.body, req.keep_alive);
        } else {
            send_error(client_fd, 404, "Not Found", "Unknown endpoint: " + req.path, req.keep_alive);
        }

        if (!req.keep_alive) break;
    }
}

void HttpServer::handle_models(int fd, bool keep_alive) {
    JsonValue root = JsonValue::make_object();
    root.obj["object"] = JsonValue::make_string("list");
    JsonValue data = JsonValue::make_array();
    JsonValue item = JsonValue::make_object();
    item.obj["id"] = JsonValue::make_string(cfg_.model_id);
    item.obj["object"] = JsonValue::make_string("model");
    item.obj["created"] = JsonValue::make_number(static_cast<double>(unix_timestamp()));
    item.obj["owned_by"] = JsonValue::make_string("metal-baseline");
    data.arr.push_back(std::move(item));
    root.obj["data"] = std::move(data);
    send_json_response(fd, 200, "OK", json_dump(root), keep_alive);
}

void HttpServer::handle_health(int fd, bool keep_alive) {
    send_json_response(fd, 200, "OK", "{\"status\":\"ok\"}", keep_alive);
}

void HttpServer::handle_tokenize(int fd, const std::string& body, bool keep_alive) {
    JsonValue j;
    if (!json_parse(body, j) || !j.is_object()) {
        send_error(fd, 400, "Bad Request", "Invalid JSON body", keep_alive);
        return;
    }
    std::string text = j.has("content") ? j.get_string("content") : j.get_string("text");
    bool add_special = j.has("add_special") ? j.get_bool("add_special", false) : false;
    bool parse_special = j.has("parse_special") ? j.get_bool("parse_special", true) : true;

    auto toks = tokenizer_.encode(text, add_special, parse_special);
    JsonValue out = JsonValue::make_object();
    JsonValue arr = JsonValue::make_array();
    arr.arr.reserve(toks.size());
    for (int32_t t : toks) arr.arr.push_back(JsonValue::make_number(static_cast<double>(t)));
    out.obj["tokens"] = std::move(arr);
    send_json_response(fd, 200, "OK", json_dump(out), keep_alive);
}

void HttpServer::handle_logits(int fd, const std::string& body, bool keep_alive) {
    JsonValue j;
    if (!json_parse(body, j) || !j.is_object()) {
        send_error(fd, 400, "Bad Request", "Invalid JSON body", keep_alive);
        return;
    }

    std::vector<int32_t> prompt_tokens;
    if (const auto* tok_arr = j.get("tokens"); tok_arr && tok_arr->is_array()) {
        for (const auto& elem : tok_arr->arr) {
            if (elem.is_number()) prompt_tokens.push_back(static_cast<int32_t>(elem.num));
        }
    } else if (j.has("prompt") && j.get("prompt")->is_string()) {
        bool add_special = j.has("add_special") ? j.get_bool("add_special", true) : true;
        prompt_tokens = tokenizer_.encode(j.get_string("prompt"), add_special, true);
    } else {
        send_error(fd, 400, "Bad Request", "Provide 'tokens' or 'prompt'", keep_alive);
        return;
    }

    if (prompt_tokens.empty() || static_cast<int>(prompt_tokens.size()) > model_.max_ctx()) {
        send_error(fd, 400, "Bad Request", "Prompt length out of bounds", keep_alive);
        return;
    }

    int top_k = static_cast<int>(j.get_int("top_k", 20));
    bool raw_all = j.get_bool("raw", false);

    std::lock_guard<std::mutex> lock(inference_mu_);
    const float* logits = model_.prefill(prompt_tokens, false);
    if (!logits) {
        send_error(fd, 500, "Internal Server Error", "Prefill failed", keep_alive);
        return;
    }

    const int V = model_.vocab_size();
    JsonValue out = JsonValue::make_object();
    out.obj["vocab_size"] = JsonValue::make_number(V);
    out.obj["prompt_tokens"] = JsonValue::make_number(static_cast<double>(prompt_tokens.size()));

    if (raw_all) {
        JsonValue arr = JsonValue::make_array();
        arr.arr.reserve(V);
        for (int i = 0; i < V; ++i) arr.arr.push_back(JsonValue::make_number(logits[i]));
        out.obj["logits"] = std::move(arr);
    } else {
        int k = std::clamp(top_k, 1, V);
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(k + 1);
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            if (static_cast<int>(top.size()) < k) {
                top.push_back({v, i});
                if (static_cast<int>(top.size()) == k) {
                    std::make_heap(top.begin(), top.end(),
                                   [](const auto& a, const auto& b) { return a.first > b.first; });
                }
            } else if (v > top.front().first) {
                std::pop_heap(top.begin(), top.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                top.back() = {v, i};
                std::push_heap(top.begin(), top.end(),
                               [](const auto& a, const auto& b) { return a.first > b.first; });
            }
        }
        std::sort(top.begin(), top.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        JsonValue arr = JsonValue::make_array();
        for (const auto& p : top) {
            JsonValue item = JsonValue::make_object();
            item.obj["id"] = JsonValue::make_number(p.second);
            item.obj["logit"] = JsonValue::make_number(p.first);
            item.obj["token"] = JsonValue::make_string(tokenizer_.decode_token(p.second, false));
            arr.arr.push_back(std::move(item));
        }
        out.obj["top_logits"] = std::move(arr);
    }

    send_json_response(fd, 200, "OK", json_dump(out), keep_alive);
}

void HttpServer::handle_chat_completions(int fd, const std::string& body, bool keep_alive) {
    JsonValue j;
    if (!json_parse(body, j) || !j.is_object()) {
        send_error(fd, 400, "Bad Request", "Invalid JSON body", keep_alive);
        return;
    }

    const auto* msgs_val = j.get("messages");
    if (!msgs_val || !msgs_val->is_array()) {
        send_error(fd, 400, "Bad Request", "Missing 'messages' array", keep_alive);
        return;
    }

    std::vector<ChatMessage> messages;
    for (const auto& m : msgs_val->arr) {
        if (!m.is_object()) continue;
        ChatMessage cm;
        cm.role = m.get_string("role", "user");
        if (const auto* c = m.get("content")) {
            if (c->is_string()) {
                cm.content = c->str;
            } else if (c->is_array()) {
                for (const auto& part : c->arr) {
                    if (part.is_object() && part.get_string("type") == "text") {
                        cm.content += part.get_string("text");
                    }
                }
            }
        }
        messages.push_back(std::move(cm));
    }

    std::string prompt = tokenizer_.apply_chat_template(messages, true);
    std::vector<int32_t> prompt_tokens = tokenizer_.encode(prompt, true, true);

    SamplingConfig sc = parse_sampling_config(j);
    if (static_cast<int>(prompt_tokens.size()) >= model_.max_ctx()) {
        send_error(fd, 400, "Bad Request", "Prompt exceeds context size", keep_alive);
        return;
    }

    std::lock_guard<std::mutex> lock(inference_mu_);
    if (cfg_.profile) runtime_.reset_profile();

    int reused = 0;
    const bool greedy_only = (sc.temperature <= 1e-6f && sc.logprobs_k == 0);
    const bool forbid_step0 = sc.ignore_eos || (0 < sc.min_tokens);
    const int32_t fe0_0 = forbid_step0 ? tokenizer_.eos_id() : -1;
    const int32_t fe1_0 = forbid_step0 ? tokenizer_.eot_id() : -1;
    const float* logits = model_.prefill(prompt_tokens, sc.cache_prompt, &reused, greedy_only, fe0_0, fe1_0);
    if (!logits) {
        send_error(fd, 500, "Internal Server Error", "Prefill failed", keep_alive);
        return;
    }
    if (cfg_.profile) {
        char hdr[128];
        std::snprintf(hdr, sizeof(hdr), "Prefill (%zu tok, reused=%d)", prompt_tokens.size(), reused);
        runtime_.print_profile(hdr);
        runtime_.reset_profile();
    }

    std::mt19937 rng(static_cast<uint32_t>(sc.seed));
    int pos = static_cast<int>(prompt_tokens.size());
    int max_gen = std::min(sc.max_tokens, model_.max_ctx() - pos);
    int64_t created = unix_timestamp();
    std::string req_id = "chatcmpl-" + std::to_string(created);

    if (sc.stream) {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: text/event-stream\r\n"
            << "Cache-Control: no-cache\r\n"
            << "Transfer-Encoding: chunked\r\n"
            << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n"
            << "\r\n";
        if (!send_all(fd, hdr.str())) return;

        std::string utf8_pending;
        std::string full_text;
        int generated = 0;
        std::string finish_reason = "length";
        const bool pipeline_env = !(std::getenv("GEMMA_PIPELINE") && std::atoi(std::getenv("GEMMA_PIPELINE")) == 0);
        const bool can_pipeline = pipeline_env && !cfg_.profile && sc.stop.empty();
        bool next_submitted = false;
        bool submit_failed = false;

        for (int step = 0; step < max_gen; ++step) {
            if (next_submitted) {
                logits = model_.decode_step_wait();
                next_submitted = false;
                if (!logits) break;
            }
            bool forbid_eog = sc.ignore_eos || (step < sc.min_tokens);
            SampleOut s = sample_from_logits(logits, model_.vocab_size(), sc, rng, forbid_eog, tokenizer_, model_.greedy_argmax());

            if (!forbid_eog && tokenizer_.is_eog(s.token)) {
                finish_reason = "stop";
                break;
            }

            // Submit next decode step asynchronously BEFORE CPU decode_token/json_dump/TCP send!
            if (can_pipeline && (step + 1 < max_gen)) {
                const bool forbid_next = sc.ignore_eos || (step + 1 < sc.min_tokens);
                if (model_.decode_step_submit(s.token, pos++, greedy_only,
                                              forbid_next ? tokenizer_.eos_id() : -1,
                                              forbid_next ? tokenizer_.eot_id() : -1)) {
                    next_submitted = true;
                } else {
                    submit_failed = true;
                }
            }

            ++generated;
            std::string piece = tokenizer_.decode_token(s.token, true);
            utf8_pending += piece;
            std::string emit = pop_valid_utf8(utf8_pending);
            full_text += emit;

            bool hit_stop = false;
            for (const auto& sw : sc.stop) {
                if (full_text.size() >= sw.size() &&
                    full_text.compare(full_text.size() - sw.size(), sw.size(), sw) == 0) {
                    hit_stop = true;
                    break;
                }
            }

            JsonValue chunk = JsonValue::make_object();
            chunk.obj["id"] = JsonValue::make_string(req_id);
            chunk.obj["object"] = JsonValue::make_string("chat.completion.chunk");
            chunk.obj["created"] = JsonValue::make_number(static_cast<double>(created));
            chunk.obj["model"] = JsonValue::make_string(cfg_.model_id);
            JsonValue choices = JsonValue::make_array();
            JsonValue ch = JsonValue::make_object();
            ch.obj["index"] = JsonValue::make_number(0);
            JsonValue delta = JsonValue::make_object();
            if (step == 0) delta.obj["role"] = JsonValue::make_string("assistant");
            delta.obj["content"] = JsonValue::make_string(emit);
            ch.obj["delta"] = std::move(delta);
            ch.obj["finish_reason"] = JsonValue::make_null();
            if (sc.return_token_ids) {
                JsonValue tids = JsonValue::make_array();
                tids.arr.push_back(JsonValue::make_number(s.token));
                ch.obj["token_ids"] = std::move(tids);
            }
            choices.arr.push_back(std::move(ch));
            chunk.obj["choices"] = std::move(choices);

            std::string sse = "data: " + json_dump(chunk) + "\n\n";
            if (!send_http_chunk(fd, sse)) break;
            if (submit_failed) break;

            if (hit_stop) {
                finish_reason = "stop";
                break;
            }

            if (!next_submitted && (step + 1 < max_gen)) {
                const bool forbid_next = sc.ignore_eos || (step + 1 < sc.min_tokens);
                logits = model_.decode_step(s.token, pos++, greedy_only,
                                            forbid_next ? tokenizer_.eos_id() : -1,
                                            forbid_next ? tokenizer_.eot_id() : -1);
                if (!logits) break;
            }
        }
        if (next_submitted) {
            model_.wait_pending();
        }

        // Send finish chunk
        {
            JsonValue chunk = JsonValue::make_object();
            chunk.obj["id"] = JsonValue::make_string(req_id);
            chunk.obj["object"] = JsonValue::make_string("chat.completion.chunk");
            chunk.obj["created"] = JsonValue::make_number(static_cast<double>(created));
            chunk.obj["model"] = JsonValue::make_string(cfg_.model_id);
            JsonValue choices = JsonValue::make_array();
            JsonValue ch = JsonValue::make_object();
            ch.obj["index"] = JsonValue::make_number(0);
            ch.obj["delta"] = JsonValue::make_object();
            ch.obj["finish_reason"] = JsonValue::make_string(finish_reason);
            choices.arr.push_back(std::move(ch));
            chunk.obj["choices"] = std::move(choices);
            send_http_chunk(fd, "data: " + json_dump(chunk) + "\n\n");
        }

        if (sc.include_usage) {
            JsonValue uchunk = JsonValue::make_object();
            uchunk.obj["id"] = JsonValue::make_string(req_id);
            uchunk.obj["object"] = JsonValue::make_string("chat.completion.chunk");
            uchunk.obj["created"] = JsonValue::make_number(static_cast<double>(created));
            uchunk.obj["model"] = JsonValue::make_string(cfg_.model_id);
            uchunk.obj["choices"] = JsonValue::make_array();
            JsonValue usage = JsonValue::make_object();
            usage.obj["prompt_tokens"] = JsonValue::make_number(static_cast<double>(prompt_tokens.size()));
            usage.obj["completion_tokens"] = JsonValue::make_number(static_cast<double>(generated));
            usage.obj["total_tokens"] = JsonValue::make_number(static_cast<double>(prompt_tokens.size() + generated));
            uchunk.obj["usage"] = std::move(usage);
            send_http_chunk(fd, "data: " + json_dump(uchunk) + "\n\n");
        }

        send_http_chunk(fd, "data: [DONE]\n\n");
        send_http_chunk_end(fd);

        if (cfg_.profile && generated > 1) {
            char hdr2[128];
            std::snprintf(hdr2, sizeof(hdr2), "Decode (%d steps)", generated - 1);
            runtime_.print_profile(hdr2);
        }
        return;
    }

    // Non-streaming chat completion
    std::string full_text;
    std::string finish_reason = "length";
    int generated = 0;
    JsonValue logprobs_content = JsonValue::make_array();

    for (int step = 0; step < max_gen; ++step) {
        bool forbid_eog = sc.ignore_eos || (step < sc.min_tokens);
        SampleOut s = sample_from_logits(logits, model_.vocab_size(), sc, rng, forbid_eog, tokenizer_, model_.greedy_argmax());

        if (!forbid_eog && tokenizer_.is_eog(s.token)) {
            finish_reason = "stop";
            break;
        }

        ++generated;
        std::string piece = tokenizer_.decode_token(s.token, true);
        full_text += piece;

        if (sc.logprobs_k > 0) {
            JsonValue lp_item = JsonValue::make_object();
            lp_item.obj["token"] = JsonValue::make_string(piece);
            lp_item.obj["logprob"] = JsonValue::make_number(s.logprob);
            JsonValue top_arr = JsonValue::make_array();
            for (const auto& p : s.top_logprobs) {
                JsonValue t = JsonValue::make_object();
                t.obj["token"] = JsonValue::make_string(tokenizer_.decode_token(p.first, false));
                t.obj["id"] = JsonValue::make_number(p.first);
                t.obj["logprob"] = JsonValue::make_number(p.second);
                top_arr.arr.push_back(std::move(t));
            }
            lp_item.obj["top_logprobs"] = std::move(top_arr);
            logprobs_content.arr.push_back(std::move(lp_item));
        }

        bool hit_stop = false;
        for (const auto& sw : sc.stop) {
            auto idx = full_text.find(sw);
            if (idx != std::string::npos) {
                full_text.resize(idx);
                hit_stop = true;
                break;
            }
        }
        if (hit_stop) {
            finish_reason = "stop";
            break;
        }

        if (step + 1 < max_gen) {
            const bool forbid_next = sc.ignore_eos || (step + 1 < sc.min_tokens);
            logits = model_.decode_step(s.token, pos++, greedy_only,
                                        forbid_next ? tokenizer_.eos_id() : -1,
                                        forbid_next ? tokenizer_.eot_id() : -1);
            if (!logits) break;
        }
    }

    if (cfg_.profile && generated > 1) {
        char hdr2[128];
        std::snprintf(hdr2, sizeof(hdr2), "Decode (%d steps)", generated - 1);
        runtime_.print_profile(hdr2);
    }

    JsonValue resp = JsonValue::make_object();
    resp.obj["id"] = JsonValue::make_string(req_id);
    resp.obj["object"] = JsonValue::make_string("chat.completion");
    resp.obj["created"] = JsonValue::make_number(static_cast<double>(created));
    resp.obj["model"] = JsonValue::make_string(cfg_.model_id);
    JsonValue choices = JsonValue::make_array();
    JsonValue ch = JsonValue::make_object();
    ch.obj["index"] = JsonValue::make_number(0);
    JsonValue msg = JsonValue::make_object();
    msg.obj["role"] = JsonValue::make_string("assistant");
    msg.obj["content"] = JsonValue::make_string(full_text);
    ch.obj["message"] = std::move(msg);
    ch.obj["finish_reason"] = JsonValue::make_string(finish_reason);
    if (sc.logprobs_k > 0) {
        JsonValue lp = JsonValue::make_object();
        lp.obj["content"] = std::move(logprobs_content);
        ch.obj["logprobs"] = std::move(lp);
    }
    choices.arr.push_back(std::move(ch));
    resp.obj["choices"] = std::move(choices);

    JsonValue usage = JsonValue::make_object();
    usage.obj["prompt_tokens"] = JsonValue::make_number(static_cast<double>(prompt_tokens.size()));
    usage.obj["completion_tokens"] = JsonValue::make_number(static_cast<double>(generated));
    usage.obj["total_tokens"] = JsonValue::make_number(static_cast<double>(prompt_tokens.size() + generated));
    resp.obj["usage"] = std::move(usage);

    send_json_response(fd, 200, "OK", json_dump(resp), keep_alive);
}

void HttpServer::handle_completions(int fd, const std::string& body, bool keep_alive) {
    JsonValue j;
    if (!json_parse(body, j) || !j.is_object()) {
        send_error(fd, 400, "Bad Request", "Invalid JSON body", keep_alive);
        return;
    }

    std::vector<int32_t> prompt_tokens;
    if (const auto* p = j.get("prompt")) {
        if (p->is_string()) {
            prompt_tokens = tokenizer_.encode(p->str, true, true);
        } else if (p->is_array()) {
            for (const auto& elem : p->arr) {
                if (elem.is_number()) prompt_tokens.push_back(static_cast<int32_t>(elem.num));
            }
        }
    }
    if (prompt_tokens.empty() || static_cast<int>(prompt_tokens.size()) >= model_.max_ctx()) {
        send_error(fd, 400, "Bad Request", "Invalid or overly long prompt", keep_alive);
        return;
    }

    SamplingConfig sc = parse_sampling_config(j);
    std::lock_guard<std::mutex> lock(inference_mu_);
    if (cfg_.profile) runtime_.reset_profile();

    int reused = 0;
    const bool greedy_only = (sc.temperature <= 1e-6f && sc.logprobs_k == 0);
    const bool forbid_step0 = sc.ignore_eos || (0 < sc.min_tokens);
    const int32_t fe0_0 = forbid_step0 ? tokenizer_.eos_id() : -1;
    const int32_t fe1_0 = forbid_step0 ? tokenizer_.eot_id() : -1;
    const float* logits = model_.prefill(prompt_tokens, sc.cache_prompt, &reused, greedy_only, fe0_0, fe1_0);
    if (!logits) {
        send_error(fd, 500, "Internal Server Error", "Prefill failed", keep_alive);
        return;
    }
    if (cfg_.profile) {
        char hdr[128];
        std::snprintf(hdr, sizeof(hdr), "Prefill (%zu tok, reused=%d)", prompt_tokens.size(), reused);
        runtime_.print_profile(hdr);
        runtime_.reset_profile();
    }

    std::mt19937 rng(static_cast<uint32_t>(sc.seed));
    int pos = static_cast<int>(prompt_tokens.size());
    int max_gen = std::min(sc.max_tokens, model_.max_ctx() - pos);
    int64_t created = unix_timestamp();
    std::string req_id = "cmpl-" + std::to_string(created);

    if (sc.stream) {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: text/event-stream\r\n"
            << "Cache-Control: no-cache\r\n"
            << "Transfer-Encoding: chunked\r\n"
            << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n"
            << "\r\n";
        if (!send_all(fd, hdr.str())) return;

        std::string utf8_pending;
        std::string full_text;
        int generated = 0;
        std::string finish_reason = "length";
        const bool pipeline_env = !(std::getenv("GEMMA_PIPELINE") && std::atoi(std::getenv("GEMMA_PIPELINE")) == 0);
        const bool can_pipeline = pipeline_env && !cfg_.profile && sc.stop.empty();
        bool next_submitted = false;
        bool submit_failed = false;

        for (int step = 0; step < max_gen; ++step) {
            if (next_submitted) {
                logits = model_.decode_step_wait();
                next_submitted = false;
                if (!logits) break;
            }
            bool forbid_eog = sc.ignore_eos || (step < sc.min_tokens);
            SampleOut s = sample_from_logits(logits, model_.vocab_size(), sc, rng, forbid_eog, tokenizer_, model_.greedy_argmax());
            if (!forbid_eog && tokenizer_.is_eog(s.token)) {
                finish_reason = "stop";
                break;
            }
            if (can_pipeline && (step + 1 < max_gen)) {
                const bool forbid_next = sc.ignore_eos || (step + 1 < sc.min_tokens);
                if (model_.decode_step_submit(s.token, pos++, greedy_only,
                                              forbid_next ? tokenizer_.eos_id() : -1,
                                              forbid_next ? tokenizer_.eot_id() : -1)) {
                    next_submitted = true;
                } else {
                    submit_failed = true;
                }
            }
            ++generated;
            utf8_pending += tokenizer_.decode_token(s.token, true);
            std::string emit = pop_valid_utf8(utf8_pending);
            full_text += emit;

            JsonValue chunk = JsonValue::make_object();
            chunk.obj["id"] = JsonValue::make_string(req_id);
            chunk.obj["object"] = JsonValue::make_string("text_completion");
            chunk.obj["created"] = JsonValue::make_number(static_cast<double>(created));
            chunk.obj["model"] = JsonValue::make_string(cfg_.model_id);
            JsonValue choices = JsonValue::make_array();
            JsonValue ch = JsonValue::make_object();
            ch.obj["index"] = JsonValue::make_number(0);
            ch.obj["text"] = JsonValue::make_string(emit);
            ch.obj["finish_reason"] = JsonValue::make_null();
            choices.arr.push_back(std::move(ch));
            chunk.obj["choices"] = std::move(choices);
            if (!send_http_chunk(fd, "data: " + json_dump(chunk) + "\n\n")) break;
            if (submit_failed) break;

            if (!next_submitted && (step + 1 < max_gen)) {
                const bool forbid_next = sc.ignore_eos || (step + 1 < sc.min_tokens);
                logits = model_.decode_step(s.token, pos++, greedy_only,
                                            forbid_next ? tokenizer_.eos_id() : -1,
                                            forbid_next ? tokenizer_.eot_id() : -1);
                if (!logits) break;
            }
        }
        if (next_submitted) {
            model_.wait_pending();
        }

        JsonValue endc = JsonValue::make_object();
        endc.obj["id"] = JsonValue::make_string(req_id);
        endc.obj["object"] = JsonValue::make_string("text_completion");
        endc.obj["created"] = JsonValue::make_number(static_cast<double>(created));
        endc.obj["model"] = JsonValue::make_string(cfg_.model_id);
        JsonValue choices = JsonValue::make_array();
        JsonValue ch = JsonValue::make_object();
        ch.obj["index"] = JsonValue::make_number(0);
        ch.obj["text"] = JsonValue::make_string("");
        ch.obj["finish_reason"] = JsonValue::make_string(finish_reason);
        choices.arr.push_back(std::move(ch));
        endc.obj["choices"] = std::move(choices);
        send_http_chunk(fd, "data: " + json_dump(endc) + "\n\n");
        if (sc.include_usage) {
            JsonValue uchunk = JsonValue::make_object();
            uchunk.obj["id"] = JsonValue::make_string(req_id);
            uchunk.obj["object"] = JsonValue::make_string("text_completion");
            uchunk.obj["created"] = JsonValue::make_number(static_cast<double>(created));
            uchunk.obj["model"] = JsonValue::make_string(cfg_.model_id);
            uchunk.obj["choices"] = JsonValue::make_array();
            JsonValue usage = JsonValue::make_object();
            usage.obj["prompt_tokens"] = JsonValue::make_number(static_cast<double>(prompt_tokens.size()));
            usage.obj["completion_tokens"] = JsonValue::make_number(static_cast<double>(generated));
            usage.obj["total_tokens"] = JsonValue::make_number(static_cast<double>(prompt_tokens.size() + generated));
            uchunk.obj["usage"] = std::move(usage);
            send_http_chunk(fd, "data: " + json_dump(uchunk) + "\n\n");
        }
        send_http_chunk(fd, "data: [DONE]\n\n");
        send_http_chunk_end(fd);
        return;
    }

    // Non-streaming text completion
    std::string full_text;
    std::string finish_reason = "length";
    int generated = 0;
    JsonValue lp_tokens = JsonValue::make_array();
    JsonValue lp_token_logprobs = JsonValue::make_array();
    JsonValue lp_top_logprobs = JsonValue::make_array();

    for (int step = 0; step < max_gen; ++step) {
        bool forbid_eog = sc.ignore_eos || (step < sc.min_tokens);
        SampleOut s = sample_from_logits(logits, model_.vocab_size(), sc, rng, forbid_eog, tokenizer_, model_.greedy_argmax());
        if (!forbid_eog && tokenizer_.is_eog(s.token)) {
            finish_reason = "stop";
            break;
        }
        ++generated;
        std::string piece = tokenizer_.decode_token(s.token, true);
        full_text += piece;

        if (sc.logprobs_k > 0) {
            lp_tokens.arr.push_back(JsonValue::make_string(piece));
            lp_token_logprobs.arr.push_back(JsonValue::make_number(s.logprob));
            JsonValue top_map = JsonValue::make_object();
            for (const auto& p : s.top_logprobs) {
                top_map.obj[tokenizer_.decode_token(p.first, false)] = JsonValue::make_number(p.second);
            }
            lp_top_logprobs.arr.push_back(std::move(top_map));
        }

        bool hit_stop = false;
        for (const auto& sw : sc.stop) {
            auto idx = full_text.find(sw);
            if (idx != std::string::npos) {
                full_text.resize(idx);
                hit_stop = true;
                break;
            }
        }
        if (hit_stop) {
            finish_reason = "stop";
            break;
        }

        if (step + 1 < max_gen) {
            const bool forbid_next = sc.ignore_eos || (step + 1 < sc.min_tokens);
            logits = model_.decode_step(s.token, pos++, greedy_only,
                                        forbid_next ? tokenizer_.eos_id() : -1,
                                        forbid_next ? tokenizer_.eot_id() : -1);
            if (!logits) break;
        }
    }

    JsonValue resp = JsonValue::make_object();
    resp.obj["id"] = JsonValue::make_string(req_id);
    resp.obj["object"] = JsonValue::make_string("text_completion");
    resp.obj["created"] = JsonValue::make_number(static_cast<double>(created));
    resp.obj["model"] = JsonValue::make_string(cfg_.model_id);
    JsonValue choices = JsonValue::make_array();
    JsonValue ch = JsonValue::make_object();
    ch.obj["index"] = JsonValue::make_number(0);
    ch.obj["text"] = JsonValue::make_string(full_text);
    ch.obj["finish_reason"] = JsonValue::make_string(finish_reason);
    if (sc.logprobs_k > 0) {
        JsonValue lp = JsonValue::make_object();
        lp.obj["tokens"] = std::move(lp_tokens);
        lp.obj["token_logprobs"] = std::move(lp_token_logprobs);
        lp.obj["top_logprobs"] = std::move(lp_top_logprobs);
        ch.obj["logprobs"] = std::move(lp);
    }
    choices.arr.push_back(std::move(ch));
    resp.obj["choices"] = std::move(choices);

    JsonValue usage = JsonValue::make_object();
    usage.obj["prompt_tokens"] = JsonValue::make_number(static_cast<double>(prompt_tokens.size()));
    usage.obj["completion_tokens"] = JsonValue::make_number(static_cast<double>(generated));
    usage.obj["total_tokens"] = JsonValue::make_number(static_cast<double>(prompt_tokens.size() + generated));
    resp.obj["usage"] = std::move(usage);

    send_json_response(fd, 200, "OK", json_dump(resp), keep_alive);
}

} // namespace gemma
