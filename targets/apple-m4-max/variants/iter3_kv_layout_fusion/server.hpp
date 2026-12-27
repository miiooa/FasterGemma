#pragma once

#include "gemma3_model.hpp"
#include "metal_runtime.hpp"
#include "tokenizer.hpp"

#include <mutex>
#include <string>

namespace gemma {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "gemma-3-4b-it";
    bool profile = false;
};

class HttpServer {
public:
    HttpServer(Gemma3Model& model,
               Tokenizer& tokenizer,
               MetalRuntime& runtime,
               const ServerConfig& cfg);

    // Blocking listen loop; returns 0 on clean shutdown, non-zero on bind/listen failure.
    int run();

private:
    void handle_client(int client_fd);
    void handle_models(int fd, bool keep_alive);
    void handle_health(int fd, bool keep_alive);
    void handle_tokenize(int fd, const std::string& body, bool keep_alive);
    void handle_logits(int fd, const std::string& body, bool keep_alive);
    void handle_chat_completions(int fd, const std::string& body, bool keep_alive);
    void handle_completions(int fd, const std::string& body, bool keep_alive);

    Gemma3Model& model_;
    Tokenizer& tokenizer_;
    MetalRuntime& runtime_;
    ServerConfig cfg_;
    std::mutex inference_mu_;
};

} // namespace gemma
