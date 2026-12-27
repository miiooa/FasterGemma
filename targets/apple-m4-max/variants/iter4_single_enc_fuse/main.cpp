#include "gemma3_model.hpp"
#include "gguf.hpp"
#include "metal_runtime.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mach-o/dyld.h>
#include <string>
#include <vector>

namespace {

std::string executable_dir() {
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string buf(size, '\0');
    if (_NSGetExecutablePath(buf.data(), &size) == 0) {
        std::filesystem::path p(buf.c_str());
        return p.parent_path().string();
    }
    return ".";
}

std::string find_shader_path(const std::string& explicit_path) {
    if (!explicit_path.empty()) return explicit_path;
    std::vector<std::string> candidates = {
        executable_dir() + "/shaders/gemma3.metal",
        "shaders/gemma3.metal",
        "engine/baseline/shaders/gemma3.metal",
    };
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c)) return c;
    }
    return candidates[0];
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --model <path.gguf> [options]\n"
                 "Options:\n"
                 "  --model <path>       Path to Gemma 3 GGUF model (required)\n"
                 "  --host <ip>          Bind host (default: 127.0.0.1)\n"
                 "  --port <int>         Bind port (default: 8080)\n"
                 "  --ctx-size <int>     Max context length (default: 8192)\n"
                 "  --kv-quant <type>    KV cache precision: fp16 (default) or q8_0\n"
                 "  --shader <path>      Path to gemma3.metal shader\n"
                 "  --profile            Enable per-op Metal GPU profiling\n"
                 "  --help               Show this help\n",
                 prog);
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    std::string model_path;
    std::string shader_path;
    gemma::ServerConfig srv_cfg;
    int ctx_size = 8192;
    gemma::KVQuantType kv_quant = gemma::KVQuantType::FP16;
    if (const char* env_kv = std::getenv("GEMMA_KV_QUANT")) {
        std::string s(env_kv);
        if (s == "q8_0" || s == "q8" || s == "Q8_0" || s == "Q8" || s == "1") {
            kv_quant = gemma::KVQuantType::Q8_0;
        }
    }

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--model" || arg == "-m") {
            model_path = next_val("--model");
        } else if (arg == "--host") {
            srv_cfg.host = next_val("--host");
        } else if (arg == "--port" || arg == "-p") {
            srv_cfg.port = std::atoi(next_val("--port").c_str());
        } else if (arg == "--ctx-size" || arg == "-c") {
            ctx_size = std::atoi(next_val("--ctx-size").c_str());
        } else if (arg == "--kv-quant") {
            std::string v = next_val("--kv-quant");
            if (v == "fp16" || v == "f16" || v == "FP16") {
                kv_quant = gemma::KVQuantType::FP16;
            } else if (v == "q8_0" || v == "q8" || v == "Q8_0" || v == "Q8") {
                kv_quant = gemma::KVQuantType::Q8_0;
            } else {
                std::fprintf(stderr, "Unsupported --kv-quant value: %s (expected fp16 or q8_0)\n", v.c_str());
                return 1;
            }
        } else if (arg == "--shader") {
            shader_path = next_val("--shader");
        } else if (arg == "--profile") {
            srv_cfg.profile = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    srv_cfg.model_id = "google/" + std::filesystem::path(model_path).stem().string();

    std::string err;
    gemma::GGUFFile gguf;
    std::fprintf(stderr, "[Init] Loading GGUF: %s\n", model_path.c_str());
    if (!gguf.load(model_path, &err)) {
        std::fprintf(stderr, "[Error] GGUF load failed: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "[Init] GGUF v%u loaded: %zu tensors, %.2f GB\n",
                 gguf.version(), gguf.tensors().size(),
                 gguf.file_size() / (1024.0 * 1024.0 * 1024.0));

    gemma::Tokenizer tokenizer;
    if (!tokenizer.load(gguf, &err)) {
        std::fprintf(stderr, "[Error] Tokenizer load failed: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "[Init] Tokenizer loaded: vocab=%d, bos=%d, eos=%d, eot=%d\n",
                 tokenizer.vocab_size(), tokenizer.bos_id(), tokenizer.eos_id(), tokenizer.eot_id());

    gemma::MetalRuntime runtime;
    if (!runtime.init(srv_cfg.profile, &err)) {
        std::fprintf(stderr, "[Error] Metal init failed: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "[Init] Metal device: %s (maxWorkingSet=%.2f GB, maxBuf=%.2f GB)\n",
                 runtime.device_name().c_str(),
                 runtime.recommended_max_working_set_size() / (1024.0 * 1024.0 * 1024.0),
                 runtime.max_buffer_length() / (1024.0 * 1024.0 * 1024.0));

    std::string resolved_shader = find_shader_path(shader_path);
    std::fprintf(stderr, "[Init] Compiling Metal shaders: %s\n", resolved_shader.c_str());
    if (!runtime.compile_library_from_file(resolved_shader, &err)) {
        std::fprintf(stderr, "[Error] %s\n", err.c_str());
        return 1;
    }

    gemma::Gemma3Model model;
    if (!model.load(gguf, runtime, ctx_size, &err, kv_quant)) {
        std::fprintf(stderr, "[Error] Model load failed: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "[Init] Gemma 3 model ready (layers=%d, hidden=%d, heads=%d/%d, head_dim=%d, ctx=%d, kv=%s)\n",
                 model.config().n_layers, model.config().hidden_size,
                 model.config().n_heads, model.config().n_kv_heads,
                 model.config().head_dim, model.max_ctx(),
                 kv_quant == gemma::KVQuantType::Q8_0 ? "q8_0-headmajor" : "fp16-headmajor");

    gemma::HttpServer server(model, tokenizer, runtime, srv_cfg);
    return server.run();
}
