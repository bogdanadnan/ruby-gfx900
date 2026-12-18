// One context, one request at a time. Bind only to the local machine.
#include "httplib.h"
#include <ctime>
#include <mutex>

static void serve(Runner & runner, int port) {
    httplib::Server server;
    std::mutex lock;
    const std::string name = "deepseek-coder-v2-lite-instruct";
    server.set_payload_max_length(131072);
    server.Get("/health", [](const auto &, auto & res) {
        res.set_content(R"({"status":"ok"})", "application/json");
    });
    server.Get("/v1/models", [&](const auto &, auto & res) {
        json model = {{"id", name}, {"object", "model"}, {"owned_by", "local"}};
        json body = {{"object", "list"}, {"data", json::array({model})}};
        res.set_content(body.dump(), "application/json");
    });
    server.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        auto error = [&](int status, std::string message) {
            res.status = status;
            json body = {{"error", {{"message", message}}}};
            res.set_content(body.dump(), "application/json");
        };
        try {
            auto body = json::parse(req.body);
            if (!body.is_object()) return error(400, "expected JSON object");
            for (auto & item : body.items()) {
                auto & k = item.key();
                if (k != "messages" && k != "model" && k != "stream" && k != "temperature" && k != "max_tokens")
                    return error(400, "unsupported field: " + k);
            }
            if (body.value("model", name) != name) return error(404, "unknown model");
            if (body.value("stream", false) || body.value("temperature", 0.0) != 0)
                return error(400, "only stream=false and temperature=0 supported");
            json limit = body.value("max_tokens", json(64));
            if (!limit.is_number_integer() || limit < 1 || limit > runner.capacity)
                return error(400, "invalid max_tokens");
            std::unique_lock<std::mutex> guard(lock, std::try_to_lock);
            if (!guard) return error(503, "runner busy");
            auto ids = runner.encode(body.at("messages"), false);
            auto result = runner.generate(ids, limit.get<int>());
            auto n = result.at("tokens").size();
            json message = {{"role","assistant"}, {"content",result.at("text")}};
            json choice = {{"index",0}, {"message",message}, {"finish_reason",result.at("finish_reason")}};
            static unsigned long seq = 0;
            json response = {{"id","chatcmpl-ruby-" + std::to_string(++seq)}, {"created",std::time(nullptr)},
                {"object","chat.completion"}, {"model",name}, {"choices",json::array({choice})},
                {"usage",{{"prompt_tokens",ids.size()}, {"completion_tokens",n}, {"total_tokens",ids.size()+n}}}};
            res.set_content(response.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const json::exception & e) { error(400, e.what()); }
          catch (const std::invalid_argument & e) { error(400, e.what()); }
          catch (const std::exception & e) { error(500, e.what()); }
    });
    if (!server.listen("127.0.0.1", port)) throw std::runtime_error("listen failed");
}
