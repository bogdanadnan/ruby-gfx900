// A token diagnostic for the random-weight text fixture. No V2 chat template.
#include "httplib.h"
#include <mutex>

static void serve_probe(Runner & runner, int port) {
    httplib::Server server;
    std::mutex lock;
    server.set_payload_max_length(8192);
    server.Get("/health", [](const auto &, auto & res) {
        res.set_content(R"({"status":"ok","model":"tiny-random/deepseek-v4.1-flash","backend":"cpu"})", "application/json");
    });
    server.Post("/probe", [&](const httplib::Request & req, httplib::Response & res) {
        std::unique_lock<std::mutex> guard(lock, std::try_to_lock);
        if (!guard) { res.status = 503; return; }
        try {
            const auto body = json::parse(req.body);
            const auto prompt = body.at("prompt").get<std::string>();
            const auto n = body.value("max_tokens", json(4));
            if (!n.is_number_integer() || n < 1 || n > 32 || prompt.empty())
                throw std::invalid_argument("expected nonempty prompt and 1..32 tokens");
            auto ids = runner.encode(json::array({{{"role","user"},{"content",prompt}}}), true);
            auto result = runner.generate(ids, n.get<int>());
            result["input_ids"] = ids;
            result["random_weights"] = true;
            res.set_content(result.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const json::exception &) { res.status = 400; }
          catch (const std::invalid_argument &) { res.status = 400; }
          catch (const std::exception & e) { std::cerr << e.what() << '\n'; res.status = 500; }
    });
    if (!server.listen("127.0.0.1", port)) throw std::runtime_error("probe listen failed");
}
