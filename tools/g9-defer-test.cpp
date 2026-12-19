// g9-defer-test model.gguf req1.json req2.json ...
// CPU only (the model file's vocabulary and template). Successive /v1/messages bodies of one Claude Code chat that loads
// tools with ToolSearch: each prompt must keep the one before it as its start, up to that one's generation prompt, so the
// server goes on from its kept state instead of reading the whole chat again. A call to a loaded tool must still parse.
#include "g9-api.h"
#include "text.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
using g9api::json;
int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: g9-defer-test model.gguf req1.json req2.json ...\n"); return 2; }
    g9::Text tx(argv[1]);
    int fails = 0;
    std::vector<int32_t> prev;
    for (int a = 2; a < argc; ++a) {
        json b; { std::ifstream f(argv[a]); b = json::parse(f); }
        if (b.contains("body")) b = json(b["body"]);
        const json o = g9api::anthropic_to_oai(b);
        common_chat_templates_inputs in;
        in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(o["messages"].dump()));
        in.tools = common_chat_tools_parse_oaicompat(common_json::parse(o["tools"].dump()));
        in.parallel_tool_calls = in.add_generation_prompt = in.use_jinja = in.enable_thinking = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        const auto t0 = std::chrono::steady_clock::now();
        const common_chat_params cp = g9api::apply_tools(tx.templates(), in, g9api::tools_not_listed(o));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const auto gen = tx.tokenize(cp.generation_prompt, false, true);
        const auto toks = tx.prompt_tokens(cp);
        const size_t L = std::mismatch(prev.begin(), prev.begin() + std::min(prev.size(), toks.size()), toks.begin()).first - prev.begin();
        const bool ok = prev.empty() || L + gen.size() + 2 >= prev.size();
        if (!ok) ++fails;
        printf("%s request %d: %zu tokens, %zu of the last %zu kept, %zu tools, rendered in %.1f ms\n", ok ? "PASS" : "FAIL", a - 1, toks.size(), L, prev.size(), in.tools.size(), ms);
        prev = toks;
        common_chat_parser_params pp(cp); pp.parser = cp.parser;
        for (auto & t : b["tools"]) if (t.value("defer_loading", false)) {
            const std::string n = t["name"];
            const auto m = common_chat_parse(common_chat_input("ok</think>\n\n<tool_call>\n<function=" + n + ">\n</function>\n</tool_call>"), false, pp);
            const bool c = m.tool_calls.size() == 1 && m.tool_calls[0].name == n && cp.grammar.find(n) != std::string::npos;
            if (!c) ++fails;
            printf("%s   call to %s parses, in the grammar\n", c ? "PASS" : "FAIL", n.c_str());
        }
    }
    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails != 0;
}
