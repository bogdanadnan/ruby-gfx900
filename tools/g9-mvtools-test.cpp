// g9-mvtools-test: CPU only, no model weights, no GPU. Checks Text::mistral_parse (the Mistral v15 template's reply
// blocks, NemoChonk: an optional [THINK] .. [/THINK] reasoning block, the content, then [TOOL_CALLS]NAME[ARGS]{json}
// calls) on sample raw replies: reasoning / content / tool calls, and that streaming it byte by byte gives diffs that
// add up to the final message (common_chat_msg_diff throws when a later parse does not extend an earlier one).
#include "text.h"
#include "chat.h"
#include <cstdio>
#include <string>
#include <vector>

using g9::Text;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; printf("  FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); printf(__VA_ARGS__); printf("\n"); } } while (0)

static std::string norm(const std::string & j) {   // a JSON text, canonical ("<bad>" if not JSON)
    try { return common_json::parse(j).dump(); } catch (const std::exception &) { return "<bad>"; }
}

struct Want {
    std::string reasoning, content;
    std::vector<std::pair<std::string, std::string>> calls;   // name, args JSON (compared parsed); args "=raw:..." compares text
};

static void run(const char * name, const std::string & text, bool tools, const Want & w) {
    printf("[%s]\n", name);
    const common_chat_msg fin = Text::mistral_parse(text, tools, false);
    CHECK(fin.reasoning_content == w.reasoning, "reasoning '%s'", fin.reasoning_content.c_str());
    CHECK(fin.content == w.content, "content '%s'", fin.content.c_str());
    CHECK(fin.tool_calls.size() == w.calls.size(), "%zu calls", fin.tool_calls.size());
    for (size_t k = 0; k < fin.tool_calls.size() && k < w.calls.size(); ++k) {
        const auto & tc = fin.tool_calls[k];
        CHECK(tc.name == w.calls[k].first, "call %zu name '%s'", k, tc.name.c_str());
        const std::string & wa = w.calls[k].second;
        if (wa.rfind("=raw:", 0) == 0) CHECK(tc.arguments == wa.substr(5), "call %zu args '%s'", k, tc.arguments.c_str());
        else CHECK(norm(tc.arguments) == norm(wa), "call %zu args '%s' want %s", k, tc.arguments.c_str(), wa.c_str());
    }
    // stream it: every byte prefix (cuts control tokens too, as a stop-string hold-back can), then the final text
    common_chat_msg prev;
    std::string r, c;
    std::vector<std::string> nm, args;
    bool ok = true;
    for (size_t n = 1; n <= text.size() + 1 && ok; ++n) {
        const bool last = n == text.size() + 1;
        const common_chat_msg cur = Text::mistral_parse(last ? text : text.substr(0, n), tools, !last);
        try {
            for (auto & d : common_chat_msg_diff::compute_diffs(prev, cur)) {
                r += d.reasoning_content_delta;
                c += d.content_delta;
                if (d.tool_call_index != std::string::npos) {
                    if (d.tool_call_index >= nm.size()) { nm.resize(d.tool_call_index + 1); args.resize(d.tool_call_index + 1); }
                    if (!d.tool_call_delta.name.empty()) nm[d.tool_call_index] = d.tool_call_delta.name;
                    args[d.tool_call_index] += d.tool_call_delta.arguments;
                }
            }
        } catch (const std::exception & e) {
            CHECK(false, "stream diff at %zu bytes: %s", n, e.what());
            ok = false;
        }
        prev = cur;
    }
    if (!ok) return;
    CHECK(r == fin.reasoning_content, "streamed reasoning '%s'", r.c_str());
    CHECK(c == fin.content, "streamed content '%s'", c.c_str());
    CHECK(nm.size() == fin.tool_calls.size(), "streamed %zu calls", nm.size());
    for (size_t k = 0; k < nm.size() && k < fin.tool_calls.size(); ++k) {
        CHECK(nm[k] == fin.tool_calls[k].name, "streamed call %zu name '%s'", k, nm[k].c_str());
        CHECK(args[k] == fin.tool_calls[k].arguments, "streamed call %zu args '%s'", k, args[k].c_str());
    }
}

static const std::string TH = "[THINK]", ETH = "[/THINK]", TC = "[TOOL_CALLS]", AR = "[ARGS]";

int main() {
    run("think + text", TH + "Need to answer." + ETH + "\n\nThe capital of France is **Paris**.", true,
        {"Need to answer.", "\n\nThe capital of France is **Paris**.", {}});
    run("no think", "Paris.", true, {"", "Paris.", {}});
    run("think + call", TH + "Need the weather." + ETH + TC + "get_weather" + AR + R"({"city":"Paris","unit":"c"})", true,
        {"Need the weather.", "", {{"get_weather", R"({"city":"Paris","unit":"c"})"}}});
    run("text + call", "Checking both." + TC + "search" + AR + R"({"q":"a } b \" c","opts":{"n":3,"tags":["x","y"]}})", true,
        {"", "Checking both.", {{"search", R"({"q":"a } b \" c","opts":{"n":3,"tags":["x","y"]}})"}}});
    run("2 calls", TC + "a" + AR + R"({"x":1})" + TC + "b" + AR + R"({"y":2})", true,
        {"", "", {{"a", R"({"x":1})"}, {"b", R"({"y":2})"}}});
    run("think + text + call", TH + "hmm" + ETH + "on it" + TC + "f" + AR + R"({"a":[1,2]})", true,
        {"hmm", "on it", {{"f", R"({"a":[1,2]})"}}});
    run("tools off: block stays text", TH + "x" + ETH + TC + "f" + AR + R"({"a":1})", false,
        {"x", TC + "f" + AR + R"({"a":1})", {}});
    run("not JSON: block as text", TC + "f" + AR + "call f please", true, {"", TC + "f" + AR + "call f please", {}});
    run("cut off in the args", TH + "x" + ETH + TC + "f" + AR + R"({"text":"abc)", true,
        {"x", "", {{"f", "=raw:{\"text\":\"abc"}}});
    run("cut off thinking", TH + "still thinking", true, {"still thinking", "", {}});
    run("empty", "", true, {"", "", {}});
    printf(fails ? "g9-mvtools-test: %d FAILED\n" : "g9-mvtools-test: OK\n", fails);
    return fails ? 1 : 0;
}
