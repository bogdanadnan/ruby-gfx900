// sdk-anthropic.mjs PORT: the Anthropic JS SDK (the one pi ships) against g9-server's /v1/messages, with the server as
// its base URL: a plain message, a streamed one (the SDK's own event accumulation), and a streamed tool round trip.
// G9_TEST_ANTHROPIC: path of the SDK's index.mjs.
const { default: Anthropic } = await import(process.env.G9_TEST_ANTHROPIC);
const client = new Anthropic({ baseURL: `http://127.0.0.1:${process.argv[2]}`, apiKey: "x", timeout: 600000, maxRetries: 0 });
const say = (ok, name, detail) => console.log(`${ok ? "PASS" : "FAIL"} D.sdk-anthropic.${name} ${String(detail).replace(/\n/g, "\\n").slice(0, 140)}`);
const base = { model: "m", max_tokens: 512, temperature: 0, thinking: { type: "disabled" } };
const text = (m) => m.content.filter((b) => b.type === "text").map((b) => b.text).join("");
try {
  const a = await client.messages.create({ ...base, messages: [{ role: "user", content: "What is the capital of France? One word." }] });
  say(a.stop_reason === "end_turn" && text(a).trim() !== "", "create", `${a.stop_reason}: ${text(a)}`);
  const s = client.messages.stream({ ...base, messages: [{ role: "user", content: "What is the capital of France? One word." }] });
  const b = await s.finalMessage();
  say(text(b) === text(a) && b.stop_reason === a.stop_reason && b.usage.output_tokens === a.usage.output_tokens, "stream-equal", text(b));
  const tools = [{ name: "get_weather", description: "Current weather for a city",
    input_schema: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } }];
  const q = [{ role: "user", content: "What is the weather in Paris right now? Use the get_weather tool." }];
  const t = await client.messages.stream({ ...base, tools, messages: q }).finalMessage();
  const tu = t.content.find((x) => x.type === "tool_use");
  say(t.stop_reason === "tool_use" && tu && tu.name === "get_weather" && /paris/i.test(tu.input.city ?? ""), "stream-tool-use", JSON.stringify(tu));
  if (tu) {
    const r = await client.messages.create({ ...base, tools, messages: [...q, { role: "assistant", content: t.content },
      { role: "user", content: [{ type: "tool_result", tool_use_id: tu.id, content: '{"city": "Paris", "temp_c": 18, "sky": "cloudy"}' }] }] });
    say(r.stop_reason === "end_turn" && /18/.test(text(r)), "tool-round-trip", text(r));
  }
  const n = await client.messages.countTokens({ model: "m", messages: q, tools });
  say(n.input_tokens > 0, "count-tokens", n.input_tokens);
} catch (e) { say(false, "error", e.message ?? e); }
try {
  await client.messages.create({ model: "m", max_tokens: 5, messages: [{ role: "robot", content: "x" }] });
  say(false, "error-type", "no error");
} catch (e) { say(e.status === 400 && e.error?.error?.type === "invalid_request_error", "error-type", `${e.status} ${e.error?.error?.type}`); }
