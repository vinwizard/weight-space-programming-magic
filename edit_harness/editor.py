"""The editor model, chosen by the config's "editor" setting; every backend speaks the same text protocol (a user
message in, the reply text out, the conversation kept until new_thread()):
  {"backend": "claude-cli", "model": "opus", "effort": "max"}
      Claude Code's `claude -p` on its own login (the Claude Code plan), every tool off, like the paper's `codex exec`
  {"backend": "openai", "base_url": "http://localhost:11434/v1", "model": "qwen3:32b", "api_key_env": null}
      any OpenAI-compatible chat endpoint: Ollama, LM Studio, vLLM, llama.cpp, or a paid API with "api_key_env"
  {"backend": "anthropic", "model": "claude-opus-5-5", "effort": "max", "api_key_env": "ANTHROPIC_API_KEY"}
      the Claude API (paid; pip install anthropic)
Optional: "params" (extra request fields for openai / anthropic), "timeout_s", "unload" (Ollama: true frees the editor's
memory for each forward pass, and the forward models' memory after it)."""
import json
import os
import subprocess
import time
import urllib.request

SYSTEM = "Answer the user's request."   # exp 8's whole system prompt (exp8_math/runs/p50c/instructions.md)


def make(cfg, cwd):
    return {"claude-cli": ClaudeCLI, "openai": OpenAIChat, "anthropic": AnthropicAPI}[cfg["backend"]](cfg, cwd)


class ClaudeCLI:
    """--safe-mode drops CLAUDE.md, skills, plugins, hooks and MCP servers but keeps the plan login (--bare would bill
    ANTHROPIC_API_KEY instead); --tools "" leaves no tool, so the harness is the only way to act. It runs in an empty
    folder and resumes its session turn by turn."""

    def __init__(self, cfg, cwd):
        if os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is set, so claude -p would bill the API instead of the Claude Code plan: "
                             "unset it, or use the anthropic backend on purpose")
        self.cfg, self.cwd, self.session, self.usage, self.served = cfg, cwd, None, None, None

    def new_thread(self):
        self.session = None

    def reply(self, text):
        cmd = ["claude", "-p", "--safe-mode", "--tools", "", "--disable-slash-commands", "--strict-mcp-config",
               "--system-prompt", SYSTEM, "--output-format", "json", "--model", self.cfg.get("model", "opus")]
        cmd += ["--effort", self.cfg["effort"]] if self.cfg.get("effort") else []
        cmd += ["--resume", self.session] if self.session else []
        p = subprocess.run(cmd, input=text, capture_output=True, text=True, cwd=self.cwd,
                           timeout=self.cfg.get("timeout_s", 7200))
        try:
            out = json.loads(p.stdout)
        except ValueError:
            raise RuntimeError(f"claude -p exit {p.returncode}: {p.stderr[-2000:] or p.stdout[-2000:]}") from None
        if out.get("is_error"):
            raise RuntimeError(f"claude -p: {out.get('result')}")
        self.session, self.usage, self.served = out["session_id"], out.get("usage"), sorted(out.get("modelUsage") or {})
        return out["result"]


def tool(name, arg, what):
    return {"type": "function", "function": {"name": name, "description": what, "parameters": {
        "type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]}}}


ARG = {"python": "code", "forward": "request"}
TOOLS = [tool("python", ARG["python"], "Same as a ```python block: run this code in the persistent kernel."),
         tool("forward", ARG["forward"], "Same as a ```forward block: run this JSON request with the forward-pass tool.")]


def as_block(call):
    """a native tool call as the text block the driver reads"""
    name, args = call["function"]["name"], call["function"].get("arguments") or ""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            pass   # malformed: passed on as it is, so the editor is told what is wrong with it
    body = args.get(ARG.get(name), args) if isinstance(args, dict) else args
    return f"```{name}\n{body if isinstance(body, str) else json.dumps(body)}\n```"


def unload(cfg):
    """make Ollama drop the editor model from memory and wait until it has (the next reply loads it again)"""
    api, name = cfg["base_url"].rstrip("/").removesuffix("/v1") + "/api/", cfg["model"].removesuffix(":latest")
    body = json.dumps({"model": cfg["model"], "keep_alive": 0}).encode()
    req = urllib.request.Request(api + "generate", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        r.read()
    for _ in range(60):
        with urllib.request.urlopen(api + "ps", timeout=120) as r:
            if name not in [m["name"].removesuffix(":latest") for m in json.load(r)["models"]]:
                return
        time.sleep(1)
    raise RuntimeError(f"Ollama still has {cfg['model']} in memory a minute after it was told to unload it")


class OpenAIChat:
    """python and forward are also declared as tools: Ollama deletes a block written in the model's native tool-call format
    unless the request has tools. A tool call becomes a text block here, also in the conversation sent back."""

    def __init__(self, cfg, cwd):
        self.cfg, self.usage, self.served = cfg, None, None
        self.new_thread()

    def new_thread(self):
        self.messages = [{"role": "system", "content": SYSTEM}]

    def reply(self, text):
        msgs = self.messages + [{"role": "user", "content": text}]
        head = {"Content-Type": "application/json"}
        if self.cfg.get("api_key_env"):
            head["Authorization"] = "Bearer " + os.environ[self.cfg["api_key_env"]]
        body = json.dumps({"model": self.cfg["model"], "messages": msgs, "tools": TOOLS,
                           **self.cfg.get("params", {})}).encode()
        req = urllib.request.Request(self.cfg["base_url"].rstrip("/") + "/chat/completions", body, head)
        with urllib.request.urlopen(req, timeout=self.cfg.get("timeout_s", 7200)) as r:
            out = json.load(r)
        m = out["choices"][0]["message"]
        answer = "\n\n".join(filter(None, [m.get("content"), *map(as_block, m.get("tool_calls") or [])]))
        self.messages, self.usage = msgs + [{"role": "assistant", "content": answer}], out.get("usage")
        self.served = out.get("model")
        return answer


class AnthropicAPI:
    """adaptive thinking; the assistant content (thinking blocks included) goes back unchanged on the next turn. No
    server-side model fallback, so every turn of a run comes from the configured model."""

    def __init__(self, cfg, cwd):
        import anthropic
        self.client = anthropic.Anthropic(api_key=os.environ[cfg.get("api_key_env", "ANTHROPIC_API_KEY")])
        self.cfg, self.usage, self.served = cfg, None, None
        self.new_thread()

    def new_thread(self):
        self.messages = []

    def reply(self, text):
        msgs = self.messages + [{"role": "user", "content": text}]
        params = {"thinking": {"type": "adaptive"}, **({"output_config": {"effort": self.cfg["effort"]}}
                                                        if self.cfg.get("effort") else {}), **self.cfg.get("params", {})}
        with self.client.messages.stream(model=self.cfg["model"], max_tokens=self.cfg.get("max_tokens", 64000),
                                         system=SYSTEM, messages=msgs, **params) as stream:
            m = stream.get_final_message()
        if m.stop_reason == "refusal":
            raise RuntimeError(f"the model refused: {m.stop_details}")
        self.messages, self.usage = msgs + [{"role": "assistant", "content": m.content}], m.usage.model_dump()
        self.served = m.model
        return "".join(b.text for b in m.content if b.type == "text")
