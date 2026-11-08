"""Scripted executor client for offline tests."""

from egpc.executor.llm_client import Generation


class FakeClient:
    """complete(): replays (text, tokens, how) with how in {'stop','eos','length'}.
    chat(): replays (text, tokens). Records prompts, seeds and max_tokens."""

    def __init__(self, script=(), chat_script=()):
        self.script = list(script)
        self.chat_script = list(chat_script)
        self.prompts, self.seeds, self.max_tokens, self.chat_prompts = [], [], [], []

    async def complete(self, prompt, *, max_tokens, stop=None, seed=None, include_stop=True, **kw):
        self.prompts.append(prompt)
        self.seeds.append(seed)
        self.max_tokens.append(max_tokens)
        if not self.script:
            return Generation("", "", None, 0, 0, 0.0, error="script exhausted")
        text, tok, how = self.script.pop(0)
        finish, stop_reason = {"stop": ("stop", "\n\n"), "eos": ("stop", None),
                               "length": ("length", None)}[how]
        return Generation(text, "", finish, len(prompt), tok, 0.01, cached_tokens=len(prompt) // 2,
                          stop_reason=stop_reason)

    async def chat(self, messages, *, seed=None, enable_thinking=None, max_tokens=None, **kw):
        self.chat_prompts.append(messages[0]["content"])
        if not self.chat_script:
            return Generation("", "", None, 0, 0, 0.0, error="chat script exhausted")
        text, tok = self.chat_script.pop(0)
        return Generation(text, "", "stop", 100, tok, 0.01)
