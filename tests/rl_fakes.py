"""Tiny torch controller + tokenizer stand-ins for offline RL tests (no HF download)."""

import threading

import torch

from egpc.actions import ALL_ACTIONS
from egpc.rl.prompt import ACTION_LABELS, CKPT_LABELS


class FakeTokenizer:
    """Byte-level 'tokenizer': one token per character (ids 0..255), labels map to their single char."""

    pad_token_id = 0

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + "<assistant>"

    def encode(self, text, add_special_tokens=False):
        return [min(ord(c), 255) for c in text.lstrip()] if len(text.strip()) == 1 else [min(ord(c), 255) for c in text]


class TinyModel(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.nn.Parameter(torch.randn(256, 8, generator=g) * 0.5)
        self.out = torch.nn.Parameter(torch.randn(8, 256, generator=g) * 0.5)


class TinyController:
    """head_logits = mean char embedding -> linear -> option columns. Reference = frozen copy of the init."""

    def __init__(self, seed=0):
        self.tokenizer = FakeTokenizer()
        self.model = TinyModel(seed)
        self.ref = TinyModel(seed)
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.lock = threading.Lock()
        self.action_option_ids = [ord(ACTION_LABELS[a]) for a in ALL_ACTIONS]
        self.ckpt_option_ids = [ord(c) for c in CKPT_LABELS]
        self.calls = []

    def encode(self, text):
        return [min(ord(c), 255) for c in text]

    def head_logits(self, prompts, option_ids, *, grad=False, reference=False):
        self.calls.append((len(prompts), reference, grad))
        m = self.ref if reference else self.model
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            h = torch.stack([m.emb[torch.tensor(p[-64:])].mean(0) for p in prompts])
            return (h @ m.out)[:, option_ids].float()

    def save_adapter(self, path):
        pass
