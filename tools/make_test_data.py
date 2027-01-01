"""Writes tests/data: two tiny models with random weights, a tiny tokenizer, and what the reference says about them."""
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import Qwen3Config, Qwen3ForCausalLM

OUT = Path(__file__).parent.parent / "tests/data"
PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
TEXTS = [
    "", " ", "Hello world", "the train to Virar is late, isn't it?", "WE'LL see: don't, I'm, they've, you'd, he's", "a   b", "a  \n  b\r\n\r\n c ", "in 2027, 3.14!", "tabs\t\tand\u00a0spaces\u3000here",
    "\u092e\u0941\u0902\u092c\u0908 \u0915\u0940 \u0932\u094b\u0915\u0932", "caf\u00e9 cafe\u0301", "\u1112\u1161\u11ab\uae00", "\u4f60\u597d\uff0c\u4e16\u754c", "\U0001f600\U0001f468\u200d\U0001f469\u200d\U0001f467 ok", "q\u0323\u0307 q\u0307\u0323", "\u212b \u2126 \ufb01",
    "<|im_start|>user\nHi<|im_end|>\n", "a<|im_end|><|im_end|>b <|im_end", "x = [1, 2];  // ok\n\n\n", "'S 'ſ 'x ''s", "\u0967\u0968\u00bd\u2167", "....!!??\n", "   ", "\n", " \n ", "thethethe the the", "\u0000\u007f", "e\u0301\u0301", "\u0344 \u0958",
]


def model(name, tied, seed):
    torch.manual_seed(seed)
    c = Qwen3Config(vocab_size=320, hidden_size=24, intermediate_size=40, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64, rope_theta=10000.0, rms_norm_eps=1e-6, tie_word_embeddings=tied, attn_implementation="eager")
    m = Qwen3ForCausalLM(c).eval().float()
    with torch.no_grad():
        for p in m.parameters(): p.copy_(1 + 0.2 * torch.randn_like(p) if p.dim() == 1 else 0.3 * torch.randn_like(p))
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in m.state_dict().items() if not (tied and k == "lm_head.weight")}, d / "model.safetensors", metadata={"format": "pt"})
    keys = ["vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "max_position_embeddings", "rms_norm_eps", "hidden_act"]
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3", "rope_theta": 10000.0, "tie_word_embeddings": tied, "eos_token_id": 2, **{k: getattr(c, k) for k in keys}}, indent=1))
    ids = torch.randint(0, 320, (12,))
    with torch.no_grad(): logits = m(ids[None]).logits[0]
    return {"ids": ids.tolist(), "logits": [float(f"{v:.8g}") for v in logits.flatten().tolist()]}


def tokenizer():
    t = Tokenizer(models.BPE())
    t.normalizer = normalizers.NFC()
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(PATTERN), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(TEXTS * 3, trainers.BpeTrainer(vocab_size=310, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=SPECIAL, show_progress=False))
    t.save(str(OUT / "tiny/tokenizer.json"), pretty=False)
    return [{"text": s, "ids": (e := t.encode(s)).ids, "decoded": t.decode(e.ids, skip_special_tokens=False)} for s in TEXTS]


tiny, untied = model("tiny", True, 1), model("tiny-untied", False, 2)
for name, data in (("tiny", {**tiny, "tokens": tokenizer()}), ("tiny-untied", untied)): (OUT / name / "expected.json").write_text(json.dumps(data))
