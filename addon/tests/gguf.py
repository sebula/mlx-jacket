"""A real model from a GGUF file (Qwen3 in Q8_0, Gemma 3 in Q4_0) as the official mlx-lm's model, with its tokenizer"""
import heapq, re
import os
from mlx_lm import load as lm_load
import mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3, gemma3_text
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
NAMES = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"}
PARTS = {"attn_norm": "input_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
class Spm:  # Gemma's: the pair with the best score is joined first
    def __init__(s, toks, scores): s.toks, s.ids, s.scores = toks, {t: i for i, t in enumerate(toks)}, scores
    def encode(s, text):
        out = []
        for part in re.split(r"(<start_of_turn>|<end_of_turn>|<bos>)", text):
            if part in ("<start_of_turn>", "<end_of_turn>", "<bos>"): out.append(s.ids[part]); continue
            p = list(part.replace(" ", "\u2581"))
            while True:
                best = max(((s.scores[s.ids[a + b]], -i) for i, (a, b) in enumerate(zip(p, p[1:])) if a + b in s.ids), default=None)
                if best is None: break
                i = -best[1]; p[i:i + 2] = [p[i] + p[i + 1]]
            for t in p: out += [s.ids[t]] if t in s.ids else [s.ids[f"<0x{b:02X}>"] for b in t.encode()]
        return out
    def decode(s, ids):
        b = b""
        for i in ids: t = s.toks[i]; b += bytes([int(t[3:5], 16)]) if re.fullmatch("<0x..>", t) else t.replace("\u2581", " ").encode()
        return b.decode(errors="replace")
class Bpe:
    def __init__(s, toks, merges):
        s.t = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(toks)}, merges=[tuple(m.split(" ")) for m in merges])); s.toks = toks
        s.t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); s.t.decoder = decoders.ByteLevel(); s.t.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    def encode(s, text): return s.t.encode(text).ids
    def decode(s, ids): return s.t.decode(ids, skip_special_tokens=False)
def load(path):
    if os.path.isdir(path):  # a model folder, as mlx-lm has it
        m, tok = lm_load(path); return m, tok, lambda q: tok.apply_chat_template([dict(role="user", content=q)], add_generation_prompt=True, enable_thinking=False, tokenize=False), list(tok.eos_token_ids)
    w, d = mx.load(path, return_metadata=True); arch = d["general.architecture"]
    g = lambda k: (v.item() if isinstance(v := d[f"{arch}.{k}"], mx.array) else v)
    a = dict(model_type=arch, hidden_size=g("embedding_length"), num_hidden_layers=g("block_count"), intermediate_size=g("feed_forward_length"), num_attention_heads=g("attention.head_count"),
        num_key_value_heads=g("attention.head_count_kv"), head_dim=g("attention.key_length"), rms_norm_eps=g("attention.layer_norm_rms_epsilon"), max_position_embeddings=g("context_length"),
        vocab_size=len(d["tokenizer.ggml.tokens"]), rope_theta=g("rope.freq_base"), tie_word_embeddings="output.weight" not in w)
    parts = dict(PARTS)
    if arch == "gemma3":
        parts.update(post_attention_norm="post_attention_layernorm", ffn_norm="pre_feedforward_layernorm", post_ffw_norm="post_feedforward_layernorm")
        a.update(query_pre_attn_scalar=a["head_dim"], sliding_window=g("attention.sliding_window"), sliding_window_pattern=6, rope_local_base_freq=1e4)
        f = d.get("gemma3.rope.scaling.factor"); a["rope_scaling"] = {"type": "linear", "factor": f.item()} if f is not None else None
        kind, tok = gemma3_text, Spm(d["tokenizer.ggml.tokens"], d["tokenizer.ggml.scores"].tolist())
    else: parts["ffn_norm"] = "post_attention_layernorm"; kind, tok = qwen3, Bpe(d["tokenizer.ggml.tokens"], d["tokenizer.ggml.merges"])
    new = {}
    for k, v in w.items():
        q = k.split("."); end = q[-1]
        n = f"model.layers.{q[1]}.{parts[q[2]]}.{end}" if q[0] == "blk" else f"{NAMES[q[0]]}.{end}"
        if arch == "gemma3" and "norm" in n: v = v - 1
        new[n] = v
    m = kind.Model(kind.ModelArgs.from_dict(a)); bits = {k[:-7]: new[k[:-7] + ".weight"].shape[-1] * 32 // (new[k].shape[-1] * 32) for k in new if k.endswith(".scales")}
    new = m.sanitize(new); nn.quantize(m, class_predicate=lambda p, _: dict(group_size=32, bits=bits[p]) if p in bits else False)
    m.eval(); m.load_weights(list(new.items())); del w, new; mx.eval(m.parameters())
    chat = (lambda q: f"<bos><start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n") if arch == "gemma3" else (lambda q: f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return m, tok, chat, {tok.encode("<end_of_turn>" if arch == "gemma3" else "<|im_end|>")[0]}
