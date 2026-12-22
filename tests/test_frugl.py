"""The text that promptjit reads and writes with a real frugl. The other tests use tests/fake_frugl.py in its place.

A tiny made-up Qwen3 with zeros for weights trains, is exported and answers in seconds without a GPU. Its tokenizer has more
than 65,535 tokens, as Qwen's has, so that `frugl encode` writes the 32-bit tokens that train.py reads. The CI job `frugl`
runs these tests with the latest release of frugl.
"""
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
import unittest

from promptjit.local import Local
from promptjit.train import Trainer, recipe

FRUGL = shutil.which("frugl")
VOCAB, CHANNELS, LAYERS, HEADS, KV_HEADS, HEAD, HIDDEN = 65540, 32, 2, 2, 1, 16, 64
SPECIAL = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
TEMPLATE = ("{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
            "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}")


def byte_chars():
    """The character that GPT-2's byte-level BPE writes for each byte."""
    shown = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    hidden = [b for b in range(256) if b not in shown]
    return {**{b: chr(b) for b in shown}, **{b: chr(256 + i) for i, b in enumerate(hidden)}}


def write_tiny_qwen(folder):
    """Writes config.json, tokenizer.json, tokenizer_config.json and model.safetensors of a tiny Qwen3."""
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump(dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", vocab_size=VOCAB, hidden_size=CHANNELS,
                       intermediate_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS,
                       head_dim=HEAD, max_position_embeddings=512, rms_norm_eps=1e-6, rope_theta=1000000, tie_word_embeddings=True,
                       hidden_act="silu", torch_dtype="bfloat16"), f)
    vocab = {c: b for b, c in byte_chars().items()}
    vocab.update({token: 256 + i for i, token in enumerate(SPECIAL)})
    vocab.update({f"x{i}": len(vocab) + i for i in range(VOCAB - len(vocab))})  # never made by a merge, there only for their count
    byte_level = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=True)
    with open(os.path.join(folder, "tokenizer.json"), "w") as f:
        json.dump(dict(version="1.0", normalizer=None, pre_tokenizer=byte_level, post_processor=byte_level, decoder=byte_level,
                       added_tokens=[dict(id=vocab[t], content=t, single_word=False, lstrip=False, rstrip=False, normalized=False,
                                          special=True) for t in SPECIAL],
                       model=dict(type="BPE", dropout=None, unk_token=None, byte_fallback=False, vocab=vocab, merges=[])), f)
    with open(os.path.join(folder, "tokenizer_config.json"), "w") as f:
        json.dump(dict(chat_template=TEMPLATE, eos_token="<|im_end|>", pad_token="<|endoftext|>"), f)
    shapes = {"model.embed_tokens.weight": [VOCAB, CHANNELS], "model.norm.weight": [CHANNELS]}
    for i in range(LAYERS):
        layer = f"model.layers.{i}."
        shapes.update({layer + name: shape for name, shape in (
            ("input_layernorm.weight", [CHANNELS]), ("post_attention_layernorm.weight", [CHANNELS]),
            ("self_attn.q_proj.weight", [HEADS * HEAD, CHANNELS]), ("self_attn.k_proj.weight", [KV_HEADS * HEAD, CHANNELS]),
            ("self_attn.v_proj.weight", [KV_HEADS * HEAD, CHANNELS]), ("self_attn.o_proj.weight", [CHANNELS, HEADS * HEAD]),
            ("self_attn.q_norm.weight", [HEAD]), ("self_attn.k_norm.weight", [HEAD]),
            ("mlp.gate_proj.weight", [HIDDEN, CHANNELS]), ("mlp.up_proj.weight", [HIDDEN, CHANNELS]),
            ("mlp.down_proj.weight", [CHANNELS, HIDDEN]))})
    header, parts, offset = {}, [], 0
    for name, shape in shapes.items():
        count = shape[0] * (shape[1] if len(shape) > 1 else 1)
        part = b"\x80\x3f" * count if name.endswith("norm.weight") else bytes(2 * count)  # bf16 ones for the norms, zeros for the rest
        header[name] = dict(dtype="BF16", shape=shape, data_offsets=[offset, offset + len(part)])
        parts.append(part)
        offset += len(part)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with open(os.path.join(folder, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + b"".join(parts))


@unittest.skipUnless(FRUGL, "frugl is not installed")
class RealFrugl(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.base = os.path.join(self.folder, "base")
        os.mkdir(self.base)
        write_tiny_qwen(self.base)

    def tearDown(self):
        shutil.rmtree(self.folder)

    def frugl(self, *args):
        done = subprocess.run([FRUGL, *args], cwd=self.folder, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done.stdout

    def test_the_recipe_fits_the_program_of_frugl_new(self):
        self.frugl("new", os.path.join(self.base, "config.json"), "--lora", "16", "--chat", "--batch", "4", "--context", "32", "-o", "new.frugl")
        with open(os.path.join(self.folder, "new.frugl")) as f, open(os.path.join(self.folder, "train.frugl"), "w") as out:
            out.write(recipe(f.read(), 10))
        self.assertIn("ok: train", self.frugl("check", "train.frugl"))

    def test_a_model_trains_and_answers(self):
        chats = [[dict(role="system", content="Sort the message."), dict(role="user", content=f"message {i}"),
                  dict(role="assistant", content="odd" if i % 2 else "even")] for i in range(40)]
        reports = []
        trainer = Trainer(FRUGL, self.base, [], self.folder, [])
        made = trainer.train(chats, "sorting", lambda **report: reports.append(report))
        self.assertEqual(made["examples"], 40)  # frugl encode counted the tokens of each
        progress = reports[1:]  # read from the lines that frugl train printed
        self.assertTrue(progress and all(r["loss"] > 0 for r in progress), reports)
        self.assertEqual(progress[-1]["step"], reports[0]["steps"])

        local = Local(FRUGL, made["folder"], [], self.folder, 60, [])
        local.start()
        try:
            end = time.time() + 60
            while local.port is None:  # frugl serve said where it listens
                self.assertLess(time.time(), end, local.last_line)
                time.sleep(0.05)
            answer, _, usage = local.ask(dict(messages=chats[0][:2], max_tokens=4))
            self.assertIsInstance(answer, str)
            self.assertEqual(usage["completion_tokens"], 4)
        finally:
            local.stop()


if __name__ == "__main__":
    unittest.main()
