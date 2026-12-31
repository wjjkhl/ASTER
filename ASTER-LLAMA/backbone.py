from typing import NamedTuple

import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

from prepare import dataset, weights

PROMPT = "{passage}\nQuestion: {question}?\nAnswer:"
ROPE = dict(rope_type="llama3", rope_theta=500000., factor=8.,
            low_freq_factor=1., high_freq_factor=4., original_max_position_embeddings=8192)


class Example(NamedTuple):
    ids: torch.Tensor
    answer: bool


def batches(rows, size=None, rng=None):
    rows = sorted(rows, key=lambda row: len(row.ids))
    groups = []
    if size is None:
        group = []
        for row in rows:
            n = len(row.ids)
            if not group or len(group) == 48 or (len(group) + 1) * n > 6000 or n > 1.12 * len(group[0].ids):
                group = []
                groups.append(group)
            group.append(row)
        return groups

    span = 8 * size
    for i in range(0, len(rows), span):
        bucket = rows[i:i + span]
        if rng is not None:
            rng.shuffle(bucket)
        groups.extend(bucket[j:j + size] for j in range(0, len(bucket), size))
    if rng is not None:
        rng.shuffle(groups)
    return groups


def collate(group, device):
    ids = pad_sequence([row.ids for row in group], batch_first=True)
    last = torch.tensor([len(row.ids) - 1 for row in group], device=device)
    return ids.to(device), last


class Decoder:
    depth, dim = 32, 4096

    def __init__(self, root, device, model_dir=None):
        self.folder = weights(root, model_dir)
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(self.folder, local_files_only=True)
        tokens = self.tokenizer([" no", " yes"], add_special_tokens=False)["input_ids"]
        if self.tokenizer.bos_token_id != 128000 or tokens != [[912], [10035]]:
            raise ValueError("Expected Llama 3.1 BOS and single-token ' no' and ' yes' answers")
        self.answers = torch.tensor(tokens, device=device).flatten()
        self.protocol = dict(prompt=PROMPT, readout="two_token_argmax", no_yes_token_ids=self.answers.tolist())
        self.suffix, = self.tokenizer.encode(":", add_special_tokens=False)

        cfg = LlamaConfig.from_pretrained(self.folder, local_files_only=True)
        shape = (cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size,
                 cfg.num_attention_heads, cfg.num_key_value_heads)
        if shape != (self.depth, self.dim, 128256, 32, 8):
            raise ValueError("Expected the Llama 3.1-8B backbone")
        cfg.rope_parameters = ROPE.copy()
        cfg.use_cache = False
        self.model = LlamaForCausalLM.from_pretrained(
            self.folder, config=cfg, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).requires_grad_(False).eval()
        self.decoder = self.model.model
        self.initial_cog = self.decoder.embed_tokens.weight[self.suffix]

    def dataset(self, root, split):
        rows = pq.read_table(dataset(root, split), columns=["passage", "question", "answer"]).to_pylist()
        if not rows:
            raise ValueError(f"Empty BoolQ split {split}")
        prompts = []
        for i, row in enumerate(rows):
            valid = all(isinstance(row[k], str) and row[k].strip() for k in ("passage", "question"))
            if not valid or not isinstance(row["answer"], bool):
                raise ValueError(f"Malformed BoolQ record {i}")
            prompts.append(PROMPT.format(passage=row["passage"], question=row["question"]))
        tokens = self.tokenizer(prompts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        if any(not ids or ids[-1] != self.suffix for ids in tokens):
            raise ValueError("Expected a common final answer token")
        bos = self.tokenizer.bos_token_id
        return [Example(torch.tensor([bos, *ids]), row["answer"]) for row, ids in zip(rows, tokens, strict=True)]

    def embed(self, ids):
        h = self.decoder.embed_tokens(ids)
        positions = torch.arange(ids.size(1), device=ids.device)
        return h, self.decoder.rotary_emb(h, positions[None])

    def block(self, i, h, rope):
        return self.decoder.layers[i](h, position_embeddings=rope, is_causal=True)

    def _trace(self, ids):
        h, rope = self.embed(ids)
        for i, block in enumerate(self.decoder.layers):
            out = self.block(i, h, rope)
            yield block, h, out, rope
            h = out

    def cognitive_states(self, ids, last):
        rows = torch.arange(len(ids), device=ids.device)
        for _, before, after, _ in self._trace(ids):
            yield before[rows, last].float()
        yield after[rows, last].float()

    @torch.no_grad()
    def teacher(self, ids, last):
        padding = torch.arange(ids.size(1), device=ids.device) > last[:, None]
        return [(out, self.importance(block, h, rope, last, padding))
                for block, h, out, rope in self._trace(ids)]

    @staticmethod
    def importance(block, h, rope, last, padding):
        attn = block.self_attn
        x = block.input_layernorm(h)
        shape = (*x.shape[:2], -1, attn.head_dim)
        q, k = (proj(x).view(shape).transpose(1, 2) for proj in (attn.q_proj, attn.k_proj))
        q, k = apply_rotary_pos_emb(q, k, *rope)
        q = q[torch.arange(len(h), device=h.device), :, last].unsqueeze(2)
        k = repeat_kv(k, attn.num_key_value_groups)
        scores = (q @ k.transpose(-1, -2)).squeeze(2).float() * attn.scaling
        attention = scores.masked_fill(padding[:, None], -torch.inf).softmax(-1)
        return attention.mean(1).masked_fill(padding, -torch.inf).softmax(-1)

    def _readout(self, hidden):
        return self.model.lm_head(hidden).index_select(1, self.answers).float()

    def head(self, hidden):
        return self._readout(self.decoder.norm(hidden))

    def native(self, ids, last):
        hidden = self.decoder(ids).last_hidden_state
        return self._readout(hidden[torch.arange(len(ids), device=ids.device), last])
