"""Source-bound CPU float32 Llama cache transition and persistent prefix reuse.

Contract/derivation: relic/docs/working/full-research-priority/L8_BINDING_DERIVATION.md.
Native owner: transformers 4.57.3 modeling_llama (Apache-2.0). Tensor operations
retain that owner's order; this does not replace the existing fp64 backend.
No weights, caches or caller tensors may be externally mutated during use.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from dataclasses import dataclass
from types import MappingProxyType
import math
torch = _wb_import_optional('torch', extra='torch')
F = _wb_from_optional_one('torch.nn', 'functional', extra='torch')

class AdmissionRefusal(ValueError):
    pass

@dataclass(frozen=True)
class Config:
    layers: int
    width: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    max_length: int
    epsilon: float
    theta: float

    def __post_init__(self):
        sizes = (self.layers, self.width, self.heads, self.kv_heads, self.head_dim, self.intermediate, self.vocab, self.max_length)
        if any((type(n) is not int or n <= 0 for n in sizes)):
            raise AdmissionRefusal('positive integer sizes')
        if self.heads % self.kv_heads or self.heads * self.head_dim != self.width or self.head_dim % 2:
            raise AdmissionRefusal('head layout')
        if any((type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (self.epsilon, self.theta))):
            raise AdmissionRefusal('normalization/rotary constants')

    @classmethod
    def from_dict(cls, c):
        if c.get('model_type', 'llama') != 'llama' or c.get('hidden_act') != 'silu':
            raise AdmissionRefusal('architecture/activation')
        if not c.get('tie_word_embeddings'):
            raise AdmissionRefusal('tied readout required')
        if any((c.get(k) for k in ('attention_bias', 'mlp_bias', 'rope_scaling', 'rope_interleaved', 'sliding_window', 'attention_chunk_size', 'num_kv_shared_layers'))):
            raise AdmissionRefusal('unsupported architecture option')
        if c.get('attention_dropout', 0) != 0 or c.get('partial_rotary_factor', 1.0) != 1.0:
            raise AdmissionRefusal('dropout/partial rotary')
        if c.get('layer_types') not in (None, ['full_attention'] * c['num_hidden_layers']):
            raise AdmissionRefusal('layer types')
        out = cls(c['num_hidden_layers'], c['hidden_size'], c['num_attention_heads'], c['num_key_value_heads'], c.get('head_dim') or c['hidden_size'] // c['num_attention_heads'], c['intermediate_size'], c['vocab_size'], c['max_position_embeddings'], c['rms_norm_eps'], c['rope_theta'])
        return out

@dataclass(frozen=True)
class CacheState:
    identity: str
    length: int
    layers: tuple

def same_words(a, b):
    return a.dtype == b.dtype == torch.float32 and a.shape == b.shape and torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))

def rms(x, weight, epsilon):
    dtype = x.dtype
    z = x.to(torch.float32)
    variance = z.pow(2).mean(-1, keepdim=True)
    z = z * torch.rsqrt(variance + epsilon)
    return weight * z.to(dtype)

def rotate_half(x):
    n = x.shape[-1] // 2
    return torch.cat((-x[..., n:], x[..., :n]), dim=-1)

def repeat_kv(x, repeats):
    if repeats == 1:
        return x
    batch, heads, length, width = x.shape
    return x[:, :, None, :, :].expand(batch, heads, repeats, length, width).reshape(batch, heads * repeats, length, width)

class NativeLlama:
    """An admitted weight map, not a Hugging Face model or a patched forward."""

    def __init__(self, config, weights, identity):
        if type(config) is not Config or not isinstance(identity, str) or (not identity):
            raise AdmissionRefusal('config/identity')
        self.config, self.identity = (config, identity)
        c = config
        shapes = {'model.embed_tokens.weight': (c.vocab, c.width), 'model.norm.weight': (c.width,)}
        for layer in range(c.layers):
            p = f'model.layers.{layer}.'
            shapes.update({p + 'input_layernorm.weight': (c.width,), p + 'post_attention_layernorm.weight': (c.width,), p + 'self_attn.q_proj.weight': (c.width, c.width), p + 'self_attn.k_proj.weight': (c.kv_heads * c.head_dim, c.width), p + 'self_attn.v_proj.weight': (c.kv_heads * c.head_dim, c.width), p + 'self_attn.o_proj.weight': (c.width, c.width), p + 'mlp.gate_proj.weight': (c.intermediate, c.width), p + 'mlp.up_proj.weight': (c.intermediate, c.width), p + 'mlp.down_proj.weight': (c.width, c.intermediate)})
        extra = set(weights) - set(shapes)
        if extra == {'lm_head.weight'}:
            if not same_words(weights['lm_head.weight'], weights['model.embed_tokens.weight']):
                raise AdmissionRefusal('readout tie')
        elif extra:
            raise AdmissionRefusal('unexpected weights')
        if set(shapes) - set(weights):
            raise AdmissionRefusal('missing weights')
        for name, shape in shapes.items():
            t = weights[name]
            if type(t) not in (torch.Tensor, torch.nn.Parameter) or t.device.type != 'cpu' or t.dtype != torch.float32 or (tuple(t.shape) != shape) or (not t.is_contiguous()):
                raise AdmissionRefusal('weight contract: ' + name)
        self.weights = MappingProxyType({k: weights[k].detach() for k in shapes})
        self.inv_freq = 1.0 / c.theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.int64).to(dtype=torch.float32) / c.head_dim)

    def empty(self):
        return CacheState(self.identity, 0, ())

    def admit_state(self, state):
        c = self.config
        if type(state) is not CacheState or state.identity != self.identity:
            raise AdmissionRefusal('cache identity')
        if type(state.length) is not int or not 0 <= state.length <= c.max_length or type(state.layers) is not tuple:
            raise AdmissionRefusal('cache length/container')
        if state.length == 0:
            if state.layers:
                raise AdmissionRefusal('empty cache')
            return
        if len(state.layers) != c.layers:
            raise AdmissionRefusal('cache layer count')
        for pair in state.layers:
            if type(pair) is not tuple or len(pair) != 2:
                raise AdmissionRefusal('cache pair')
            for t in pair:
                if type(t) is not torch.Tensor or t.device.type != 'cpu' or t.dtype != torch.float32 or (tuple(t.shape) != (1, c.kv_heads, state.length, c.head_dim)) or (not t.is_contiguous()):
                    raise AdmissionRefusal('cache tensor')

    @torch.no_grad()
    def read_chunk(self, state, tokens):
        self.admit_state(state)
        c, w = (self.config, self.weights)
        if type(tokens) is not tuple or not tokens or any((type(i) is not int for i in tokens)):
            raise AdmissionRefusal('nonempty integer token tuple')
        if any((i < 0 or i >= c.vocab for i in tokens)):
            raise AdmissionRefusal('token range')
        if state.length + len(tokens) > c.max_length:
            raise AdmissionRefusal('context capacity')
        qlen = len(tokens)
        ids = torch.tensor([tokens], dtype=torch.int64)
        x = F.embedding(ids, w['model.embed_tokens.weight'])
        pos = torch.arange(state.length, state.length + qlen, dtype=torch.int64)
        freqs = (self.inv_freq[None, :, None].float().expand(1, -1, 1) @ pos[None, None, :].float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = ((emb.cos() * 1.0).unsqueeze(1), (emb.sin() * 1.0).unsqueeze(1))
        valid = torch.arange(state.length + qlen)[None, :] <= pos[:, None]
        mask = torch.where(valid, torch.tensor(0.0, dtype=torch.float32), torch.finfo(torch.float32).min)[None, None, :, :]
        out = []
        for layer in range(c.layers):
            p = f'model.layers.{layer}.'
            h = rms(x, w[p + 'input_layernorm.weight'], c.epsilon)
            q, k, v = (F.linear(h, w[p + 'self_attn.' + name + '_proj.weight']).view(1, qlen, -1, c.head_dim).transpose(1, 2) for name in ('q', 'k', 'v'))
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            oldk, oldv = state.layers[layer] if state.length else (torch.tensor([], dtype=torch.float32), torch.tensor([], dtype=torch.float32))
            k, v = (torch.cat((oldk, k), dim=-2), torch.cat((oldv, v), dim=-2))
            out.append((k, v))
            kr, vr = (repeat_kv(k, c.heads // c.kv_heads), repeat_kv(v, c.heads // c.kv_heads))
            a = torch.matmul(q, kr.transpose(2, 3)) * c.head_dim ** (-0.5)
            a = a + mask
            a = F.softmax(a, dim=-1, dtype=torch.float32).to(q.dtype)
            a = F.dropout(a, p=0.0, training=False)
            blend = torch.matmul(a, vr).transpose(1, 2).contiguous().reshape(1, qlen, -1).contiguous()
            x = x + F.linear(blend, w[p + 'self_attn.o_proj.weight'])
            h = rms(x, w[p + 'post_attention_layernorm.weight'], c.epsilon)
            hidden = F.silu(F.linear(h, w[p + 'mlp.gate_proj.weight'])) * F.linear(h, w[p + 'mlp.up_proj.weight'])
            x = x + F.linear(hidden, w[p + 'mlp.down_proj.weight'])
        hidden = rms(x, w['model.norm.weight'], c.epsilon)
        logits = F.linear(hidden[:, slice(0, None), :], w['model.embed_tokens.weight'])
        return (CacheState(self.identity, state.length + qlen, tuple(out)), logits)

    def step(self, state, token):
        return self.read_chunk(state, (token,))

class PrefixBank:
    """Exact history-prefix reuse; caller supplies a sound independent state fork."""

    def __init__(self, identity, initial, step, fork, max_nodes):
        if not isinstance(identity, str) or not identity or type(max_nodes) is not int or (max_nodes <= 0):
            raise AdmissionRefusal('prefix bank contract')
        self.identity, self.step, self.fork, self.max_nodes = (identity, step, fork, max_nodes)
        self.nodes = {(): (initial, None)}
        self.calls = 0

    def get(self, history, identity):
        if identity != self.identity:
            raise AdmissionRefusal('prefix source/protocol identity')
        if type(history) is not tuple or any((type(i) is not int for i in history)):
            raise AdmissionRefusal('prefix history type')
        prefix = ()
        for token in history:
            child = prefix + (token,)
            if child not in self.nodes:
                if len(self.nodes) - 1 >= self.max_nodes:
                    raise AdmissionRefusal('prefix resource limit: unresolved')
                state = self.fork(self.nodes[prefix][0])
                self.nodes[child] = self.step(state, token)
                self.calls += 1
            prefix = child
        return self.nodes[prefix]

def greedy_decision(logits, consumed, max_length, stopped=False):
    if stopped:
        return {'status': 'ALREADY_EOS', 'token': None}
    if type(consumed) is not int or type(max_length) is not int or consumed <= 0 or (consumed > max_length):
        raise AdmissionRefusal('greedy length')
    if consumed == max_length:
        return {'status': 'CONTEXT_EXHAUSTED', 'token': None}
    if type(logits) is not torch.Tensor or logits.dtype != torch.float32 or logits.device.type != 'cpu' or (logits.ndim != 3) or (logits.shape[0] != 1) or (logits.shape[1] < 1) or (logits.shape[2] < 1):
        raise AdmissionRefusal('greedy score shape')
    last = logits[0, -1]
    if not torch.isfinite(last).all().item():
        raise AdmissionRefusal('nonfinite greedy scores')
    token = int(torch.argmax(last).item())
    return {'status': 'EOS' if token == 0 else 'APPEND', 'token': token}
