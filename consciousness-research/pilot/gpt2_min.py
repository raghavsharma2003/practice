"""Minimal GPT-2 with first-class intervention points ("pharmacology hooks").

Every intervention is a per-layer dict {layer_index: value}; missing layers are untouched.

  attn_temp   tau    attention logits are divided by tau (tau > 1 flattens attention = lower precision
                     on which context evidence is selected; tau < 1 sharpens)
  attn_scale  a      output of the attention sub-layer is multiplied by a  (weight of in-context evidence)
  mlp_scale   m      output of the MLP sub-layer is multiplied by m        (weight of parametric memory)
  mlp_gain    g      MLP neuron input gain: act(g * pre-activation)        (5-HT2A-like excitability gain)
  resid_noise s      Gaussian noise added to the residual stream after the block, with per-token L2 norm
                     s * ||resid||  (undirected "entropy" injection; control condition)
"""
import json
import math

import torch
import torch.nn.functional as F


class GPT2Min:
    def __init__(self, path, device="cpu"):
        sd = torch.load(f"{path}/model_safe.pt", map_location=device, weights_only=True)
        cfg = json.load(open(f"{path}/config.json"))
        self.sd = sd
        self.n_layer, self.n_head, self.d = cfg["n_layer"], cfg["n_head"], cfg["n_embd"]
        self.device = device

    def _ln(self, x, prefix):
        return F.layer_norm(x, (self.d,), self.sd[prefix + ".weight"], self.sd[prefix + ".bias"], 1e-5)

    @torch.no_grad()
    def forward(self, ids, iv=None, cache=False, gen=None):
        """ids: LongTensor [B, T]. Returns logits [B, T, V] and (optionally) a cache dict."""
        iv = iv or {}
        sd, H, d = self.sd, self.n_head, self.d
        B, T = ids.shape
        x = sd["wte.weight"][ids] + sd["wpe.weight"][:T]
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=ids.device))
        resid = [x] if cache else None
        attn_ent = [] if cache else None
        for l in range(self.n_layer):
            p = f"h.{l}."
            # ---- attention sub-layer
            h = self._ln(x, p + "ln_1")
            qkv = h @ sd[p + "attn.c_attn.weight"] + sd[p + "attn.c_attn.bias"]
            q, k, v = qkv.split(d, dim=-1)
            q = q.view(B, T, H, d // H).transpose(1, 2)
            k = k.view(B, T, H, d // H).transpose(1, 2)
            v = v.view(B, T, H, d // H).transpose(1, 2)
            att = (q @ k.transpose(-1, -2)) / math.sqrt(d // H)
            tau = iv.get("attn_temp", {}).get(l, 1.0)
            if tau != 1.0:
                att = att / tau
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            if cache:
                ent = -(att.clamp_min(1e-12).log() * att).sum(-1)  # [B, H, T]
                attn_ent.append(ent.mean(1))
            a = (att @ v).transpose(1, 2).reshape(B, T, d)
            a = a @ sd[p + "attn.c_proj.weight"] + sd[p + "attn.c_proj.bias"]
            x = x + a * iv.get("attn_scale", {}).get(l, 1.0)
            # ---- MLP sub-layer
            h = self._ln(x, p + "ln_2")
            pre = h @ sd[p + "mlp.c_fc.weight"] + sd[p + "mlp.c_fc.bias"]
            g = iv.get("mlp_gain", {}).get(l, 1.0)
            m = F.gelu(pre * g, approximate="tanh") @ sd[p + "mlp.c_proj.weight"] + sd[p + "mlp.c_proj.bias"]
            x = x + m * iv.get("mlp_scale", {}).get(l, 1.0)
            # ---- residual noise
            s = iv.get("resid_noise", {}).get(l, 0.0)
            if s:
                eps = torch.randn(x.shape, generator=gen, device=x.device)
                eps = eps / eps.norm(dim=-1, keepdim=True)
                x = x + s * x.norm(dim=-1, keepdim=True) * eps
            if cache:
                resid.append(x)
        logits = self._ln(x, "ln_f") @ sd["wte.weight"].T
        if cache:
            return logits, {"resid": torch.stack(resid, 0), "attn_ent": torch.stack(attn_ent, 0)}
        return logits


def layer_dict(layers, value):
    return {l: value for l in layers}
