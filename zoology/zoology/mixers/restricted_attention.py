"""
Restricted MHA with learned positional selectors alpha_q, alpha_k, alpha_v.

Each selector is a binary vector over sequence positions with an exact Hamming
weight, produced from a learned score vector by a top-L selection:

    |alpha_k| = |alpha_v| = D          (D = number of kv pairs in the context)
    |alpha_q| = M = N - 2D             (N = sequence length)

Each selected key is paired with a selected value: by default the first
selected value after it (pairing="next"), or the value of the same rank
(pairing="rank", i-th key <-> i-th value). "next" learns much better: swapping
one wrong key position is a local move, while under rank pairing it shifts every
later rank. A query at a selected q-position attends only over the selected
key positions and reads the value paired with the chosen key. Positions outside
alpha_q output zero, so the residual stream passes through unchanged.

With partition=True (default), the three selectors are disjoint and cover the
sequence: alpha_k is chosen first, alpha_v from the remaining positions, and
alpha_q is the complement, which has weight N - 2D by construction.

For MQAR the target selectors are
    alpha_k = {0, 2, ..., 2D-2},  alpha_v = {1, 3, ..., 2D-1},  alpha_q = {2D, ..., N-1}.
One score vector covers every D: top-D of a score that decreases along even
positions always returns the first D even positions.

Selection is hard in the forward pass. Gradients use a straight-through
estimator with a sigmoid top-L surrogate. Unselected positions are included in
the computation with weight 0 rather than masked out, so they receive gradients
too ("would the loss drop if this position were selected?").

D must be known. Pass `num_kv_pairs` (and `num_passes`) at construction, or call
`set_num_kv_pairs(n)` before each forward pass. The Trainer calls it from the
batch's `slices` metadata.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange


def hamming_topk(s: torch.Tensor, L: int, tau: float = 1.0, surrogate: str = "sigmoid",
                 exclude: torch.Tensor = None) -> torch.Tensor:
    """Map scores s (..., N) to a {0,1} vector with exactly L ones (forward),
    with gradients from a sigmoid surrogate centred between the L-th and
    (L+1)-th largest scores (backward). Positions where `exclude` is 1 are never
    selected in the forward pass, but they still receive surrogate gradients."""
    N = s.shape[-1]
    s_sel = s.detach() if exclude is None else s.detach() - 1e6 * exclude.detach()
    hard = torch.zeros_like(s)
    if L > 0:
        hard.scatter_(-1, s_sel.topk(L, dim=-1).indices, 1.0)
    if L == 0 or L >= N:  # selection is forced; nothing to learn
        return hard + 0.0 * s
    if surrogate == "identity":  # plain STE: d alpha / d s = 1, never vanishes
        return hard + (s - s.detach())  # parenthesised: forward stays exactly {0,1}
    top = s_sel.topk(L + 1, dim=-1).values
    theta = 0.5 * (top[..., L - 1] + top[..., L])
    soft = torch.sigmoid((s - theta.unsqueeze(-1)) / tau)
    return hard + (soft - soft.detach())  # parenthesised: forward stays exactly {0,1}


class RestrictedMHA(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int = 1,
        max_seq_len: int = 2048,
        num_kv_pairs: int = None,
        num_passes: int = 1,
        tau: float = 1.0,
        surrogate: str = "sigmoid",
        pairing: str = "next",
        partition: bool = True,
        noise: float = 0.0,
        given_alphas: bool = False,
        score_init_std: float = 0.01,
        bias: bool = True,
        dropout: float = 0.0,
        layer_idx: int = None,
        **kwargs,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.layer_idx = layer_idx
        self.max_seq_len = max_seq_len
        self.tau = tau
        self.surrogate = surrogate
        assert pairing in ("next", "rank")
        self.pairing = pairing
        self.partition = partition
        self.noise = noise
        # given_alphas: use the true MQAR layout instead of learning it. No score
        # parameters, so the parameter count equals plain MHA's.
        self.given_alphas = given_alphas
        self.dropout_p = dropout
        self.n_kv = None if num_kv_pairs is None else num_kv_pairs * num_passes

        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model)

        # Learned positional scores; selectors are top-L of these. With
        # partition=True, alpha_q is the complement of alpha_k + alpha_v (weight
        # N - 2D automatically), so it needs no scores of its own.
        if not given_alphas:
            if not partition:
                self.s_q = nn.Parameter(score_init_std * torch.randn(max_seq_len))
            self.s_k = nn.Parameter(score_init_std * torch.randn(max_seq_len))
            self.s_v = nn.Parameter(score_init_std * torch.randn(max_seq_len))

    def set_num_kv_pairs(self, n: int):
        """Total kv pairs in the context (num_kv_pairs * num_passes)."""
        self.n_kv = int(n)

    def selectors(self, N: int):
        D = self.n_kv
        assert D is not None, "RestrictedMHA: number of kv pairs unknown; call set_num_kv_pairs()"
        M = N - 2 * D
        assert M >= 0 and N <= self.max_seq_len, f"bad sizes: N={N}, D={D}, max={self.max_seq_len}"
        if self.given_alphas:
            pos = torch.arange(N, device=self.Wqkv.weight.device)
            a_k = ((pos < 2 * D) & (pos % 2 == 0)).float()
            a_v = ((pos < 2 * D) & (pos % 2 == 1)).float()
            return 1.0 - a_k - a_v, a_k, a_v
        def scores(p):
            p = p[:N]
            if self.training and self.noise > 0:  # Gumbel perturbation = exploration
                u = torch.rand_like(p).clamp_(1e-9, 1 - 1e-9)
                p = p - self.noise * torch.log(-torch.log(u))
            return p

        a_k = hamming_topk(scores(self.s_k), D, self.tau, self.surrogate)
        if self.partition:
            # k, v, q are disjoint and together cover all N positions.
            a_v = hamming_topk(scores(self.s_v), D, self.tau, self.surrogate, exclude=a_k)
            a_q = 1.0 - a_k - a_v
        else:
            a_v = hamming_topk(scores(self.s_v), D, self.tau, self.surrogate)
            a_q = hamming_topk(scores(self.s_q), M, self.tau, self.surrogate)
        return a_q, a_k, a_v

    def forward(self, x: torch.Tensor):
        B, N, _ = x.shape
        a_q, a_k, a_v = self.selectors(N)
        hk, hv = (a_k.detach() > 0.5).float(), (a_v.detach() > 0.5).float()

        qkv = rearrange(self.Wqkv(x), "b n (three h d) -> three b n h d", three=3, h=self.num_heads)
        q, k, v = qkv.unbind(0)

        pos = torch.arange(N, device=x.device)
        if self.pairing == "rank":
            # i-th selected key <-> i-th selected value. An unselected position gets
            # the rank it would have if inserted (weight-0 candidate for that slot).
            rank_k = torch.cumsum(hk, 0) + (1 - hk)
            rank_v = torch.cumsum(hv, 0) + (1 - hv)
            match = rank_k[:, None] == rank_v[None, :]                   # (N_key, N_val)
        else:  # "next": key j <-> first selected value strictly after j
            idx = torch.where(hv > 0, pos, torch.full_like(pos, N))
            nxt_incl = torch.flip(torch.cummin(torch.flip(idx, [0]), 0).values, [0])
            nxt = torch.cat([nxt_incl[1:], nxt_incl.new_full((1,), N)])  # (N,)
            # candidates: every position in (j, next selected value]; only the
            # selected one contributes in the forward pass.
            match = (pos[None, :] > pos[:, None]) & (pos[None, :] <= nxt[:, None])
        P = match.to(v.dtype) * a_v[None, :]                             # forward: only selected values
        v_paired = torch.einsum("jl,blhd->bjhd", P, v)                   # value paired with key j

        sel_match = match & (hv[None, :] > 0)
        has_partner = sel_match.any(-1)                                  # (N,)
        partner_pos = (sel_match.to(torch.long) * pos[None, :]).amax(-1)  # (N,)

        # Causal: key j and its paired value must both be at or before t.
        t = pos[:, None]
        struct = (pos[None, :] <= t) & (partner_pos[None, :] <= t) & has_partner[None, :]  # (N_q, N_key)

        scores = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(self.head_dim)
        logits = scores.masked_fill(~struct, -1e4)
        # Stabilise using the max over currently selected keys only.
        m = logits.masked_fill(hk[None, None, None, :] == 0, -1e4).amax(-1, keepdim=True)
        e = torch.exp((logits - m).clamp(max=20.0)) * struct
        num = e * a_k                                                    # weighted softmax over keys
        attn = num / (num.sum(-1, keepdim=True) + 1e-9)                  # rows with no keys -> 0
        attn = F.dropout(attn, self.dropout_p if self.training else 0.0)

        out = torch.einsum("bhts,bshd->bthd", attn, v_paired)
        out = out * a_q[None, :, None, None]                             # only q-positions write
        return self.out_proj(rearrange(out, "b n h d -> b n (h d)"))

    @torch.no_grad()
    def selected_positions(self, N: int):
        """For inspection: positions picked by each selector."""
        a_q, a_k, a_v = self.selectors(N)
        f = lambda a: (a > 0.5).nonzero().flatten().tolist()
        return {"q": f(a_q), "k": f(a_k), "v": f(a_v)}

    def state_size(self, batch_size: int = 1, sequence_length: int = 2048):
        return 2 * self.d_model * sequence_length
