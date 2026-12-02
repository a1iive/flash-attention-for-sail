"""PPU QSA forward, backed by the T-HEAD FA3 sparse kernels."""

import torch

from . import _qsa_C  # noqa: F401

QSA_API_VERSION = 2
_forward = torch.ops.rtp_ppu_qsa.fwd


def flash_attn_with_kvcache(
    *, q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q,
    max_seqlen_q, softmax_scale, causal, pack_gqa, num_splits, qsa_allow_aiu,
    selected_counts=None,
):
    if max_seqlen_q < 1 or not causal or not pack_gqa or qsa_allow_aiu:
        raise ValueError("Expected causal, packed GQA with scattered QSA slots")
    return _forward(q, k_cache, v_cache, page_table, cache_seqlens,
                    cu_seqlens_q, softmax_scale, num_splits, max_seqlen_q,
                    selected_counts)
