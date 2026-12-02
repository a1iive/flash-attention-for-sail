# RTP-LLM PPU QSA wheel

This package exposes BF16 paged query-sparse attention forward for head dimension 256 as `torch.ops.rtp_ppu_qsa.fwd`. The wheel has its own Python module and operator namespace and can be installed alongside `flash_attn_3`.

Queries are packed with sequence boundaries in `cu_seqlens_q` and an upper bound on each sequence's query count in `max_seqlen_q`. Pass one logical context length in `cache_seqlens` per sequence and one sparse slot-table row in `page_table` per query. Use `selected_counts` to give the length of each row's compact prefix of valid physical slots. The kernel intersects that prefix with the causal bound, excluding trailing padding from softmax. Multi-query calls require `selected_counts`. The raw operator still defaults `max_seqlen_q` to 1, in which case callers can also use the single row's valid count as its effective `cache_seqlens` and omit `selected_counts`.

## Build

Use a Linux x86-64 PPU development image with PPU SDK 2.2, PyTorch 2.11 built for PPU, Python 3.12, a C++ compiler, setuptools, wheel, and Ninja.

```sh
PPU_SDK=/usr/local/PPU_SDK bash ppu_qsa/build-wheel.sh /path/to/dist
```

The fork is based on T-HEAD FlashAttention commit `93cfbd3ad93ce8ac99d64687f83262a746337750`. Git pins `csrc/actlize` at `26f785df6c3056d411a070cde6ce99981ba0de7a`. The script initializes that submodule if needed, stages the source in a temporary directory, applies the SDK 2.2 compatibility patch, and generates the isolated QSA entry point. The upstream build rules compile the required kernel sources for `ppu_10` and `ppu_15` in the same wheel. The build needs a compiler and SDK but no available accelerator.

## Update

Bring the intended T-HEAD revision into this branch, review the compatibility patch and regenerate the expected source checksum in `prepare-source.py`. Bump the package version in `standalone-build.patch` for any changed release. Build from a clean checkout and check QSA accuracy and coexistence with the standard FA3 wheel on 810E and M890P. Publish the verified wheel under a new name and pin its URL and SHA256 in the PPU dependencies of RTP-LLM.
