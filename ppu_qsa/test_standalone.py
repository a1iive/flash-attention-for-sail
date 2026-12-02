"""Run the installed standalone QSA wheel against a small FP32 reference."""

from itertools import accumulate
import unittest

import torch

from rtp_ppu_qsa import flash_attn_with_kvcache


class StandaloneQsaTest(unittest.TestCase):
    def test_ragged_queries_use_sequence_boundaries(self):
        query_lengths = (2, 1, 3)
        cache_lengths = (1, 3, 3)
        rows = sum(query_lengths)
        rng = torch.Generator().manual_seed(431)
        q = torch.randn((rows, 6, 256), generator=rng).bfloat16()
        k = torch.randn((16, 1, 1, 256), generator=rng).bfloat16()
        v = torch.randn((16, 1, 1, 256), generator=rng).bfloat16()
        slots = torch.tensor(
            [
                [1, 5, 2, 8],
                [3, 4, 2, 9],
                [4, 2, 12, -1],
                [5, 2, 7, 1],
                [8, 1, 6, 11],
                [9, 3, 7, 4],
            ],
            dtype=torch.int32,
        )
        expected = torch.zeros_like(q, dtype=torch.float32)
        row = 0
        for query_length, cache_length in zip(query_lengths, cache_lengths):
            for offset in range(query_length):
                visible = max(0, cache_length - query_length + offset + 1)
                selected = slots[row, :visible].long()
                if selected.numel():
                    keys, values = k[selected, 0, 0].float(), v[selected, 0, 0].float()
                    scores = (q[row].float() @ keys.T) * 0.0625
                    expected[row] = scores.softmax(dim=-1) @ values
                row += 1

        kwargs = dict(
            q=q.cuda(), k_cache=k.cuda(), v_cache=v.cuda(),
            page_table=slots.unsqueeze(1).cuda(),
            cache_seqlens=torch.tensor(cache_lengths, device="cuda", dtype=torch.int32),
            cu_seqlens_q=torch.tensor(
                [0, *accumulate(query_lengths)], device="cuda", dtype=torch.int32
            ),
            selected_counts=torch.tensor([4, 4, 3, 4, 4, 4], device="cuda", dtype=torch.int32),
            max_seqlen_q=max(query_lengths), softmax_scale=0.0625,
            causal=True, pack_gqa=True, qsa_allow_aiu=False,
        )
        for splits in (1, 2):
            with self.subTest(splits=splits):
                output = flash_attn_with_kvcache(**kwargs, num_splits=splits)
                torch.testing.assert_close(output.cpu().float(), expected, atol=0.02, rtol=0.02)

        with self.assertRaisesRegex(RuntimeError, "one KV length per sequence"):
            flash_attn_with_kvcache(
                **{**kwargs, "cache_seqlens": torch.zeros(rows, device="cuda", dtype=torch.int32)},
                num_splits=1,
            )
        with self.assertRaisesRegex(RuntimeError, "one valid slot count per query"):
            flash_attn_with_kvcache(**{**kwargs, "selected_counts": None}, num_splits=1)

    def test_saturated_selection_excludes_padding_from_softmax(self):
        counts = torch.tensor([2048, 2049, 2050, 2051], device="cuda", dtype=torch.int32)
        columns = torch.arange(2051, device="cuda", dtype=torch.int32)
        slots = torch.where(columns < counts[:, None], columns, -1).unsqueeze(1)
        q = torch.ones((4, 6, 256), device="cuda", dtype=torch.bfloat16)
        k = torch.full((2055, 1, 1, 256), -0.25, device="cuda", dtype=torch.bfloat16)
        kwargs = dict(
            q=q, k_cache=k, v_cache=torch.ones_like(k), page_table=slots,
            selected_counts=counts,
            cache_seqlens=torch.tensor([2055], device="cuda", dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, 4], device="cuda", dtype=torch.int32),
            max_seqlen_q=4, softmax_scale=0.0625,
            causal=True, pack_gqa=True, qsa_allow_aiu=False,
        )
        for splits in (0, 1, 2):
            with self.subTest(splits=splits):
                output = flash_attn_with_kvcache(**kwargs, num_splits=splits)
                torch.testing.assert_close(output, torch.ones_like(q), atol=0, rtol=0)

        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            output = flash_attn_with_kvcache(**kwargs, num_splits=1)
        graph.replay()
        torch.testing.assert_close(output, torch.ones_like(q), atol=0, rtol=0)
        counts[0] = 0
        slots[0].fill_(-1)
        graph.replay()
        expected = torch.ones_like(q)
        expected[0] = 0
        torch.testing.assert_close(output, expected, atol=0, rtol=0)

    def test_raw_single_query_call_keeps_its_default(self):
        q = torch.zeros((2, 6, 256), device="cuda", dtype=torch.bfloat16)
        k = torch.zeros((2, 1, 1, 256), device="cuda", dtype=torch.bfloat16)
        v = torch.ones_like(k)
        slots = torch.tensor([[[0]], [[1]]], device="cuda", dtype=torch.int32)
        lengths = torch.ones(2, device="cuda", dtype=torch.int32)
        cu = torch.arange(3, device="cuda", dtype=torch.int32)
        args = (q, k, v, slots, lengths, cu, 0.0625, 1)
        output = torch.ops.rtp_ppu_qsa.fwd(*args)
        torch.testing.assert_close(output, torch.ones_like(q), atol=0, rtol=0)
        torch.testing.assert_close(output, torch.ops.rtp_ppu_qsa.fwd(*args, 1), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
