"""Build the QSA-only host entry point from the validated T-HEAD source."""

from hashlib import sha256
from pathlib import Path
import sys

SOURCE_SHA = "611a383d8c71ea7b2ba7c3ea9b2dcde0b97a7816c600d87b43a8f545b45dfc83"
original, output = map(Path, sys.argv[1:])
source_bytes = original.read_bytes()
if sha256(source_bytes).hexdigest() != SOURCE_SHA:
    raise ValueError("Unexpected T-HEAD FA3 source or SDK compatibility patch")
source = source_bytes.decode()
source = source.replace('PyObject* PyInit__C(void)', 'PyMODINIT_FUNC PyInit__qsa_C(void)')
source = source.replace('"_C",   /* name of module */', '"_qsa_C", /* name of module */')

signature = "        , bool deterministic = false\n        ) {"
assignment = "    params.is_qsa = is_qsa;"
assert source.count(signature) == source.count(assignment) == 1
source = source.replace(signature, """        , bool deterministic = false
        , std::optional<at::Tensor> qsa_selected_counts = std::nullopt
        ) {""")
source = source.replace(assignment, """    params.is_qsa = is_qsa;
    if (qsa_selected_counts) {
        params.qsa_selected_counts = qsa_selected_counts->data_ptr<int>();
    }""")

dense = source.index("void run_mha_fwd_constexpr(")
dense = source.rfind("template <", 0, dense)
qsa = source.index("#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)\n// QSA uses")
assert 0 <= dense < qsa
source = source[:dense] + source[qsa:]
start = source.index("void run_mha_fwd(Flash_fwd_params &params, hggcStream_t stream)")
end = source.index("void run_mha_fwd_combine(", start)
source = source[:start] + """void run_mha_fwd(Flash_fwd_params &params, hggcStream_t stream) {
    TORCH_CHECK(params.is_qsa && params.is_bf16 && params.page_table
                && params.pack_gqa && params.softcap == 0.f && params.num_splits >= 1,
                "Standalone FA3 supports packed BF16 QSA only");
    ARCH_SWITCH(params.arch, Arch, [&] {
        SPLIT_SWITCH(params.num_splits > 1, Split, [&] {
            run_mha_fwd_qsa<Arch, Split, true, true, false>(params, stream);
        });
    });
}

""" + source[end:]
registration = source.index("TORCH_LIBRARY(flash_attn_3, m)")
source = source[:registration] + """at::Tensor qwen_qsa_forward(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& page_table, const at::Tensor& cache_seqlens,
    const at::Tensor& cu_seqlens_q, double softmax_scale, int64_t num_splits,
    int64_t max_seqlen_q, const std::optional<at::Tensor>& selected_counts) {
    TORCH_CHECK(q.is_cuda() && k.device() == q.device() && v.device() == q.device()
                && page_table.device() == q.device() && cache_seqlens.device() == q.device()
                && cu_seqlens_q.device() == q.device(),
                "QSA inputs must be on the same PPU");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(-1) == 256
                && k.dim() == 4 && v.dim() == 4 && k.size(-2) == 1 && v.size(-2) == 1,
                "Expected BF16 D256 QSA with one KV head");
    TORCH_CHECK(page_table.dim() == 3 && page_table.size(0) == q.size(0) && page_table.size(1) == 1,
                "Expected one QSA slot-table row per query");
    TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.numel() >= 2
                && cache_seqlens.dim() == 1 && cache_seqlens.size(0) + 1 == cu_seqlens_q.size(0),
                "Expected query offsets and one KV length per sequence");
    TORCH_CHECK(max_seqlen_q > 0 && max_seqlen_q <= std::numeric_limits<int>::max()
                && q.size(0) <= max_seqlen_q * cache_seqlens.size(0),
                "Invalid maximum query length for the packed QSA sequences");
    TORCH_CHECK(max_seqlen_q == 1 || selected_counts.has_value(),
                "Packed QSA requires one valid slot count per query");
    if (selected_counts) {
        auto const& counts = *selected_counts;
        TORCH_CHECK(counts.device() == q.device() && counts.scalar_type() == at::kInt
                    && counts.dim() == 1 && counts.size(0) == q.size(0) && counts.is_contiguous(),
                    "Expected contiguous PPU int32 valid slot counts, one per query");
    }
    const c10::cuda::CUDAGuard guard(q.device());
    return std::get<0>(mha_fwd(
        q, k, v, {}, {}, {}, {},
        cu_seqlens_q, {}, {}, {}, cache_seqlens,
        max_seqlen_q, {}, page_table, {}, {}, {}, {}, {}, {}, {}, {},
        softmax_scale, true, -1, -1, 0, 0.0, false, {}, num_splits, true, 0,
        {}, false, false, selected_counts));
}

TORCH_LIBRARY(rtp_ppu_qsa, m) {
    m.def("fwd(Tensor q, Tensor k, Tensor v, Tensor page_table, Tensor cache_seqlens, "
          "Tensor cu_seqlens_q, float softmax_scale, int num_splits, int max_seqlen_q=1, "
          "Tensor? selected_counts=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(rtp_ppu_qsa, CUDA, m) {
    m.impl("fwd", &qwen_qsa_forward);
}
#endif // FA3_HLLM_BUILD
"""
output.write_text(source)
