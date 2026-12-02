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
    const at::Tensor& cu_seqlens_q, double softmax_scale, int64_t num_splits) {
    TORCH_CHECK(q.is_cuda() && k.device() == q.device() && v.device() == q.device()
                && page_table.device() == q.device() && cache_seqlens.device() == q.device()
                && cu_seqlens_q.device() == q.device(),
                "QSA inputs must be on the same PPU");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(-1) == 256
                && k.dim() == 4 && v.dim() == 4 && k.size(-2) == 1 && v.size(-2) == 1
                && page_table.dim() == 3 && page_table.size(0) == q.size(0)
                && cache_seqlens.numel() == q.size(0) && cu_seqlens_q.numel() == q.size(0) + 1,
                "Expected BF16 D256 QSA with one KV head and one query per sequence");
    const c10::cuda::CUDAGuard guard(q.device());
    return std::get<0>(mha_fwd(
        q, k, v, {}, {}, {}, {},
        cu_seqlens_q, {}, {}, {}, cache_seqlens,
        1, {}, page_table, {}, {}, {}, {}, {}, {}, {}, {},
        softmax_scale, true, -1, -1, 0, 0.0, false, {}, num_splits, true, 0,
        {}, false, false));
}

TORCH_LIBRARY(rtp_ppu_qsa, m) {
    m.def("fwd(Tensor q, Tensor k, Tensor v, Tensor page_table, Tensor cache_seqlens, "
          "Tensor cu_seqlens_q, float softmax_scale, int num_splits) -> Tensor");
}

TORCH_LIBRARY_IMPL(rtp_ppu_qsa, CUDA, m) {
    m.impl("fwd", &qwen_qsa_forward);
}
#endif // FA3_HLLM_BUILD
"""
output.write_text(source)
