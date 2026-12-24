/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include <torch/library.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/DispatchKey.h>
#include <pybind11/pybind11.h>
#include <string>
#include "coalesce/op_host/coalesce.h"
#include "disjoint_union_coo/op_host/disjoint_union_coo.h"
#include "edge_softmax/op_host/edge_softmax.h"
#include "fps/op_host/fps.h"
#include "gather_csr/op_host/gather_csr.h"
#include "scatter_log_softmax/op_host/scatter_log_softmax.h"
#include "scatter_logsumexp/op_host/scatter_logsumexp.h"
#include "scatter_softmax/op_host/scatter_softmax.h"
#include "scatter_std/op_host/scatter_std.h"
#include "segment_coo/op_host/segment_coo.h"
#include "segment_csr/op_host/segment_csr.h"
#include "segment_logsumexp/op_host/segment_logsumexp.h"
#include "subgraph/op_host/subgraph.h"
#include "sample_adj/op_host/sample_adj.h"
#include "scatter/op_host/scatter.h"
#include "spmm_csr_hetero/op_host/spmm_csr_hetero.h"
#include "coo_to_csr/op_host/coo_to_csr.h"
#include "csr_get_data/op_host/csr_get_data.h"
#include "csr_get_data_and_indices/op_host/csr_get_data_and_indices.h"
#include "csr_get_row_data/op_host/csr_get_row_data.h"
#include "csr_get_row_nnz/op_host/csr_get_row_nnz.h"
#include "non_diag_mask/op_host/non_diag_mask.h"
#include "sample/op_host/sample.h"
#include "index_select/op_host/index_select.h"
#ifdef OPSGNN_DAV_2201
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include "common/spmm/host_proof_cache.h"
#include "backward_segment_cmp/op_host/backward_segment_cmp.h"
#include "binary_elewise/op_host/binary_elewise.h"
#include "coo_get_data/op_host/coo_get_data.h"
#include "coo_get_data_and_indices/op_host/coo_get_data_and_indices.h"
#include "coo_has_duplicate/op_host/coo_has_duplicate.h"
#include "coo_is_nonzero/op_host/coo_is_nonzero.h"
#include "csr_row_wise_sampling/op_host/csr_row_wise_sampling.h"
#include "csr_row_wise_sampling_biased/op_host/csr_row_wise_sampling_biased.h"
#include "csr_row_wise_topk/op_host/csr_row_wise_topk.h"
#include "csr_row_wise_per_etype_sampling_uniform/op_host/csr_row_wise_per_etype_sampling_uniform.h"
#include "csr_row_wise_sampling_uniform_fused/op_host/csr_row_wise_sampling_uniform_fused.h"
#include "neighbor_sampler/op_host/neighbor_sampler.h"
#include "csr_transpose/op_host/csr_transpose.h"
#include "csrmm/op_host/csrmm.h"
#include "csr_slice_rows/op_host/csr_slice_rows.h"
#include "gather_mm/op_host/gather_mm.h"
#include "ind2ptr/op_host/ind2ptr.h"
#include "gather_coo/op_host/gather_coo.h"
#include "graclus_cluster/op_host/graclus_cluster.h"
#include "sddmm_coo/op_host/sddmm_coo.h"
#include "sddmm_csr/op_host/sddmm_csr.h"
#include "segment_mm/op_host/segment_mm.h"
#include "spadd/op_host/spadd.h"
#include "spmm_max/op_host/spmm_max.h"
#include "spmm_min/op_host/spmm_min.h"
#include "spmm_coo/op_host/spmm_coo.h"
#include "spmm_mul_sum/op_host/spmm_mul_sum.h"
#include "spmm_sum/op_host/spmm_sum.h"
#include "spspmm/op_host/spspmm.h"
#include "unified_spmm/op_host/unified_spmm.h"
#include "segment_mm_backward_b/op_host/segment_mm_backward_b.h"
#include "update_grad_minmax/op_host/update_grad_minmax.h"
#else
#include "gather_coo/op_host/gather_coo.h"
#include "grid_cluster/op_host/grid_cluster.h"
#include "csr_to_coo/op_host/csr_to_coo.h"
#include "random_walk/op_host/random_walk.h"
#include "segment_max_csr/op_host/segment_max_csr.h"
#include "radius/op_host/radius.h"
#include "graclus_cluster/op_host/graclus_cluster.h"
#include "ind2ptr/op_host/ind2ptr.h"
#include "matrix_exp/op_host/matrix_exp.h"
#include "ptr2ind/op_host/ptr2ind.h"
#include "spadd/op_host/spadd.h"
#include "spspmm/op_host/spspmm.h"
#include "spmm/op_host/spmm.h"
#include "torch_sparse_spmm/op_host/torch_sparse_spmm.h"
#include "torch_sparse_random_walk/op_host/torch_sparse_random_walk.h"
#include "knn/op_host/knn.h"
#endif

namespace py = pybind11;

namespace opsgnn {
bool HasPrivateUse1Kernel(const std::string& opName)
{
    const auto op = c10::Dispatcher::singleton().findOp(c10::OperatorName(opName, ""));
    return op.has_value() && op->hasKernelForDispatchKey(c10::DispatchKey::PrivateUse1);
}
}  // namespace opsgnn

TORCH_LIBRARY_FRAGMENT(ops_gnn, m) {
    m.def("fps_single(Tensor src, int out_size, int start_index) -> Tensor",
          TORCH_FN(fps_npu_single));
    m.def("fps_batch(Tensor src, Tensor ptr, Tensor out_ptr, Tensor start) -> Tensor",
          TORCH_FN(fps_npu_batch));
    // This op consumes libc's process-global rand() state.  Conservative
    // alias analysis prevents TorchScript from CSE/reordering identical calls
    // without pretending that the degree tensor itself is mutated.
    m.def(torch::schema(
              "fps_random_start(Tensor degree) -> Tensor",
              c10::AliasAnalysisKind::CONSERVATIVE),
          TORCH_FN(fps_random_start));
}

namespace {
// Public ops_gnn kernels may write through independent storage aliases without
// going through an ATen dispatcher operation. Invalidate CSR proof generations
// at their boundaries, including exceptional exits. CSR itself manages its
// internal writes and must retain proof reuse across ordinary repeated calls.
struct ExternalCsrProofBoundary {
    ExternalCsrProofBoundary() { ops_gnn::invalidate_segment_csr_proofs(); }
    ~ExternalCsrProofBoundary() { ops_gnn::invalidate_segment_csr_proofs(); }
};

struct ExternalSpmmProofBoundary {
#ifdef OPSGNN_DAV_2201
    ops_gnn::sparse::SpmmExternalWriteScope writeScope;
#endif
};

// Heterogeneous CSR SpMM is compiled on both architectures from one Host file
// and one shared contract, so it is bound once for both entry points.
void BindSpmmCsrHetero(py::module_& m)
{
    m.def("spmm_csr_hetero", &opsgnn::SpmmCsrHetero, py::arg("indptr"),
          py::arg("indices"), py::arg("x") = py::none(), py::arg("rel_ptr"),
          py::arg("dst_ptr"), py::arg("node_ptr"), py::arg("rel_src_type"),
          py::arg("op") = "copy_lhs", py::arg("reduce") = "sum",
          py::arg("out") = py::none(), py::arg("rhs") = py::none(),
          py::arg("empty_value") = py::none(),
          "Segmented heterogeneous CSR SpMM on Ascend NPU",
          py::call_guard<py::gil_scoped_release, ExternalCsrProofBoundary,
                         ExternalSpmmProofBoundary>());
}

void BindCsrGetData(py::module_& m)
{
    m.def("csr_get_data", &opsgnn::CsrGetData, py::arg("indptr"), py::arg("indices"),
          py::arg("rows"), py::arg("cols"), py::arg("data") = py::none(),
          py::arg("fill_value") = -1,
          "Resolve (row, col) queries against a CSR matrix on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

// Both architectures implement this operator from the same Host file, so the
// binding is registered once for both entry points.
void BindCsrGetDataAndIndices(py::module_& m)
{
    m.def("csr_get_data_and_indices", &opsgnn::CsrGetDataAndIndices, py::arg("indptr"),
          py::arg("indices"), py::arg("rows"), py::arg("cols"),
          py::arg("data") = py::none(),
          "Resolve (row, col) queries to every matching CSR entry on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

// The row-data gather has a native kernel on both targets and one shared Host
// pipeline, so the binding is registered once for both entry points.
void BindCsrGetRowData(py::module_& m)
{
    m.def("csr_get_row_data", &opsgnn::CsrGetRowData, py::arg("indptr"), py::arg("indices"),
          py::arg("rows"), py::arg("data") = py::none(),
          "Concatenate the stored values of the requested CSR rows on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

void BindSegmentCoo(py::module_& m)
{
    m.attr("SEGMENT_COO_SUM") = static_cast<int32_t>(SEGMENT_COO_SUM);
    m.attr("SEGMENT_COO_MEAN") = static_cast<int32_t>(SEGMENT_COO_MEAN);
    m.attr("SEGMENT_COO_MIN") = static_cast<int32_t>(SEGMENT_COO_MIN);
    m.attr("SEGMENT_COO_MAX") = static_cast<int32_t>(SEGMENT_COO_MAX);
    m.def("segment_coo_forward", &segment_coo_forward, py::arg("src"), py::arg("index"),
          py::arg("out"), py::arg("dim_size"), py::arg("reduce"), py::arg("return_arg") = true,
          py::call_guard<py::gil_scoped_release, ExternalCsrProofBoundary, ExternalSpmmProofBoundary>());
}

void RegisterFps(py::module_& m)
{
    m.def("fps_single", &fps_npu_single, py::arg("src"), py::arg("out_size"),
          py::arg("start_index"), "Single-batch farthest point sampling on NPU");
    m.def("fps_batch", &fps_npu_batch, py::arg("src"), py::arg("ptr"),
          py::arg("out_ptr"), py::arg("start"),
          "Batched farthest point sampling on NPU");
    m.def("fps_random_start", &fps_random_start, py::arg("degree"),
          "Generate torch_cluster CPU-compatible random FPS starts");
}

void RegisterNonDiagMaskCompat(py::module_& module)
{
    module.def("non_diag_mask", &opsgnn::non_diag_mask_npu,
               py::arg("row"), py::arg("col"), py::arg("M"), py::arg("N"), py::arg("k"));
}

void RegisterIndexSelectCompat(py::module_& module)
{
    module.def("index_select", &opsgnn::index_select, py::arg("src"), py::arg("index"),
               "Gather elements by index along a flattened dimension-0 (NPU)",
               py::call_guard<py::gil_scoped_release>());
    module.def("index_select_scalar", &opsgnn::index_select_scalar,
               py::arg("src"), py::arg("index"),
               "Read one element of a 1-D NPU tensor into a 0-dim CPU tensor");
}

#ifndef OPSGNN_DAV_2201
void RegisterTorchSparseCompat(py::module_& module)
{
    module.def("torch_sparse_random_walk", &opsgnn::torch_sparse_random_walk_npu,
               py::arg("rowptr"), py::arg("col"), py::arg("start"), py::arg("walk_length"));
    module.def("torch_sparse_random_walk_with_rand", &opsgnn::torch_sparse_random_walk_with_rand_npu,
               py::arg("rowptr"), py::arg("col"), py::arg("start"), py::arg("walk_length"),
               py::arg("rand"));
}
#endif

void RegisterSegmentCsr(py::module_& module)
{
    module.def("segment_csr", &ops_gnn::segment_csr,
        py::arg("src"), py::arg("indptr"), py::arg("out") = py::none(),
        py::arg("reduce") = "sum", py::arg("return_arg") = true,
        py::call_guard<py::gil_scoped_release, ExternalSpmmProofBoundary>());
    module.def("segment_csr_value",
        [](torch::Tensor src, torch::Tensor indptr,
           c10::optional<torch::Tensor> out, const std::string& reduce) {
            return ops_gnn::segment_csr(std::move(src), std::move(indptr),
                                       std::move(out), reduce, false)[0];
        }, py::arg("src"), py::arg("indptr"), py::arg("out") = py::none(),
        py::arg("reduce") = "sum", py::call_guard<py::gil_scoped_release, ExternalSpmmProofBoundary>());
}

// arch22 and arch35 share the same device kernel, so the grouped softmax is
// bound identically on both architectures.
void BindScatterSoftmax(py::module_& module)
{
    module.def("scatter_softmax_forward", &opsgnn::scatter_softmax_forward,
        py::arg("src"), py::arg("index"), py::arg("dim"), py::arg("dim_size"),
        "Grouped softmax forward on NPU",
        py::call_guard<py::gil_scoped_release>());
    module.def("scatter_softmax_backward", &opsgnn::scatter_softmax_backward,
        py::arg("out"), py::arg("grad_out"), py::arg("index"),
        py::arg("dim"), py::arg("dim_size"),
        "Grouped softmax backward on NPU",
        py::call_guard<py::gil_scoped_release>());
}

// The log-domain sibling shares the same kernel core, so it is bound on both
// architectures as well.
void BindScatterLogSoftmax(py::module_& module)
{
    module.def("scatter_log_softmax_forward", &opsgnn::scatter_log_softmax_forward,
        py::arg("src"), py::arg("index"), py::arg("dim"), py::arg("dim_size"),
        "Grouped log-softmax forward on NPU",
        py::call_guard<py::gil_scoped_release>());
    module.def("scatter_log_softmax_backward", &opsgnn::scatter_log_softmax_backward,
        py::arg("out"), py::arg("grad_out"), py::arg("index"),
        py::arg("dim"), py::arg("dim_size"),
        "Grouped log-softmax backward on NPU",
        py::call_guard<py::gil_scoped_release>());
}

// The reduction sibling reuses the same kernel core; its backward also takes
// the saved source, so the binding differs from the softmax pair.
void BindScatterLogSumExp(py::module_& module)
{
    module.def("scatter_logsumexp_forward", &opsgnn::scatter_logsumexp_forward,
        py::arg("src"), py::arg("index"), py::arg("dim"), py::arg("dim_size"),
        "Grouped log-sum-exp forward on NPU",
        py::call_guard<py::gil_scoped_release>());
    module.def("scatter_logsumexp_backward", &opsgnn::scatter_logsumexp_backward,
        py::arg("src"), py::arg("out"), py::arg("grad_out"), py::arg("index"),
        py::arg("dim"), py::arg("dim_size"),
        "Grouped log-sum-exp backward on NPU",
        py::call_guard<py::gil_scoped_release>());
}

// The standard deviation is the second-moment sibling of the log-sum-exp and
// shares the same kernel core; its forward also returns the group means and the
// member counts the backward reuses.
void BindScatterStd(py::module_& module)
{
    module.def("scatter_std_forward", &opsgnn::scatter_std_forward,
        py::arg("src"), py::arg("index"), py::arg("dim"), py::arg("dim_size"),
        py::arg("unbiased"),
        "Grouped standard deviation forward on NPU",
        py::call_guard<py::gil_scoped_release>());
    module.def("scatter_std_backward", &opsgnn::scatter_std_backward,
        py::arg("src"), py::arg("out"), py::arg("grad_out"), py::arg("mean"),
        py::arg("count"), py::arg("index"), py::arg("dim"), py::arg("dim_size"),
        py::arg("unbiased"),
        "Grouped standard deviation backward on NPU",
        py::call_guard<py::gil_scoped_release>());
}

// The edge softmax is the CSR form of the same kernel core, so it is bound on
// both architectures as well.
void BindEdgeSoftmax(py::module_& module)
{
    module.def("edge_softmax_forward", &opsgnn::edge_softmax_forward,
        py::arg("src"), py::arg("indptr"),
        "CSR edge softmax forward on NPU",
        py::call_guard<py::gil_scoped_release>());
    module.def("edge_softmax_backward", &opsgnn::edge_softmax_backward,
        py::arg("out"), py::arg("grad_out"), py::arg("indptr"),
        "CSR edge softmax backward on NPU",
        py::call_guard<py::gil_scoped_release>());
}

// The three-pass kernel is an A2/A3 build: on 950 a composition of native
// primitives is about 40x faster than the kernel, so that build does not bind it
// (see python/ops_gnn/csr_transpose.py).
#ifdef OPSGNN_DAV_2201
void BindCsrTranspose(py::module_& m)
{
    m.def("csr_transpose", &opsgnn::CsrTranspose, py::arg("indptr"), py::arg("indices"),
          py::arg("num_cols") = py::none(),
          "Structural CSR -> CSC transpose (NPU)",
          py::call_guard<py::gil_scoped_release>());
}
#endif

#ifndef OPSGNN_DAV_2201
void RegisterKnn(py::module_& m)
{
    m.def("knn", &opsgnn::knn_npu, py::arg("x"), py::arg("y"),
          py::arg("ptr_x") = py::none(), py::arg("ptr_y") = py::none(),
          py::arg("k"), py::arg("cosine") = false,
          py::arg("num_workers") = 1, py::arg("stream_handle") = 0,
          "Exact K-nearest-neighbor search on NPU");
}
#endif

// arch22 and arch35 share one device kernel, so the CSR log-sum-exp is bound
// identically on both architectures.
void BindSegmentLogSumExp(py::module_& m)
{
    m.def("segment_logsumexp_forward", &opsgnn::segment_logsumexp_forward,
          py::arg("src"), py::arg("indptr"), "CSR log-sum-exp forward on NPU",
          py::call_guard<py::gil_scoped_release>());
}

// One Host pipeline serves both architectures, so the binding is shared.
void RegisterSpspmm(py::module_& m)
{
    m.def("spspmm", &opsgnn::SpspmmForward, py::arg("index_a"), py::arg("value_a"),
          py::arg("index_b"), py::arg("value_b"), py::arg("m"), py::arg("k"), py::arg("n"),
          "Sparse x sparse matmul forward (row-major coalesced COO result)");
}

// Sparse addition shares the same Host pipeline on both architectures.
void RegisterSpadd(py::module_& m)
{
    m.def("spadd", &opsgnn::SpaddForward, py::arg("index_a"), py::arg("value_a"),
          py::arg("index_b"), py::arg("value_b"), py::arg("m"), py::arg("n"),
          py::arg("alpha") = 1.0,
          "Sparse + sparse matrix addition forward (row-major coalesced COO result)");
}

// COO coalescing: the Host pipeline is shared and only the segment-reduction
// kernel is architecture specific, so the binding is registered on both builds.
void BindCoalesce(py::module_& m)
{
    m.def("coalesce",
          [](torch::Tensor edge_index, std::optional<torch::Tensor> edge_attr, std::optional<int64_t> num_nodes,
             int64_t reduce, bool is_sorted, bool sort_by_row) {
              auto result = opsgnn::CoalesceForward(std::move(edge_index), std::move(edge_attr), num_nodes, reduce,
                                                    is_sorted, sort_by_row);
              py::object attr = std::get<1>(result).defined() ? py::cast(std::get<1>(result)) : py::none();
              return py::make_tuple(std::get<0>(result), attr);
          },
          py::arg("edge_index"), py::arg("edge_attr"), py::arg("num_nodes"), py::arg("reduce"),
          py::arg("is_sorted"), py::arg("sort_by_row"),
          "Coalesce (deduplicate and reduce) a COO edge list on Ascend NPU");
}

// Uniform neighbor sampling has a native kernel on both targets, so the
// binding is shared; each architecture supplies its own launch path.
void BindSample(py::module_& m)
{
    m.def("sample", &opsgnn::sample_npu, py::arg("rowptr"), py::arg("col"),
          py::arg("num_neighbors"), py::arg("subset") = py::none(),
          py::arg("seed") = 0,
          "Uniform neighbor sampling with replacement on a CSR graph (NPU)",
          py::call_guard<py::gil_scoped_release>());
}

// The induced CSR subgraph has a native kernel on both targets, so the binding
// is shared; each architecture supplies its own host launch path.
void BindSubgraph(py::module_& m)
{
    m.def("subgraph", &opsgnn::subgraph_npu, py::arg("rowptr"), py::arg("col"),
          py::arg("nodes"),
          "Extract the CSR subgraph induced on nodes on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

// Adjacency neighbor sampling has a native kernel on both targets, so the
// binding is shared; each architecture supplies its own host launch path.
void BindSampleAdj(py::module_& m)
{
    m.def("sample_adj", &opsgnn::sample_adj_npu, py::arg("rowptr"), py::arg("col"),
          py::arg("idx"), py::arg("num_neighbors"), py::arg("replace") = false,
          py::arg("seed") = 0,
          "Sample CSR neighbors and build a local adjacency on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

// The disjoint-union concatenation has a native kernel on both targets, so the
// binding is shared; each architecture only supplies its own launch.
void BindDisjointUnionCoo(py::module_& m)
{
    m.def("disjoint_union_coo", &opsgnn::DisjointUnionCoo, py::arg("sources"), py::arg("dests"),
          py::arg("num_rows"), py::arg("num_cols"),
          py::arg("datas") = std::vector<std::optional<torch::Tensor>>{},
          "Concatenate COO matrices with cumulative row/column/nnz offsets on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

// arch22 and arch35 share one device kernel, so the COO gather is bound once
// here instead of in both architecture entry points.
void BindGatherCoo(py::module_& m)
{
    m.def(
        "gather_coo",
        [](torch::Tensor src, torch::Tensor index, py::object outObject) {
            c10::optional<torch::Tensor> optionalOut = c10::nullopt;
            if (!outObject.is_none()) {
                optionalOut = outObject.cast<torch::Tensor>();
            }
            return opsgnn::gather_coo(src, index, optionalOut);
        },
        py::arg("src"),
        py::arg("index"),
        py::arg("out") = py::none(),
        "Gather rows using a COO index on the current NPU stream");
}

// Same for the Graclus clustering core.
void BindGraclusCluster(py::module_& m)
{
    m.def("graclus_cluster_npu", &opsgnn::graclus_cluster_npu, py::arg("rowptr"), py::arg("col"),
          py::arg("weight"), py::arg("node_perm"), py::arg("num_nodes"), py::arg("has_weight"),
          py::arg("weight_mode"), "Graclus greedy clustering core(NPU)");
}

#ifdef OPSGNN_DAV_2201
// The A2 scatter front end exposes the derived group metadata, the in-place
// legality check and both forward entry points; kept together so BindArch22
// stays within the oversized-function limit.
void BindScatterA2(py::module_& m)
{
    m.def("scatter_index_stats", &opsgnn::scatter_index_stats, py::arg("index"),
          py::call_guard<py::gil_scoped_release>());
    m.def("scatter_check_out",
          torch::wrap_pybind_function(
              [](const torch::Tensor &out) { torch::autograd::check_inplace(out, out.requires_grad()); }),
          py::arg("out"), "Check forward mutation legality without writing the output");
    m.def("scatter_a2_forward", &opsgnn::scatter_a2_forward, py::arg("src"), py::arg("index"),
          py::arg("dim"), py::arg("out"), py::arg("dim_size"), py::arg("reduce"),
          py::call_guard<py::gil_scoped_release, ExternalCsrProofBoundary, ExternalSpmmProofBoundary>());
    m.def("scatter_forward", &opsgnn::scatter_forward, py::arg("src"), py::arg("index"),
          py::arg("dim"), py::arg("out"), py::arg("reduce"), py::arg("has_out"),
          py::arg("hot_target") = -1,
          "Forward reduction; hot_target is an arch35 hint and is unused by A2",
          py::call_guard<py::gil_scoped_release, ExternalCsrProofBoundary, ExternalSpmmProofBoundary>());
}

void BindArch22Sampling(py::module_& m)
{
    m.def("csr_row_wise_sampling_uniform_fused", &opsgnn::CsrRowWiseSamplingUniformFused,
          py::arg("indptr"), py::arg("indices"), py::arg("rows"),
          py::arg("num_samples"), py::arg("replace") = false,
          py::arg("data") = py::none(), py::arg("seed_mapping") = py::none(),
          py::arg("seed") = 0,
          "Fused uniform CSR row-wise sampling on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

void BindNeighborSampler(py::module_& m)
{
    m.def("neighbor_sampler",
          [](const torch::Tensor& rowptr, const torch::Tensor& col, const torch::Tensor& seed,
             const std::vector<int64_t>& num_neighbors,
             const std::optional<torch::Tensor>& node_time,
             const std::optional<torch::Tensor>& edge_time,
             const std::optional<torch::Tensor>& seed_time,
             const std::optional<torch::Tensor>& edge_weight,
             bool csc, bool replace, bool directed, bool disjoint,
             const std::string& temporal_strategy, bool return_edge_id, int64_t rng_seed) {
              opsgnn::NeighborSamplerOptions options;
              options.num_neighbors = num_neighbors;
              options.node_time = node_time;
              options.edge_time = edge_time;
              options.seed_time = seed_time;
              options.edge_weight = edge_weight;
              options.csc = csc;
              options.replace = replace;
              options.directed = directed;
              options.disjoint = disjoint;
              options.temporal_strategy = temporal_strategy;
              options.return_edge_id = return_edge_id;
              options.rng_seed = rng_seed;
              auto result = opsgnn::NeighborSampler(rowptr, col, seed, options);
              py::object edge = std::get<3>(result).has_value()
                  ? py::cast(*std::get<3>(result)) : py::none();
              py::list node_counts;
              for (int64_t value : std::get<4>(result)) node_counts.append(value);
              py::list edge_counts;
              for (int64_t value : std::get<5>(result)) edge_counts.append(value);
              return py::make_tuple(std::get<0>(result), std::get<1>(result),
                                    std::get<2>(result), edge,
                                    node_counts, edge_counts);
          },
          py::arg("rowptr"), py::arg("col"), py::arg("seed"),
          py::arg("num_neighbors"), py::arg("node_time") = py::none(),
          py::arg("edge_time") = py::none(), py::arg("seed_time") = py::none(),
          py::arg("edge_weight") = py::none(), py::arg("csc") = false,
          py::arg("replace") = false, py::arg("directed") = true,
          py::arg("disjoint") = false, py::arg("temporal_strategy") = "uniform",
          py::arg("return_edge_id") = true, py::arg("rng_seed") = 0,
          "Multi-hop homogeneous neighbor sampling on Ascend NPU");
}

void BindArch22SpmmFamily(py::module_& m)
{
    m.def("sddmm_csr", &opsgnn::SddmmCsrForward, py::arg("indptr"), py::arg("indices"),
          py::arg("lhs"), py::arg("rhs"), py::arg("op") = "dot",
          py::arg("lhs_target") = 0, py::arg("rhs_target") = 2,
          py::arg("out") = py::none(), "CSR SDDMM on Ascend NPU",
          py::call_guard<py::gil_scoped_release, ExternalCsrProofBoundary, ExternalSpmmProofBoundary>());
    m.def("sddmm_coo", &opsgnn::SddmmCooForward, py::arg("row"), py::arg("col"),
          py::arg("lhs"), py::arg("rhs"), py::arg("op") = "dot",
          py::arg("lhs_target") = 0, py::arg("rhs_target") = 2,
          py::arg("out") = py::none(), "COO SDDMM on Ascend NPU",
          py::call_guard<py::gil_scoped_release, ExternalCsrProofBoundary, ExternalSpmmProofBoundary>());
    m.def("spmm_max_csr", &opsgnn::SpmmMaxCsr, py::arg("indptr"), py::arg("indices"),
          py::arg("x"), py::arg("out") = py::none(), "CSR SpMM max on Ascend NPU", py::call_guard<ExternalCsrProofBoundary>());
    m.def("spmm_min_csr", &opsgnn::SpmmMinCsr, py::arg("indptr"), py::arg("indices"),
          py::arg("x"), py::arg("out") = py::none(), "CSR SpMM min on Ascend NPU", py::call_guard<ExternalCsrProofBoundary>());
    m.def("spmm_sum_csr", &opsgnn::SpmmSumCsr, py::arg("indptr"), py::arg("indices"),
          py::arg("x"), py::arg("out") = py::none(), "CSR SpMM sum on Ascend NPU", py::call_guard<ExternalCsrProofBoundary>());
    m.def("spmm_mul_sum_csr", &opsgnn::SpmmMulSumCsr, py::arg("indptr"), py::arg("indices"),
          py::arg("x"), py::arg("edge"), py::arg("out") = py::none(),
          "CSR SpMM mul-message sum on Ascend NPU",
          py::call_guard<ExternalCsrProofBoundary>());
    m.def("unified_spmm_csr", &opsgnn::UnifiedSpmmCsr, py::arg("indptr"), py::arg("indices"),
          py::arg("x"), py::arg("op") = "copy_lhs", py::arg("reduce") = "sum",
          py::arg("out") = py::none(), py::arg("empty_value") = py::none(),
          "Unified two-dimensional CSR SpMM on Ascend NPU", py::call_guard<ExternalCsrProofBoundary>());
    m.def("spmm_coo", &opsgnn::SpmmCoo, py::arg("row"), py::arg("col"),
          py::arg("x") = py::none(), py::arg("rhs") = py::none(),
          py::arg("num_rows") = py::none(), py::arg("num_cols") = py::none(),
          py::arg("data") = py::none(), py::arg("op") = "copy_lhs",
          py::arg("reduce") = "sum", py::arg("out") = py::none(),
          py::arg("return_arg") = false,
          "Generalized COO SpMM on Ascend NPU",
          py::call_guard<py::gil_scoped_release, ExternalSpmmProofBoundary>());
}

void BindCsrRowWiseSampling(py::module_& m)
{
    m.def("csr_row_wise_sampling", &opsgnn::CsrRowWiseSampling,
          py::arg("indptr"), py::arg("indices"), py::arg("rows"),
          py::arg("num_samples"), py::arg("replace") = false,
          py::arg("data") = py::none(), py::arg("prob"), py::arg("seed") = 0,
          "Weighted CSR row-wise sampling on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

void BindCsrRowWiseSamplingBiased(py::module_& m)
{
    m.def("csr_row_wise_sampling_biased", &opsgnn::CsrRowWiseSamplingBiased,
          py::arg("indptr"), py::arg("indices"), py::arg("rows"),
          py::arg("num_samples"), py::arg("tag_offset"), py::arg("bias"),
          py::arg("replace") = false, py::arg("data") = py::none(),
          py::arg("seed") = 0,
          "Biased CSR row-wise sampling on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

void BindPerEtypeUniformSampling(py::module_& m)
{
    m.def("csr_row_wise_per_etype_sampling_uniform",
          &opsgnn::CsrRowWisePerEtypeSamplingUniform,
          py::arg("row"), py::arg("col"), py::arg("rows"),
          py::arg("eid2etype_offset"), py::arg("num_samples"),
          py::arg("replace") = false, py::arg("data") = py::none(),
          py::arg("seed") = 0,
          "Per-edge-type uniform COO row-wise sampling on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

// Value-only segment_coo binding used by the arch22 Python wrapper.
void BindSegmentCooValue(py::module_& m)
{
    m.def("segment_coo_value",
          [](torch::Tensor src, torch::Tensor index, std::optional<torch::Tensor> out,
             std::optional<int64_t> dimSize, int64_t reduce) {
              return std::get<0>(segment_coo_forward(std::move(src), std::move(index),
                                   std::move(out), dimSize, reduce, false));
          }, py::arg("src"), py::arg("index"), py::arg("out"), py::arg("dim_size"),
          py::arg("reduce"), py::call_guard<py::gil_scoped_release, ExternalCsrProofBoundary, ExternalSpmmProofBoundary>());
}

void BindCsrRowWiseTopk(py::module_& m)
{
    m.def("csr_row_wise_topk", &opsgnn::CsrRowWiseTopk,
          py::arg("indptr"), py::arg("indices"), py::arg("rows"), py::arg("k"),
          py::arg("weight"), py::arg("ascending") = false,
          py::arg("data") = py::none(),
          "CSR row-wise top-k selection on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

// COO edge-pair duplicate detection (backs g.is_multigraph on NPU).
void BindCooHasDuplicate(py::module_& m)
{
    m.def("coo_has_duplicate", &opsgnn::coo_has_duplicate,
          py::arg("row"), py::arg("col"),
          "Return whether the COO (row, col) graph contains a repeated (row, col) "
          "edge pair on NPU (backs g.is_multigraph)");
}

// Native COO edge lookup (backs g.edge_ids on NPU).
void BindCooGetData(py::module_& m)
{
    m.def("coo_get_data", &opsgnn::coo_get_data, py::arg("row"), py::arg("col"),
          py::arg("rows"), py::arg("cols"), py::arg("data") = py::none(),
          "Return the first matching COO edge value or edge index (-1 on miss) on NPU",
          py::call_guard<py::gil_scoped_release>());
}

// Native multi-match COO edge lookup (backs g.edge_ids with all matches).
void BindCooGetDataAndIndices(py::module_& m)
{
    m.def("coo_get_data_and_indices", &opsgnn::coo_get_data_and_indices, py::arg("row"), py::arg("col"),
          py::arg("rows"), py::arg("cols"), py::arg("data") = py::none(),
          "Return every matching COO (row, col, data) entry on NPU",
          py::call_guard<py::gil_scoped_release>());
}

// COO edge-presence check (backs g.has_edges_between on NPU).
void BindCooIsNonzero(py::module_& m)
{
    m.def("coo_is_nonzero", &opsgnn::coo_is_nonzero, py::arg("row"), py::arg("col"),
          py::arg("rows"), py::arg("cols"),
          "Return 1 for each COO (row, col) query that exists, 0 otherwise on NPU");
}

void BindCsrOps(py::module_& m)
{
    m.def("gather_csr", &opsgnn::gather_csr, py::arg("src"), py::arg("indptr"),
          py::arg("out") = py::none(), "Gather CSR (NPU)",
          py::call_guard<ExternalCsrProofBoundary>());
    m.def("csr_slice_rows", &opsgnn::CsrSliceRows, py::arg("indptr"), py::arg("indices"),
          py::arg("rows"), py::arg("data") = py::none(),
          "Slice a row list out of a CSR matrix on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
    m.def("csr_slice_rows_range", &opsgnn::CsrSliceRowsRange, py::arg("indptr"),
          py::arg("indices"), py::arg("start"), py::arg("end"),
          py::arg("data") = py::none(),
          "Slice a contiguous row range out of a CSR matrix on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

// Sampling, top-k and coalescing share the CSR metadata path, so they are
// registered as one group in both entry points.
void BindSamplingFamily(py::module_& m)
{
    BindCsrRowWiseSampling(m);
    BindCsrRowWiseSamplingBiased(m);
    BindCsrRowWiseTopk(m);
    BindPerEtypeUniformSampling(m);
    BindCoalesce(m);
    BindCooHasDuplicate(m);
}

// Matrix-multiply family bindings kept out of BindArch22 so that function
// stays within the oversized-function limit.
void BindArch22Matmul(py::module_& m)
{
    m.def("backward_segment_cmp", &opsgnn::backward_segment_cmp, py::arg("feat"), py::arg("arg"),
          py::arg("out"), "Direct scatter-assign for segment min/max backward (NPU)",
          py::call_guard<py::gil_scoped_release>());
    m.def("segment_mm", &opsgnn::SegmentMm, py::arg("a"), py::arg("b"),
          py::arg("seglen_a"), py::arg("b_trans") = false, py::arg("out") = py::none(),
          "Segmented matrix multiplication: every row block of a times b[r] on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
    m.def("gather_mm", &opsgnn::GatherMm, py::arg("a"), py::arg("b"),
          py::arg("idx_a") = py::none(), py::arg("idx_b") = py::none(),
          py::arg("out") = py::none(),
          "GatherMM: C[r] = A[idx_a[r]] @ B[idx_b[r]] on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
    m.def("gather_mm_scatter", &opsgnn::GatherMmScatter, py::arg("a"),
          py::arg("b"), py::arg("idx_a") = py::none(),
          py::arg("idx_b") = py::none(), py::arg("idx_c") = py::none(),
          py::arg("num_c") = py::none(), py::arg("out") = py::none(),
          "GatherMMScatter: scatter-accumulate gathered matmuls on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
    m.def("csrmm",
          [](const torch::Tensor &aIndptr, const torch::Tensor &aIndices, const torch::Tensor &aWeights,
             const torch::Tensor &bIndptr, const torch::Tensor &bIndices, const torch::Tensor &bWeights,
             std::optional<int64_t> numCols) {
              auto result = opsgnn::Csrmm(aIndptr, aIndices, aWeights, bIndptr, bIndices, bWeights,
                                          numCols);
              return py::make_tuple(result[0], result[1], result[2]);
          },
          py::arg("a_indptr"), py::arg("a_indices"), py::arg("a_weights"),
          py::arg("b_indptr"), py::arg("b_indices"), py::arg("b_weights"),
          py::arg("num_cols") = py::none(),
          "Sparse-sparse CSR matrix multiplication (A @ B) on Ascend NPU");
}

void BindArch22(py::module_& m)
{
    ops_gnn::sparse::spmm_proof_detail::EnsureObserver();
    m.attr("npu_arch") = "dav-2201";
    BindCsrGetData(m);
    BindCsrGetDataAndIndices(m);
    BindCsrGetRowData(m);
    BindCsrOps(m);
    BindGatherCoo(m);
    BindGraclusCluster(m);
    m.def("update_grad_minmax", &opsgnn::update_grad_minmax, py::arg("feat"), py::arg("idx"),
          py::arg("idx_etype"), py::arg("type"), py::arg("out"),
          "Conditional atomic scatter-add for hetero max/min gradient update (NPU)",
          py::call_guard<py::gil_scoped_release>());
    BindArch22Matmul(m);
    BindScatterA2(m);
    BindSegmentCoo(m);
    m.def("segment_mm_backward_b", &opsgnn::SegmentMmBackwardB, py::arg("a"),
          py::arg("d_c"), py::arg("seglen_a"), py::arg("out") = py::none(),
          "Segmented right-operand gradient: dB[r] = a block^T @ d_c block on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
    BindSegmentLogSumExp(m);
    BindSegmentCooValue(m);
    m.def("ind2ptr", &opsgnn::ind2ptr, py::arg("ind"), py::arg("M"),
          "Convert sorted row indices to CSR row pointer (NPU), same as torch_sparse.ind2ptr");
    m.def("coo_to_csr", &opsgnn::CooToCsr, py::arg("row"), py::arg("col"), py::arg("num_rows"),
          py::arg("data") = py::none(),
          "Convert a COO edge list to CSR (indptr, indices, data) on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
    m.def("binary_elewise_l", &opsgnn::binary_elewise_l, py::arg("lhs"), py::arg("scalar"),
          py::arg("op"), "Binary elementwise (array vs scalar) compare to 0/1 on NPU",
          py::call_guard<py::gil_scoped_release>());
    BindArch22Sampling(m);
    BindNeighborSampler(m);
    BindArch22SpmmFamily(m);
    BindSpmmCsrHetero(m);
    BindSamplingFamily(m);
    RegisterSpadd(m);
    RegisterSpspmm(m);
    BindCooGetData(m);
    BindCooGetDataAndIndices(m);
    BindCooIsNonzero(m);
    BindSample(m);
    BindSubgraph(m);
    BindSampleAdj(m);
    RegisterFps(m);
}

#else
void BindTorchSparseSpmm(py::module_& m)
{
    auto torch_sparse_spmm = m.def_submodule("torch_sparse_spmm", "torch_sparse SpMM on Ascend 950");
    torch_sparse_spmm.def("forward", &opsgnn::TorchSparseSpmmForward, py::arg("ptr"), py::arg("col"), py::arg("value"),
                          py::arg("mat"), py::arg("reduce"), py::arg("outtype"));
    torch_sparse_spmm.def("validate", &opsgnn::TorchSparseSpmmValidate, py::arg("ptr"), py::arg("col"), py::arg("n"));
    torch_sparse_spmm.def("value_backward", &opsgnn::TorchSparseSpmmValueGrad, py::arg("ptr"), py::arg("col"),
                          py::arg("mat"), py::arg("grad"), py::arg("reduce"), py::arg("width"));
    torch_sparse_spmm.def("convert", &opsgnn::TorchSparseSpmmConvert, py::arg("src"), py::arg("output"),
                          py::arg("to_ptr"));
    torch_sparse_spmm.def("permute_values", &opsgnn::TorchSparseSpmmPermuteValues, py::arg("value"), py::arg("perm"));
    torch_sparse_spmm.def("tensor_version", &opsgnn::TorchSparseSpmmTensorVersion, py::arg("tensor"));
}

// Native arch35 CSR SpMM. The four reduce-specific symbols keep the arch22
// signatures; ``spmm_csr`` carries the full message matrix used by
// ``ops_gnn.spmm``/``bspmm``.
void BindArch35Spmm(py::module_& m)
{
    m.def("spmm_sum_csr", &opsgnn::SpmmSumCsr, py::arg("indptr"), py::arg("indices"),
          py::arg("x"), py::arg("out") = py::none(), "CSR SpMM sum on Ascend 950",
          py::call_guard<ExternalCsrProofBoundary>());
    m.def("spmm_max_csr", &opsgnn::SpmmMaxCsr, py::arg("indptr"), py::arg("indices"),
          py::arg("x"), py::arg("out") = py::none(), "CSR SpMM max on Ascend 950",
          py::call_guard<ExternalCsrProofBoundary>());
    m.def("spmm_min_csr", &opsgnn::SpmmMinCsr, py::arg("indptr"), py::arg("indices"),
          py::arg("x"), py::arg("out") = py::none(), "CSR SpMM min on Ascend 950",
          py::call_guard<ExternalCsrProofBoundary>());
    m.def("unified_spmm_csr", &opsgnn::UnifiedSpmmCsr, py::arg("indptr"), py::arg("indices"),
          py::arg("x"), py::arg("op") = "copy_lhs", py::arg("reduce") = "sum",
          py::arg("out") = py::none(), py::arg("empty_value") = py::none(),
          "Unified two-dimensional CSR SpMM on Ascend 950",
          py::call_guard<ExternalCsrProofBoundary>());
    m.def("spmm_csr", &opsgnn::SpmmCsr, py::arg("indptr"), py::arg("indices"),
          py::arg("x") = py::none(), py::arg("rhs") = py::none(), py::arg("op") = "copy_lhs",
          py::arg("reduce") = "sum", py::arg("out") = py::none(),
          py::arg("empty_value") = py::none(),
          "Generalized CSR SpMM on Ascend 950", py::call_guard<ExternalCsrProofBoundary>());
}


void BindMatrixExp(py::module_& m)
{
    m.def(
        "matrix_exp",
        [](torch::Tensor a, py::object outObject) {
            torch::Tensor out = outObject.is_none() ? torch::Tensor() : outObject.cast<torch::Tensor>();
            return opsgnn::matrix_exp(a, out);
        },
        py::arg("a"), py::arg("out") = py::none(),
        "Matrix exponential on NPU, aligned with torch.linalg.matrix_exp");
}

void BindArch35Gather(py::module_& m)
{
    m.def("gather_csr", &opsgnn::gather_csr, py::arg("src"), py::arg("indptr"),
          py::arg("out") = py::none(), "Gather CSR (NPU)");
    m.def("segment_max_csr", &opsgnn::segment_max_csr, py::arg("src"), py::arg("indptr"),
          py::arg("optional_out") = torch::Tensor(), "Segment max csr(NPU)");
    BindMatrixExp(m);
    RegisterFps(m);
    m.def("ind2ptr", &opsgnn::ind2ptr, py::arg("ind"), py::arg("M"),
          "Convert sorted row indices to CSR row pointer (NPU), same as torch_sparse.ind2ptr");
    m.def("ptr2ind", &opsgnn::ptr2ind, py::arg("ptr"), py::arg("E"),
          "Convert CSR row pointer to row indices (NPU), same as torch_sparse.ptr2ind");
    BindGatherCoo(m);
    m.def("scatter_forward", &opsgnn::scatter_forward, py::arg("src"), py::arg("index"),
          py::arg("dim"), py::arg("out"), py::arg("reduce"), py::arg("has_out"),
          py::arg("hot_target") = -1, "torch_scatter-compatible forward reduction(NPU)");
}


void BindArch35NeighborSearch(py::module_& m)
{
    m.def("random_walk", &opsgnn::random_walk_npu,
          py::arg("rowptr"), py::arg("col"), py::arg("start"), py::arg("walk_length"),
          py::arg("p") = 1.0, py::arg("q") = 1.0, py::arg("return_edge_indices") = false,
          py::arg("neighbors_sorted") = true,
          "Random walk on a CSR graph (NPU)");
    m.def("radius", &opsgnn::radius_npu, py::arg("x"), py::arg("y"),
          py::arg("ptr_x") = py::none(), py::arg("ptr_y") = py::none(),
          py::arg("r"), py::arg("max_num_neighbors"),
          py::arg("num_workers"), py::arg("ignore_same_index") = false,
          py::arg("stream_handle") = 0,
          "Radius neighbor search on NPU");
    RegisterKnn(m);
    BindGraclusCluster(m);
}


void BindCsrToCoo(py::module_& m)
{
    m.def("csr_to_coo", &opsgnn::CsrToCoo, py::arg("indptr"), py::arg("indices"),
          py::arg("data") = py::none(), py::arg("data_as_order") = false,
          "Convert a CSR matrix into COO form on Ascend 950",
          py::call_guard<py::gil_scoped_release>());
}

void BindArch35(py::module_& m)
{
    m.attr("npu_arch") = "dav-3510";
    BindCsrGetData(m);
    BindCsrGetDataAndIndices(m);
    BindCsrGetRowData(m);
    BindCsrToCoo(m);
    BindSegmentLogSumExp(m);
    m.def("grid_cluster", &opsgnn::grid_cluster_npu,
          py::arg("pos"), py::arg("size"), py::arg("start") = py::none(),
          py::arg("end") = py::none(), "Regular grid clustering on NPU");
    BindTorchSparseSpmm(m);
    BindArch35Spmm(m);
    BindSpmmCsrHetero(m);
    RegisterSpadd(m);
    RegisterSpspmm(m);
    BindCoalesce(m);
    m.def("coo_to_csr", &opsgnn::CooToCsr, py::arg("row"), py::arg("col"), py::arg("num_rows"),
          py::arg("data") = py::none(),
          "Convert a COO edge list to CSR (indptr, indices, data) on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
    BindSegmentCoo(m);
    BindArch35Gather(m);
    BindArch35NeighborSearch(m);
    BindSample(m);
    BindSubgraph(m);
    BindSampleAdj(m);
}
#endif

// csr_get_row_nnz has a native kernel on both architectures, so it is bound
// once here instead of in both architecture entry points.
void BindCsrRowNnz(py::module_& m)
{
    m.def("csr_get_row_nnz", &opsgnn::CsrGetRowNnz, py::arg("indptr"), py::arg("rows"),
          "Per-row entry counts of a CSR matrix on Ascend NPU",
          py::call_guard<py::gil_scoped_release>());
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.doc() = "ops_gnn: NPU extension";
    m.def("has_private_use1_kernel", &opsgnn::HasPrivateUse1Kernel, py::arg("op_name"),
          "True if the operator already has a PrivateUse1 (NPU) kernel, e.g. a pre-existing "
          "third-party registration");
#ifdef OPSGNN_DAV_2201
    ops_gnn::initialize_segment_csr_proof_observer();
#endif
    RegisterSegmentCsr(m);
    // arch22 and arch35 share the scatter_softmax / scatter_log_softmax /
    // scatter_logsumexp / scatter_std / edge_softmax kernels, so they are bound
    // once here instead of in both architecture entry points.
    BindScatterSoftmax(m);
    BindScatterLogSoftmax(m);
    BindScatterLogSumExp(m);
    BindScatterStd(m);
    BindEdgeSoftmax(m);
    // disjoint_union_coo now has a native kernel on both architectures, so the
    // binding is shared like the scatter family above.
    BindDisjointUnionCoo(m);
    BindCsrRowNnz(m);
#ifdef OPSGNN_WITH_EXPERIMENTAL
    m.def_submodule("experimental");
#endif
    RegisterNonDiagMaskCompat(m);
    RegisterIndexSelectCompat(m);
#ifdef OPSGNN_DAV_2201
    BindCsrTranspose(m);
    BindArch22(m);
#else
    BindArch35(m);
    RegisterTorchSparseCompat(m);
#endif
}

#ifndef OPSGNN_DAV_2201
// Keep these direct operators available even when upstream torch_sparse is not
// installed. The upstream namespace is implementation-only: torch_sparse
// remains responsible for defining its own schemas during import.
TORCH_LIBRARY_FRAGMENT(ops_gnn, m) {
    m.def("non_diag_mask(Tensor row, Tensor col, int M, int N, int k) -> Tensor");
    m.def("torch_sparse_random_walk(Tensor rowptr, Tensor col, Tensor start, int walk_length) -> Tensor");
    m.def("torch_sparse_random_walk_with_rand(Tensor rowptr, Tensor col, Tensor start, int walk_length, Tensor rand) -> Tensor");
}

TORCH_LIBRARY_IMPL(ops_gnn, PrivateUse1, m) {
    m.impl("non_diag_mask", &opsgnn::non_diag_mask_npu);
    m.impl("torch_sparse_random_walk", &opsgnn::torch_sparse_random_walk_npu);
    m.impl("torch_sparse_random_walk_with_rand", &opsgnn::torch_sparse_random_walk_with_rand_npu);
}

TORCH_LIBRARY_IMPL(torch_sparse, PrivateUse1, m) {
    m.impl("non_diag_mask", &opsgnn::non_diag_mask_npu);
    m.impl("random_walk", &opsgnn::torch_sparse_random_walk_npu);
}
#endif
