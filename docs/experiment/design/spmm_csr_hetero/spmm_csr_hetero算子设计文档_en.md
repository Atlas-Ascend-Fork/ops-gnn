# spmm_csr_hetero Design

## 1. Background

Heterogeneous message passing (RGCN, HAN, HGT, multi-relation risk graphs) is
served by DGL's `SpMMCsrHetero`, which runs one CSR sparse-dense aggregation per
relation. The existing `spmm`/`bspmm` only cover a single relation, so a caller
has to loop over relations and pays R host round trips, R kernel launches and R
metadata validations.

`spmm_csr_hetero` concatenates every relation into one set of flat tensors and
aggregates them in a single launch. `spmm_csr_hetero_list` is the thin Python
wrapper with the DGL list style.

## 2. Interface and index convention

```python
ops_gnn.spmm_csr_hetero(
    indptr, indices, x=None, *, rel_ptr, dst_ptr, node_ptr, rel_src_type,
    op="copy_lhs", reduce="sum", out=None, rhs=None, empty_value=None)
```

- `indptr`: per-relation CSR pointers concatenated edge-type major. Relation r
  owns `dst_cnt_r + 1` entries at `indptr[dst_ptr[r] + r : dst_ptr[r+1] + r]`
  and the block is local: its first entry is zero,
  its last entry is the relation's edge count and it is non-decreasing;
- `indices`: source ids **local to the relation's source node type**;
- `rel_ptr`: `R + 1` boundaries of the relation edge windows in `indices`
  (`rel_ptr[-1] == indices.numel()`);
- `dst_ptr`: `R + 1` boundaries, relation r writes
  `out[dst_ptr[r]:dst_ptr[r + 1]]`;
- `node_ptr`: `T + 1` node type row offsets with `node_ptr[-1] == x.size(0)`;
- `rel_src_type`: length R, the source node type of every relation.

The kernel resolves a source row as

```text
indptr_block      = dst_ptr[r] + r
global_source_row = node_ptr[rel_src_type[r]] + indices[e]
global_edge       = rel_ptr[r] + local_edge
```

so the caller never shifts indices and the host work does not grow with R.
`op`/`reduce`/`out`/`empty_value` follow `spmm`; `copy_rhs` passes the edge
features through `rhs` and binary messages use both `x` and `rhs`.

## 3. Host pipeline

1. Validate device, dtype and rank of the features and the six index arrays; all
   index arrays share one dtype.
2. Pack `indptr` with the four small metadata arrays (`rel_ptr`, `dst_ptr`,
   `node_ptr`, `rel_src_type`) into one device round trip, together with the
   global minimum and maximum of the edge ids when those ids are read. The host
   then checks monotonicity, boundary counts and `indptr.numel() == rows + R`.
3. Decide the CSR structure on the host: each relation block starts at zero, ends
   at its edge count and never decreases, and every local id lies inside its
   source node type. One global range decides everything when all source types
   have the same size; otherwise each relation window is reduced on its own and
   those reductions share one round trip. Every failure reports its own reason.
4. Build `SpmmCsrHeteroTiling` from `dst_ptr[-1]`, the feature width and
   `op`/`reduce`, then pass it with the pointers, `indexType` and `dtype`.
5. Issue exactly one `SpmmCsrHeteroLaunch` and return `[rows, F]` (`[rows]` for
   one-dimensional features).

arch22 additionally computes the UB budget and rejects an over-wide feature
axis; for `min`/`max` it uses the cached `CachedHasNan` to decide whether the
scalar repair pass is needed.

## 4. arch22 kernel

- Each block owns a contiguous range of output rows. Rows are ordered by
  relation, so a block keeps one relation cursor and advances it when it crosses
  `dst_ptr[relation + 1]`; the boundaries are not rescanned per row.
- Row `i` of relation r reads
  `indptr[dst_ptr[r] + r + i : dst_ptr[r] + r + i + 1]`.
- Rows are staged into UB: float16 widens to float32, a binary message is
  computed in float32 and rounded once, the reduction accumulates in float32,
  and the output is written back once.
- `sum`/`mean` use vector `Add`, `min`/`max` use vector `Min`/`Max`, and `mean`
  divides by the degree inside the kernel, matching the homogeneous `spmm`
  normalisation point.
- Vector `Min`/`Max` do not propagate NaN, so when `hasNan` is set the kernel
  recomputes messages element by element after the vector pass and repairs the
  accumulator, mirroring the homogeneous kernel.
- Empty relations launch no block work; empty rows write `empty_value` for
  `max`/`min` and zero otherwise.

## 5. arch35 kernel

- One SIMT thread owns one output element `(row, batch, feature)`.
- The thread locates its relation with a binary search over `dst_ptr` (R is
  usually a few dozen), then reads the edge window from `rel_ptr` and the source
  row `node_ptr[rel_src_type[r]] + indices[e]`.
- Messages and the accumulator are float32; a float16 input is rounded once when
  the output is written.
- The `min`/`max` NaN rule is implemented directly in the per-element comparison,
  so no repair pass is required.
- VF argument budget: nine 64-bit pointers use 18 words, and
  `SpmmCsrHeteroTiling` stays within 10 words (40 bytes); a static assertion
  keeps the total within the 28 x 32-bit parameter slots.

## 6. Boundaries and errors

| Case | Behaviour |
| --- | --- |
| R = 1 | Same contract as homogeneous `spmm`; bitwise identical for float32, float16 follows the fp32 accumulation policy |
| Empty relation (`dst_cnt == 0`) | No compute, zero-length output segment |
| Empty row | `sum`/`mean` write 0; `max`/`min` write `empty_value` |
| Duplicate edges | Accumulated in order, not deduplicated |
| `F = 0` | Returns an output with an empty feature axis |
| Non-contiguous inputs | Host materialises `.contiguous()` |
| int32 / int64 | Dispatched as-is, no global narrowing |
| Out-of-range local id, out-of-range `rel_src_type`, non-monotone pointers, wrong block boundary | `RuntimeError` with a specific reason |
| autograd | Forward only, as DGL `gspmm` |

## 7. Tests and performance

- `test/spmm_csr_hetero/arch22` and `arch35` share one `golden.py` and one case
  set: R in {1, 2, 8, 32}, empty relations, empty rows, duplicate edges, F in
  {1, 7, 64}, int32/int64, non-contiguous inputs, the full op x reduce matrix,
  `out` and invalid metadata.
- Precision: float32 `max_abs <= 1e-5`, float16 uses the mixed tolerance, and
  `min`/`max` are compared exactly.
- The performance baseline is a Python loop calling `ops_gnn.spmm` once per
  relation; the report records the segmented kernel's end-to-end time and the
  ratio per platform, never mixed across platforms.
