# coo_to_csr operator design

## Interface

```python
ops_gnn.coo_to_csr(row, col, num_rows, data=None) -> (indptr, indices, data)
```

Groups a COO edge list into CSR, matching DGL `COOToCSR`:

- `row` and `col` are equal-length 1-D `int32`/`int64` tensors, and every `row`
  value lies in `[0, num_rows)`;
- `indptr` has `num_rows + 1` entries; `indices` and `data` have one entry per edge;
- without `data` the output data is the global edge id, otherwise the payload is
  moved with the same permutation;
- edges that share a row keep their input order (stable), duplicates are not
  merged, and empty rows take no slot;
- the result depends on the input alone, not on the AIV count or the banding, and
  is bit-comparable.

`num_rows` is bounded by the `uint32` addressing range; `int32` inputs additionally
require `E <= INT32_MAX`. Row ids are not validated one by one: the host compares
the last `indptr` entry with `E`, so a short count raises `RuntimeError` instead of
writing out of bounds.

## Semantics

The conversion is a stable counting sort on `row`: a row histogram is scanned into
`indptr`, then the edges are placed at their row's next free slot in global edge
order. Both steps only use integer arithmetic and moves, so the output matches the
CPU reference bit for bit.

`row` holds row ids rather than sort keys, so no comparisons and no table of
`num_rows` buckets are needed: the histogram covers only the rows of the current
band and the prefix sum continues from the previous band's last value.

The call is not fully asynchronous: the exclusive scan runs on the host and the
scatter is the last device pass, so the call waits for the device and the caller's
COO arrays stay valid until it returns.

## Host flow

1. validate device, dtype, length and the `num_rows` range; make non-contiguous
   inputs contiguous on the current stream;
2. query the AIV count and the UB capacity and plan one band layout per pass;
3. run the count pass band by band, wait for each band, read the histogram back,
   run the exclusive scan on the host, upload `indptr`;
4. enqueue the scatter pass band by band and synchronise once;
5. return `(indptr, indices, data)`.

The two passes are banded separately because their working sets differ: the count
pass is limited by the per-block UB histogram and the scatter pass by the lane
cursor workspace. Sharing one band would shrink one of them. Each band owns its
own row-split table on the device, so the launches of neighbouring bands never
race on the buffer.

## arch22 kernel (A2/A3, dav-2201)

Both passes stream through `DataCopyPad` into the UB:

- count: every AIV owns one row range, streams the edges in chunks and accumulates
  the matching row ids in a UB histogram; it also publishes the smallest and
  largest row id it saw so the host can check the range ownership;
- scatter: every AIV owns the same row range and walks the edges in global order,
  placing `col`/`data` at the cursor that `indptr` defines. One range is written by
  one AIV, so the order inside a row is stable by construction;
- the band size is set by the UB budget: both the histogram and the scatter cursor
  have to fit.

## arch35 kernel (950, dav-3510)

arch35 runs a SIMT counting sort and does not reuse the arch22 kernel headers. The
shared tiling struct and the launch declarations live in `op_kernel/common/`, and
each architecture implements its own entry points.

### count

- every block owns one disjoint row range of the band; the ranges tile the band;
- the histogram lives in the UB, allocated by `TBuf<VECCALC>` and passed to the SIMT
  vector function by physical address;
- all threads of a block stride by the block's own thread count over the whole edge
  array and accumulate the row ids inside the range with UB atomics;
- the histogram is written back by range, so `counts` is never cleared and no GM
  atomic is used;
- a block owns at most `COO_TO_CSR_SIMT_COUNT_ROWS = 2048` rows: the UB window a SIMT
  vector function can address is much smaller than the whole UB (the per-thread
  stacks take the rest). A 16 KB histogram triggers a device exception, while 8 KB
  is stable;
- when the row count exceeds `2048 × blocks` the host replays the count pass per band
  and scans the prefix sums into `indptr`.

The min/max reduction only exists for the arch22 range check. On arch35 the host
supplies the row split, so the count kernel publishes the empty-range sentinel and
the host skips those entries.

### scatter

- every block owns one disjoint row range; inside a block each lane owns one
  contiguous slice of the edge array;
- a lane first counts its slice per row into a private cursor vector (`laneSplit`
  holds one vector per lane), the lanes then turn those counts into per-lane,
  per-row start slots in lane order, and each lane replays its slice into the final
  CSR slots;
- a row can be hit by several lanes, but the slots are concatenated in lane order,
  which is exactly global edge order, so the row stays stable. The lanes share no
  cursor, so no cross-lane atomic or extra sort is needed;
- the lane workspace is allocated once under `COO_TO_CSR_SIMT_LANE_BYTES = 128 MB`: a
  band holds `128 MB / (32 lanes × sizeof(IdT))` rows, about 524k rows for `int64`.
  Bands scatter one after another on the same stream, so one `32 × rowsPerBand` slab
  is reused by every band; each band clears its own row range first, and the
  workspace size does not grow with the total row count;
- every block filters the whole edge array, so the grid uses the AIV count (64)
  rather than a narrower one: a 16-block scatter measured twice as slow as 64
  blocks.

### Why not global atomics for the count

The count could assign one edge chunk per block and accumulate into a global
histogram with GM atomics: each edge is read once, but the table needs a
`numRows`-sized clear and hot rows contend on the same counter across blocks. That
variant measured 32.8 ms at 100k rows/1M edges and 124 ms at 300k rows/2M edges,
slower than the 20.3 ms and 45.7 ms of the range histogram, so arch35 keeps the
range histogram.

## Complexity and storage

With `E` edges, `R` rows and `c = 2048`:

- the count pass reads about `ceil(R / (c × blocks)) × blocks × E ≈ R × E / c` edges;
- the scatter pass reads the edges `blocks` times per band, with
  `ceil(R / laneRows)` bands;
- the host scan is `O(R)`; the histogram read-back and the `indptr` upload are each
  `O(R)`.

Extra storage: `4R` bytes for `counts`; at most 128 MB of lane cursors in total (32
lanes, `int64`), shared by all bands; `(blocks + 1)` entries of row split per band;
the output is `O(R + E)`. All working buffers are released with the call.

## Tests and compatibility

The tests live in `test/coo_to_csr/{arch22,arch35}/`, each with only `golden.py`,
`test_coo_to_csr.py` and `benchmark_coo_to_csr.py`. The golden is an independent CPU
implementation (stable `argsort` + `bincount`) that does not import `ops_gnn`.

The three arch35 files only re-export the arch22 modules: the contract and the
reference are architecture independent, so the cases and the measurement loop are
shared and the two platforms cannot drift apart.

Coverage: empty input, one row, one edge, an all-equal-row case with many
duplicates, monotonic and reversed row ids, a wide table with few edges, band
boundaries (multiples of 2048 and both sides), int32/int64, `data` present and
absent, non-contiguous inputs, output metadata, determinism, a high empty-row
ratio, an out-of-range row id, and argument validation.

On the 950 (`Ascend950DT_9582`, CANN 9.2.1, torch 2.9.1+cpu) all 44 functional
cases pass; each benchmark run takes 10 samples and the table is the median of 4
runs:

| rows | edges | ops-gnn (ms) | torch composition (ms) |
| ---: | ---: | ---: | ---: |
| 10,000 | 100,000 | 3.12 | 0.30 |
| 100,000 | 1,000,000 | 20.39 | 0.72 |
| 300,000 | 2,000,000 | 45.35 | 1.07 |
| 1,000,000 | 5,000,000 | 250.06 | 2.76 |

The torch composition is the equivalent `scatter_add_` + `cumsum` + stable
`argsort` + `gather` chain. This host has no DGL installation, so the two DGL
columns print `-`; the 1M-row/5M-edge case is instead checked bit for bit against
the CPU golden (`indptr`, `indices` and `data` all agree). The composition wins
because int stable sort runs on the AiCpu on the 950 and needs one pass over the
edges, while both passes here rescan the edges per block: that is the price of the
row-range split, which buys no GM atomics, no clear and a stable result.

The arch22 numbers were collected on an A2 (910B3): 568.8 ms for 1M rows/5M edges
against 3530.6 ms for the native DGL conversion on the same host. The two platforms
are measured and reported separately, never mixed.

Not covered: graph objects and the `row_sorted`/`col_sorted` flags (not tracked, the
caller keeps them), backward (integer indices have no gradient).
