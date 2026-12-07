/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "csrmm/op_kernel/arch22/csrmm_tiling.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace opsgnn {
namespace {

struct CsrMmCaps {
    uint32_t bandRowsCap;
    uint32_t wspanCap;
    uint32_t bLenCap;
    uint32_t aChunkElems;
    bool feasible;
};

struct CsrMmBand {
    uint32_t row;
    uint32_t wmin;
    uint32_t wmax;
    uint32_t bStart;
    uint32_t bLen;
    uint32_t aStart;
    uint32_t aLen;
    bool isLastSeg;
};

struct CsrMmSegment {
    uint32_t wmin;
    uint32_t wmax;
    uint32_t segStart;
    uint32_t segEnd;
};

// Worst-case UB footprint of the fill pass (the binding one); the count pass
// uses less.
uint64_t CsrMmUbBudget(uint32_t bandRowsCap, uint32_t wspanCap,
                       uint32_t bLenCap, uint32_t aChunkElems, bool isFp16,
                       bool outId64, uint32_t numCols)
{
    const uint32_t outIdBytes = outId64 ? 8 : 4;
    uint64_t total = 0;
    total += static_cast<uint64_t>(4) * (wspanCap + 2);                 // b_indptr window
    total += static_cast<uint64_t>(4) * bLenCap;                        // b_indices
    total += static_cast<uint64_t>(isFp16 ? 6 : 4) * bLenCap;           // b weights + cast
    total += static_cast<uint64_t>(4) * aChunkElems;                    // a_indices
    total += static_cast<uint64_t>(isFp16 ? 6 : 4) * aChunkElems;       // a weights + cast
    total += static_cast<uint64_t>(8) * numCols;                        // marker + values
    total += static_cast<uint64_t>(outIdBytes + (isFp16 ? 2 : 0)) * numCols;  // out staging
    total += static_cast<uint64_t>(outIdBytes) * (bandRowsCap + 1);     // c_indptr window
    total += static_cast<uint64_t>(4) * bandRowsCap;                    // count staging
    return total;
}

// Shrink the design caps until the worst-case kernel buffers fit ubAvailable.
CsrMmCaps ComputeCsrMmCaps(uint32_t ubAvailable, bool isFp16, bool outId64,
                           uint32_t numCols)
{
    CsrMmCaps caps{CSRMM_MAX_ROWS_PER_BAND, CSRMM_MAX_WSPAN,
                   isFp16 ? CSRMM_MAX_BLEN_FP16 : CSRMM_MAX_BLEN,
                   CSRMM_A_CHUNK_ELEMS, true};
    uint32_t guard = 0;
    while (CsrMmUbBudget(caps.bandRowsCap, caps.wspanCap, caps.bLenCap,
                         caps.aChunkElems, isFp16, outId64, numCols) >
           ubAvailable) {
        if (++guard > 64) {
            caps.feasible = false;
            break;
        }
        if (caps.bLenCap > 1024) {
            caps.bLenCap /= 2;
        } else if (caps.wspanCap > 256) {
            caps.wspanCap /= 2;
        } else if (caps.bandRowsCap > 64) {
            caps.bandRowsCap /= 2;
        } else if (caps.aChunkElems > 256) {
            caps.aChunkElems /= 2;
        } else {
            caps.feasible = false;
            break;
        }
    }
    return caps;
}

// Grow one band segment from `seg` while its B window stays within the caps.
void ExtendSegment(uint32_t seg, uint32_t rowEnd,
                   const std::vector<int32_t>& aIndices,
                   const std::vector<int32_t>& bIndptr, const CsrMmCaps& caps,
                   CsrMmSegment* out)
{
    const uint32_t first = static_cast<uint32_t>(aIndices[seg]);
    out->wmin = first;
    out->wmax = first;
    out->segStart = seg;
    out->segEnd = seg;
    while (out->segEnd + 1 < rowEnd) {
        const uint32_t nw = static_cast<uint32_t>(aIndices[out->segEnd + 1]);
        const uint32_t nwmin = std::min(out->wmin, nw);
        const uint32_t nwmax = std::max(out->wmax, nw);
        const uint32_t nbLen = static_cast<uint32_t>(
            bIndptr[nwmax + 1] - bIndptr[nwmin]);
        const uint32_t naLen = out->segEnd - out->segStart + 2;
        if (nwmax - nwmin > caps.wspanCap || nbLen > caps.bLenCap ||
            naLen > caps.aChunkElems) {
            break;
        }
        out->wmin = nwmin;
        out->wmax = nwmax;
        ++out->segEnd;
    }
}

bool SegmentFeasible(const CsrMmSegment& seg,
                     const std::vector<int32_t>& bIndptr,
                     const CsrMmCaps& caps)
{
    const uint32_t bLen = static_cast<uint32_t>(
        bIndptr[seg.wmax + 1] - bIndptr[seg.wmin]);
    return bLen <= caps.bLenCap && seg.wmax - seg.wmin <= caps.wspanCap;
}

// Append the band entries of one output row; false if the row cannot fit.
bool BuildRowBands(uint32_t row, const std::vector<int32_t>& aIndptr,
                   const std::vector<int32_t>& aIndices,
                   const std::vector<int32_t>& bIndptr,
                   const CsrMmCaps& caps, std::vector<CsrMmBand>* bands)
{
    const uint32_t rowStart = static_cast<uint32_t>(aIndptr[row]);
    const uint32_t rowEnd = static_cast<uint32_t>(aIndptr[row + 1]);
    if (rowEnd == rowStart) {
        bands->push_back({row, 0, 0, 0, 0, rowStart, 0, true});
        return true;
    }
    uint32_t seg = rowStart;
    while (seg < rowEnd) {
        CsrMmSegment part;
        ExtendSegment(seg, rowEnd, aIndices, bIndptr, caps, &part);
        if (!SegmentFeasible(part, bIndptr, caps)) {
            return false;
        }
        bands->push_back({row, part.wmin, part.wmax,
                          static_cast<uint32_t>(bIndptr[part.wmin]),
                          static_cast<uint32_t>(bIndptr[part.wmax + 1] -
                                                bIndptr[part.wmin]),
                          part.segStart, part.segEnd - part.segStart + 1,
                          part.segEnd + 1 == rowEnd});
        seg = part.segEnd + 1;
    }
    return true;
}

// Group rows so each block owns whole row groups; a group never exceeds
// bandRowsCap because the device count staging and the C_indptr window are
// sized statically by that cap.
void GroupBandsByRows(uint32_t numRows, uint32_t coreNum,
                      uint32_t bandRowsCap, const std::vector<CsrMmBand>& bands,
                      std::vector<uint32_t>* groupOffsets)
{
    groupOffsets->clear();
    groupOffsets->push_back(0);
    const uint32_t divisor = std::max<uint32_t>(coreNum, 1);
    const uint64_t targetRows =
        (static_cast<uint64_t>(numRows) + divisor - 1) / divisor;
    const uint32_t groupRows = std::max<uint32_t>(
        1, std::min<uint32_t>(
               bandRowsCap,
               static_cast<uint32_t>(std::min<uint64_t>(
                   targetRows, std::numeric_limits<uint32_t>::max()))));
    uint32_t groupStart = 0;
    uint32_t b = 0;
    const uint32_t numBands = static_cast<uint32_t>(bands.size());
    while (b < numBands) {
        const uint32_t rowEnd =
            std::min<uint32_t>(numRows, groupStart + groupRows);
        while (b < numBands && bands[b].row < rowEnd) ++b;
        groupStart = rowEnd;
        groupOffsets->push_back(b);
    }
}

// Build the row-major band table; false when a single row cannot fit the caps.
bool BuildCsrMmBands(const std::vector<int32_t>& aIndptr,
                     const std::vector<int32_t>& aIndices,
                     const std::vector<int32_t>& bIndptr,
                     const CsrMmCaps& caps, uint32_t coreNum,
                     std::vector<CsrMmBand>* bands,
                     std::vector<uint32_t>* groupOffsets)
{
    const uint32_t numRows = static_cast<uint32_t>(aIndptr.size() - 1);
    bands->clear();
    for (uint32_t row = 0; row < numRows; ++row) {
        if (!BuildRowBands(row, aIndptr, aIndices, bIndptr, caps, bands)) {
            return false;
        }
    }
    GroupBandsByRows(numRows, coreNum, caps.bandRowsCap, *bands, groupOffsets);
    return true;
}

}  // namespace
}  // namespace opsgnn
