/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch22 (A2/A3) compilation unit of COO -> CSR. The two passes only use
// primitives with identical semantics on dav-2201 and dav-3510 -- DataCopyPad,
// queue cycles and scalar GetValue/SetValue -- so both architectures compile the
// same kernel header. This build only compiles the dav-2201 variant.
#include "coo_to_csr/op_kernel/arch22/coo_to_csr_kernel.h"

#include "coo_to_csr/op_kernel/arch22/coo_to_csr.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/coo_to_csr.cpp must be compiled for dav-2201 (A2/A3)"
#endif

namespace opsgnn {

namespace {

void LaunchCount(int32_t /*tag*/, uint32_t blocks, aclrtStream stream, const int32_t* row, uint32_t* counts,
                 uint32_t* reduces, uint32_t* rowSplit, CooToCsrTilingData tiling)
{
    coo_to_csr_count_int32<<<blocks, nullptr, stream>>>(const_cast<int32_t*>(row), counts, reduces, rowSplit, tiling);
}

void LaunchCount(int64_t /*tag*/, uint32_t blocks, aclrtStream stream, const int64_t* row, uint32_t* counts,
                 uint32_t* reduces, uint32_t* rowSplit, CooToCsrTilingData tiling)
{
    coo_to_csr_count_int64<<<blocks, nullptr, stream>>>(const_cast<int64_t*>(row), counts, reduces, rowSplit, tiling);
}

void LaunchScatter(int32_t /*tag*/, uint32_t blocks, aclrtStream stream, const int32_t* row, const int32_t* col,
                   const int32_t* data, const int32_t* indptr, int32_t* outIndices, int32_t* outData,
                   uint32_t* rowSplit, CooToCsrTilingData tiling)
{
    coo_to_csr_scatter_int32<<<blocks, nullptr, stream>>>(const_cast<int32_t*>(row), const_cast<int32_t*>(col),
                                                          const_cast<int32_t*>(data), const_cast<int32_t*>(indptr),
                                                          outIndices, outData, rowSplit, tiling);
}

void LaunchScatter(int64_t /*tag*/, uint32_t blocks, aclrtStream stream, const int64_t* row, const int64_t* col,
                   const int64_t* data, const int64_t* indptr, int64_t* outIndices, int64_t* outData,
                   uint32_t* rowSplit, CooToCsrTilingData tiling)
{
    coo_to_csr_scatter_int64<<<blocks, nullptr, stream>>>(const_cast<int64_t*>(row), const_cast<int64_t*>(col),
                                                          const_cast<int64_t*>(data), const_cast<int64_t*>(indptr),
                                                          outIndices, outData, rowSplit, tiling);
}

}  // namespace

template <typename IdT>
void CooToCsrCount(uint32_t blocks, aclrtStream stream, const IdT* row, uint32_t* counts, uint32_t* reduces,
                   uint32_t* rowSplit, CooToCsrTilingData tiling)
{
    LaunchCount(IdT{}, blocks, stream, row, counts, reduces, rowSplit, tiling);
}

template <typename IdT>
void CooToCsrScatter(uint32_t blocks, aclrtStream stream, const IdT* row, const IdT* col, const IdT* data,
                     const IdT* indptr, IdT* outIndices, IdT* outData, uint32_t* rowSplit, CooToCsrTilingData tiling)
{
    LaunchScatter(IdT{}, blocks, stream, row, col, data, indptr, outIndices, outData, rowSplit, tiling);
}

template void CooToCsrCount<int32_t>(uint32_t, aclrtStream, const int32_t*, uint32_t*, uint32_t*, uint32_t*,
                                     CooToCsrTilingData);
template void CooToCsrCount<int64_t>(uint32_t, aclrtStream, const int64_t*, uint32_t*, uint32_t*, uint32_t*,
                                     CooToCsrTilingData);
template void CooToCsrScatter<int32_t>(uint32_t, aclrtStream, const int32_t*, const int32_t*, const int32_t*,
                                       const int32_t*, int32_t*, int32_t*, uint32_t*, CooToCsrTilingData);
template void CooToCsrScatter<int64_t>(uint32_t, aclrtStream, const int64_t*, const int64_t*, const int64_t*,
                                       const int64_t*, int64_t*, int64_t*, uint32_t*, CooToCsrTilingData);

}  // namespace opsgnn
