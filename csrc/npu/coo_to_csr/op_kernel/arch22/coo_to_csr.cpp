/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch22 (A2/A3) compilation unit of COO -> CSR. The two passes use DataCopyPad,
// queue cycles and scalar GetValue/SetValue; arch35 has its own SIMT counting
// sort under op_kernel/arch35, so this build only compiles dav-2201.
#include "coo_to_csr/op_kernel/arch22/coo_to_csr_kernel.h"

#include "coo_to_csr/op_kernel/common/coo_to_csr_launch.h"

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
                   uint32_t* rowSplit, void* /*laneSplit*/, CooToCsrTilingData tiling)
{
    coo_to_csr_scatter_int32<<<blocks, nullptr, stream>>>(const_cast<int32_t*>(row), const_cast<int32_t*>(col),
                                                          const_cast<int32_t*>(data), const_cast<int32_t*>(indptr),
                                                          outIndices, outData, rowSplit, tiling);
}

void LaunchScatter(int64_t /*tag*/, uint32_t blocks, aclrtStream stream, const int64_t* row, const int64_t* col,
                   const int64_t* data, const int64_t* indptr, int64_t* outIndices, int64_t* outData,
                   uint32_t* rowSplit, void* /*laneSplit*/, CooToCsrTilingData tiling)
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
                     const IdT* indptr, IdT* outIndices, IdT* outData, uint32_t* rowSplit, void* laneSplit,
                     CooToCsrTilingData tiling)
{
    LaunchScatter(IdT{}, blocks, stream, row, col, data, indptr, outIndices, outData, rowSplit, laneSplit, tiling);
}

}  // namespace opsgnn

// The explicit instantiation list is shared with arch35; see the header.
#include "coo_to_csr/op_kernel/common/coo_to_csr_instantiate.h"

