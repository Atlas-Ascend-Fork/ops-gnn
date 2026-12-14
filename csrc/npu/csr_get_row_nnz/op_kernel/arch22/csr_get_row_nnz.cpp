/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_get_row_nnz/op_kernel/arch22/csr_get_row_nnz_kernel.h"
#include "csr_get_row_nnz/op_kernel/common/csr_get_row_nnz_launch.h"

#include <type_traits>

OPSGNN_DEFINE_CSR_GET_ROW_NNZ_KERNEL(int32_t, csr_get_row_nnz_int32)
OPSGNN_DEFINE_CSR_GET_ROW_NNZ_KERNEL(int64_t, csr_get_row_nnz_int64)

namespace opsgnn {

template <typename IdxT>
void LaunchCsrGetRowNnz(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                        const IdxT* rows, IdxT* out, uint32_t count, uint32_t numRows)
{
    if constexpr (std::is_same<IdxT, int32_t>::value) {
        csr_get_row_nnz_int32<<<blocks, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(const_cast<IdxT*>(indptr)),
            reinterpret_cast<uint8_t*>(const_cast<IdxT*>(rows)), reinterpret_cast<uint8_t*>(out),
            count, numRows);
    } else {
        csr_get_row_nnz_int64<<<blocks, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(const_cast<IdxT*>(indptr)),
            reinterpret_cast<uint8_t*>(const_cast<IdxT*>(rows)), reinterpret_cast<uint8_t*>(out),
            count, numRows);
    }
}

template void LaunchCsrGetRowNnz<int32_t>(uint32_t, aclrtStream, const int32_t*,
                                          const int32_t*, int32_t*, uint32_t, uint32_t);
template void LaunchCsrGetRowNnz<int64_t>(uint32_t, aclrtStream, const int64_t*,
                                          const int64_t*, int64_t*, uint32_t, uint32_t);

}  // namespace opsgnn
