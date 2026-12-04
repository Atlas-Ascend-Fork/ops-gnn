/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_COO_TO_CSR_INSTANTIATE_H
#define OPS_GNN_COO_TO_CSR_INSTANTIATE_H

// Explicit instantiations of the count/scatter entry points. arch22 and arch35
// define the same two templates, and the build compiles exactly one architecture
// unit, so the instantiation list lives here and both units include it after
// their definitions. This keeps the two build lines from duplicating the list.

namespace opsgnn {

template void CooToCsrCount<int32_t>(uint32_t, aclrtStream, const int32_t*, uint32_t*, uint32_t*, uint32_t*,
                                     CooToCsrTilingData);
template void CooToCsrCount<int64_t>(uint32_t, aclrtStream, const int64_t*, uint32_t*, uint32_t*, uint32_t*,
                                     CooToCsrTilingData);
template void CooToCsrScatter<int32_t>(uint32_t, aclrtStream, const int32_t*, const int32_t*, const int32_t*,
                                       const int32_t*, int32_t*, int32_t*, uint32_t*, void*, CooToCsrTilingData);
template void CooToCsrScatter<int64_t>(uint32_t, aclrtStream, const int64_t*, const int64_t*, const int64_t*,
                                       const int64_t*, int64_t*, int64_t*, uint32_t*, void*, CooToCsrTilingData);

}  // namespace opsgnn

#endif  // OPS_GNN_COO_TO_CSR_INSTANTIATE_H
