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

#include <acl/acl.h>
#include <cstdint>

namespace opsgnn {

// Six-stage SIMT induced-subgraph launcher for arch35 (Ascend 950).
//
// `thread_rows` selects the row mapping in the count/scatter stages: when the
// graph is sparse (e <= 16 * n) each warp processes 32 rows (one per lane), and
// rows with degree > 16 are handed to the whole warp; otherwise each warp owns
// one row. The flag is encoded as bit 3 of the kernel stage argument.
void LaunchSubgraph(const void* rowptr, const void* col, const void* nodes, void* mapping,
                    void* out_rowptr, void* out_col, void* out_eid, void* out_count,
                    void* sums, uint32_t n, uint32_t q, bool wide_index, bool thread_rows,
                    aclrtStream stream);

}  // namespace opsgnn
