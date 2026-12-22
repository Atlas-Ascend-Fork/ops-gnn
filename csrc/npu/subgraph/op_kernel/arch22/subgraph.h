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

#include "subgraph_tiling.h"

namespace opsgnn {

// Launch one phase of the arch22 induced-subgraph kernel on `stream`.
void LaunchSubgraph(const void* rowptr, const void* col, const void* nodes, void* mapping,
                    void* out_rowptr, void* out_col, void* out_eid, void* out_count,
                    bool wide_index, const SubgraphTilingData& tiling, uint32_t blocks,
                    aclrtStream stream);

}  // namespace opsgnn
