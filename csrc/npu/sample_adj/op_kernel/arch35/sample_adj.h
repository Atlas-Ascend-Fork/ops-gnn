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

#include "sample_adj/op_kernel/common/sample_adj_tiling.h"

namespace opsgnn {

void LaunchSampleAdjA35(const void* rowptr, const void* col, const void* idx,
                        void* row_len, void* out_rowptr, void* out_col, void* out_eid,
                        void* n_id, void* tmp_target, void* tmp_eid, void* map, void* seed_idx,
                        void* scratch, void* stats, const SampleAdjTilingData& tiling,
                        bool wide_index, uint32_t blocks, aclrtStream stream);

}  // namespace opsgnn
