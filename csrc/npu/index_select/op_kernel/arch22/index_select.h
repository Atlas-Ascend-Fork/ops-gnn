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
#include "index_select_tiling.h"

namespace opsgnn {

// dst[i] = src[index[i]] for a flat source, with data dtype in
// {int32, int64, float32, float64} and index dtype in {int32, int64}.
// Asynchronous on `stream`; returns the launch status.
aclError IndexSelect(void *src, void *idx, void *dst, const IndexSelectTiling &t,
                     uint32_t dataDtype, uint32_t indexDtype, aclrtStream stream);

}  // namespace opsgnn
