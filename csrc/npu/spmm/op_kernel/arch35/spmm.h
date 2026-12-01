/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Launcher of the arch35 SpMM kernel; the host pipeline schedules one pass.
#pragma once
#include <acl/acl.h>
#include <cstdint>

#include "spmm_tiling.h"

namespace opsgnn {

// Schedule one arch35 SpMM pass on ``stream``. ``fp32`` selects the element type
// of both feature tensors and the output; ``small`` selects the int32 index
// instantiation when every flattened offset fits int32. A null lhs or rhs is
// allowed for the message modes that do not read it.
aclError SpmmCsrLaunch(uint32_t blocks, void* stream, const void* lhs, const void* rhs,
                       void* out, const void* ptr, const void* col, SpmmCsrShape shape,
                       bool fp32, bool small);

}  // namespace opsgnn
