/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch22 (A2/A3) compilation unit for graclus_cluster; kernel and launcher live
// in op_kernel/common/graclus_cluster_kernel.h.
#include "graclus_cluster/op_kernel/common/graclus_cluster_kernel.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/graclus_cluster.cpp must be compiled for dav-2201 (A2/A3)"
#endif
