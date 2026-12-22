# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import torch

if getattr(torch.distributed, "all_gather_single", None) is not None:
    torch.distributed.all_gather_into_tensor = torch.distributed.all_gather_single
