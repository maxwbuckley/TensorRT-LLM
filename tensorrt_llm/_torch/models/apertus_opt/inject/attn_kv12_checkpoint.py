# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Checkpoint guard for kv12's calibration table (``plans/attn/kv12d_base.json``).

kv12 stores K/V in a lossless 12-bit format whose exponent windows (per layer, KV
head and K/V) were calibrated offline on Apertus-v1.5-8B's real-text K/V
histograms. The format stays lossless for any data (escapes, wide halves and the
spill pool take whatever does not fit), but on another checkpoint the windows can
be wrong enough to raise the wide/spill rates, and spill exhaustion makes the
engine stop (kv12 fails closed rather than lose data). So the checkpoint is
checked when the model is built: the sha256 of its ``config.json`` must be the
calibrated checkpoint's.

Env:
- ``APERTUS_KV12_ALLOW_OTHER_CHECKPOINT=1``: warn instead of raising on a
  different (or unverifiable) checkpoint.
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

from tensorrt_llm.logger import logger

from . import patch_is_active

# config.json of swiss-ai/Apertus-v1.5-8B, the checkpoint kv12d_base.json / kv12_base.json were calibrated on.
CALIBRATED_CONFIG_SHA256 = "391963f8b992c8445f68123306c8fb4aff1df62ddb5477989efd5cd2d491b686"
CALIBRATED_MODEL = "swiss-ai/Apertus-v1.5-8B"

_state = {"installed": False, "init": None, "checks": []}


def _config_path(model_config):
    name = getattr(model_config.pretrained_config, "_name_or_path", None)
    if not name:
        return None
    path = Path(str(name)).expanduser()
    path = path / "config.json" if path.is_dir() else path
    return path if path.is_file() else None


def check_checkpoint(model_config) -> dict:
    path = _config_path(model_config)
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path is not None else None
    result = {"config": str(path) if path else None, "config_sha256": digest,
              "matches": digest == CALIBRATED_CONFIG_SHA256}
    _state["checks"].append(result)
    if result["matches"]:
        return result
    what = (f"checkpoint config {path} has sha256 {digest[:12]}" if path is not None
            else "the checkpoint's config.json could not be located")
    message = (f"kv12: {what}, but the kv12 calibration table is specific to {CALIBRATED_MODEL} "
               f"(config sha256 {CALIBRATED_CONFIG_SHA256[:12]}). The format stays lossless, but the spill pool "
               "may run out (kv12 then stops the engine). Set APERTUS_KV12_ALLOW_OTHER_CHECKPOINT=1 to run anyway.")
    if os.environ.get("APERTUS_KV12_ALLOW_OTHER_CHECKPOINT") == "1":
        logger.warning(message)
        return result
    raise RuntimeError(message)


def install():
    if _state["installed"]:
        return
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel

    original_init = ApertusModel.__init__

    @functools.wraps(original_init)
    def init(model, model_config):
        check_checkpoint(model_config)
        original_init(model, model_config)

    ApertusModel.__init__ = init
    _state.update(installed=True, init=init)


def status():
    return {"installed": _state["installed"], "calibrated_model": CALIBRATED_MODEL,
            "calibrated_config_sha256": CALIBRATED_CONFIG_SHA256, "checks": list(_state["checks"])}


def assert_ready(*, require_hits=False):
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel

    if not _state["installed"]:
        raise RuntimeError("attn_kv12_checkpoint: not installed")
    if not patch_is_active(ApertusModel.__init__, _state["init"]):
        raise RuntimeError("attn_kv12_checkpoint: ApertusModel.__init__ patch replaced")
    if not _state["checks"]:
        raise RuntimeError("attn_kv12_checkpoint: no Apertus model was built after install")


def prebuild():
    """Nothing to compile."""
