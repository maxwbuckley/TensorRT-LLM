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
"""Patch entries. Each module implements ``install()``, ``status()`` and
``assert_ready(*, require_hits=False)``; see the parent package docstring."""


def patch_is_active(current, installed):
    """Accept cooperative functools.wraps chains; reject a replaced patch."""
    seen = set()
    while current is not None and id(current) not in seen:
        if current is installed:
            return True
        seen.add(id(current))
        current = getattr(current, "__wrapped__", None)
    return False
