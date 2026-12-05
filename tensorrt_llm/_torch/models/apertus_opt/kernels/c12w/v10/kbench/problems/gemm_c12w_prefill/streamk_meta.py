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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w_prefill/streamk_meta.py
"""Pure CPU precomputation of the accepted BF16 stream-K work order."""


def build(m, n, k, bm, bn, bk, sms, group_m=16):
    nm, nn, iters = (m + bm - 1) // bm, (n + bn - 1) // bn, (k + bk - 1) // bk
    tiles = nm * nn
    grid = min(sms, max(1, tiles * iters // 8))
    if grid > tiles and iters < 16:
        grid = tiles
    q, r = divmod(tiles, grid)
    dp = tiles if r == 0 else max(0, (q - 1) * grid)
    sk = (tiles - dp) * iters
    work, segments = [], {}
    for c in range(grid):
        items = [(tile, 0, iters) for tile in range(c, dp, grid)]
        lo, hi = sk * c // grid, sk * (c + 1) // grid
        if hi > lo:
            t0, t1 = lo // iters, (hi - 1) // iters
            middle = list(range(t0 + bool(lo % iters), t1 + 1 - bool(hi % iters)))
            order = ([t1] if hi % iters else []) + middle + ([t0] if lo % iters else [])
            if t0 == t1:
                order = [t0]
            items += [(dp + t, max(lo, t * iters) - t * iters, min(hi, (t + 1) * iters) - t * iters) for t in order]
        work.append(items)
        for tile, begin, end in items:
            segments.setdefault(tile, []).append((c, begin, end))
    maximum = max(len(items) for items in work)
    result = []
    for c, items in enumerate(work):
        rows = [[len(items), 0, 0, 0, 0, 0, 0, 0]]
        for tile, begin, end in items:
            group, rem = divmod(tile, group_m * nn)
            first_m = group * group_m
            gm = min(group_m, nm - first_m)
            mb, nb = first_m + rem % gm, rem // gm
            first = -1
            if begin and end == iters:
                previous = [p for p, _, e in segments[tile] if e < iters]
                first = min(previous)
                assert previous == list(range(first, c))
            rows.append([mb, nb, begin, end, first, tile, 0, 0])
        rows += [[0] * 8 for _ in range(maximum - len(items))]
        result.append(rows)
    return result
