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
"""CLI: `python -m tensorrt_llm._torch.models.apertus_opt {list,prebuild} [feature ...]`.

``prebuild`` compiles every kernel the named features (or raw entries) use, on the
CPU, into the JIT cache, so engine startup only loads them.
"""

import argparse
import importlib
import os

from . import _ENTRY_PACKAGE, FEATURES, _jit, _load_features


def _entries(names):
    """Entries to build, applying each named feature's env defaults first, as
    ``install_from_env`` does, so kernels are built for the recipe's settings."""
    _load_features()
    entries = []
    for name in names:
        if name in FEATURES:
            for key, value in FEATURES[name].env_defaults.items():
                os.environ.setdefault(key, value)
            group = FEATURES[name].entries
        else:
            group = (name,)
        entries.extend(e for e in group if e not in entries)
    return entries


def main():
    parser = argparse.ArgumentParser(prog="python -m tensorrt_llm._torch.models.apertus_opt")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list features and their entries")
    build = sub.add_parser("prebuild", help="compile the kernels of features or entries")
    build.add_argument("names", nargs="+")
    args = parser.parse_args()
    if args.command == "list":
        _load_features()
        for feature in FEATURES.values():
            print(f"{feature.name}: {feature.description}")
            print(f"    entries: {', '.join(feature.entries)}")
        return
    _jit.install_kbench_alias()
    for entry in _entries(args.names):
        module = importlib.import_module(f"{_ENTRY_PACKAGE}.{entry}")
        prebuild = getattr(module, "prebuild", None)
        if prebuild is None:
            print(f"{entry}: no kernels")
            continue
        prebuild()
        print(f"{entry}: built")
    print(f"cache: {_jit.extension_dir()}")


if __name__ == "__main__":
    main()
