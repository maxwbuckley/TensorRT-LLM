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
"""Offline c12w encoder and archive verifiers (CPU only; never initializes CUDA).

Pack a checkpoint (format ``apertus-c12w-v3-mma-registers``, ~151 s and 11 GB
for Apertus-v1.5-8B; resumable through per-tensor receipts)::

    python -m tensorrt_llm._torch.models.apertus_opt.c12w_pack \
        --model ~/models/swiss-ai/Apertus-v1.5-8B --out /path/to/c12w-archive

Every chunk of every tensor is decoded again and compared bit for bit while
packing (ApertusBench ``agents/c12w/pack_model.py --mma-layout``). Afterwards
the command re-reads the serialized files (``verify_mma_archive``) and checks
the fused QKV bindings against the checkpoint (``check_archive``); limit both
with ``--verify-layers`` / ``--verify-tensors`` or skip with ``--no-verify``.

Re-verify an existing archive::

    python -m tensorrt_llm._torch.models.apertus_opt.c12w_pack --verify-only \
        --model <ckpt> --out <archive> [--verify-layers 0 31]

Then run with ``TRTLLM_APERTUS_C12W_ARCHIVE=<archive>`` and, for a new
archive, ``TRTLLM_APERTUS_C12W_MANIFEST_SHA256=<printed sha>``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def _load_mma_codec(pack_model) -> None:
    # As the original __main__ did for --mma-layout.
    codec_path = pack_model.CODEC.with_name("codec_mma.py")
    spec = importlib.util.spec_from_file_location(codec_path.stem, codec_path)
    codec = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = codec
    spec.loader.exec_module(codec)
    pack_model.CODEC = codec_path
    pack_model.codec = codec


def _pack(model: Path, out: Path) -> dict:
    from .c12w import pack_model

    _load_mma_codec(pack_model)
    pack_model.MODEL = model
    return pack_model.run(out)


def _verify(model: Path, out: Path, layers, tensors, report_dir) -> None:
    from .c12w import check_archive, verify_mma_archive
    from .c12w.archive import sha

    manifest = json.loads((out / "manifest.json").read_text())
    names = None
    if layers is not None or tensors is not None:
        names = set(tensors or ())
        for record in manifest["records"]:
            key = record["tensor"]
            if key == "lm_head.weight" and layers is not None and "head" in layers:
                names.add(key)
            elif ".layers." in key and layers is not None:
                if int(key.split(".layers.")[1].split(".")[0]) in [
                    x for x in layers if x != "head"
                ]:
                    names.add(key)
    report = None if report_dir is None else report_dir / "serialized-proof.json"
    verify_mma_archive.run(out, report, names)
    qkv_layers = None if layers is None else {x for x in layers if x != "head"}
    binding = None if report_dir is None else report_dir / "binding-proof.json"
    check_archive.main(out, model, binding, sha(out / "manifest.json"), qkv_layers)


def _layers(values):
    return [v if v == "head" else int(v) for v in values]


_CHILD = "_TRTLLM_APERTUS_C12W_PACK_CHILD"
# Importing tensorrt_llm initializes CUDA, and the encoder's receipts record
# (and pack_model/check_archive assert) that CUDA was never initialized. The
# CLI therefore re-runs itself in a child that sees only this package's files.
_BOOTSTRAP = """
import sys, types
from pathlib import Path
pkg = Path(sys.argv[1])
names = ["tensorrt_llm", "tensorrt_llm._torch", "tensorrt_llm._torch.models",
         "tensorrt_llm._torch.models.apertus_opt"]
for depth, name in enumerate(names):
    module = types.ModuleType(name)
    module.__path__ = [str(pkg if depth == len(names) - 1 else pkg.parents[len(names) - 2 - depth])]
    sys.modules[name] = module
from tensorrt_llm._torch.models.apertus_opt import c12w_pack
c12w_pack.main(sys.argv[2:])
"""


def main(argv=None) -> None:
    import os
    import subprocess

    argv = sys.argv[1:] if argv is None else list(argv)
    if os.environ.get(_CHILD) != "1":
        env = dict(os.environ, **{_CHILD: "1", "CUDA_VISIBLE_DEVICES": ""})
        package = Path(__file__).resolve().parent
        raise SystemExit(
            subprocess.call([sys.executable, "-c", _BOOTSTRAP, str(package), *argv], env=env)
        )
    parser = argparse.ArgumentParser(
        prog="python -m tensorrt_llm._torch.models.apertus_opt.c12w_pack",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", type=Path, help="HF checkpoint directory (BF16 safetensors)")
    parser.add_argument("--out", type=Path, help="archive directory (created/resumed)")
    parser.add_argument(
        "--verify-only", action="store_true", help="do not pack; verify an existing archive"
    )
    parser.add_argument("--no-verify", action="store_true", help="skip the post-pack verifiers")
    parser.add_argument(
        "--verify-layers",
        nargs="+",
        metavar="L",
        help="verify only these decoder layers (and 'head' for lm_head)",
    )
    parser.add_argument(
        "--verify-tensors", nargs="+", metavar="NAME", help="also verify these tensors"
    )
    parser.add_argument("--report-dir", type=Path, help="write the verifier JSON reports here")
    parser.add_argument(
        "--prove-codec",
        action="store_true",
        help="only run the exhaustive codec proof (all 65,536 BF16 codes, several windows)",
    )
    args = parser.parse_args(argv)
    import torch

    assert not torch.cuda.is_initialized()
    if args.prove_codec:
        from .c12w import pack_model

        _load_mma_codec(pack_model)
        pack_model.prove_codec()
        print("codec proof PASS:", pack_model.codec.FORMAT)
        return
    if args.model is None or args.out is None:
        parser.error("--model and --out are required")
    model, out = args.model.expanduser(), args.out.expanduser()
    if not args.verify_only:
        _pack(model, out)
    if not args.no_verify:
        layers = None if args.verify_layers is None else _layers(args.verify_layers)
        if args.report_dir is not None:
            args.report_dir.mkdir(parents=True, exist_ok=True)
        _verify(model, out, layers, args.verify_tensors, args.report_dir)
    from .c12w.archive import EXPECTED_MANIFEST_SHA256, sha

    digest = sha(out / "manifest.json")
    print(f"archive: {out}\nmanifest sha256: {digest}")
    if digest != EXPECTED_MANIFEST_SHA256:
        print(
            f"export TRTLLM_APERTUS_C12W_ARCHIVE={out} TRTLLM_APERTUS_C12W_MANIFEST_SHA256={digest}"
        )
    else:
        print(f"export TRTLLM_APERTUS_C12W_ARCHIVE={out}  # the measured archive")


if __name__ == "__main__":
    main()
