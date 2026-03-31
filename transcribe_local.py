#!/usr/bin/env python3
"""Minimal CLI wrapper for funasr_lite to avoid the current funasr-lite CLI preset mismatch.

Usage:
  python transcribe_local.py input.wav --out out.md --device cpu --scenario "中文会议/普通录音"

Notes:
- Accepts any audio/video input; funasr_lite will try to convert to 16k mono wav via ffmpeg.
- Prints transcript path to stdout for scripting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from funasr_lite.config import DecodeConfig, ModelConfig, ObsConfig, OutputConfig, SCENARIO_PRESETS
from funasr_lite.core import transcribe_file
from funasr_lite.save import save_text


def _stem(p: Path) -> str:
    return p.stem


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("input", help="audio/video file")
    p.add_argument("--out", default="", help="output path (.md/.txt). If omitted, prints transcript")
    p.add_argument("--format", choices=["md", "txt"], default="md")
    p.add_argument("--split-lines", action="store_true")
    p.add_argument("--scenario", default="中文会议/普通录音", choices=sorted(SCENARIO_PRESETS.keys()))
    p.add_argument("--model", default="")
    p.add_argument("--vad", default="")
    p.add_argument("--punc", default="")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--language", default="")
    p.add_argument("--use-itn", action="store_true")
    p.add_argument("--no-itn", action="store_true")
    p.add_argument("--batch-size-s", type=int, default=0)
    p.add_argument("--merge-vad", action="store_true")
    p.add_argument("--no-merge-vad", action="store_true")
    p.add_argument("--merge-length-s", type=int, default=0)
    p.add_argument("--max-single-segment-ms", type=int, default=0)
    p.add_argument("--verbose", action="store_true")

    args = p.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        raise SystemExit(f"Input not found: {inp}")

    # model config (defaults are reasonable)
    model_cfg = ModelConfig(device=None if args.device == "auto" else args.device)
    if args.model:
        model_cfg = ModelConfig(
            model_id=args.model,
            vad_model_id=model_cfg.vad_model_id,
            punc_model_id=model_cfg.punc_model_id,
            device=model_cfg.device,
            disable_update=model_cfg.disable_update,
        )
    if args.vad:
        model_cfg = ModelConfig(
            model_id=model_cfg.model_id,
            vad_model_id=args.vad,
            punc_model_id=model_cfg.punc_model_id,
            device=model_cfg.device,
            disable_update=model_cfg.disable_update,
        )
    if args.punc:
        model_cfg = ModelConfig(
            model_id=model_cfg.model_id,
            vad_model_id=model_cfg.vad_model_id,
            punc_model_id=args.punc,
            device=model_cfg.device,
            disable_update=model_cfg.disable_update,
        )

    # decode config from scenario preset
    preset = SCENARIO_PRESETS[args.scenario]
    decode_cfg = preset.decode

    if args.language:
        decode_cfg = DecodeConfig(**{**decode_cfg.__dict__, "language": args.language})

    if args.use_itn:
        decode_cfg = DecodeConfig(**{**decode_cfg.__dict__, "use_itn": True})
    if args.no_itn:
        decode_cfg = DecodeConfig(**{**decode_cfg.__dict__, "use_itn": False})

    if args.batch_size_s > 0:
        decode_cfg = DecodeConfig(**{**decode_cfg.__dict__, "batch_size_s": int(args.batch_size_s)})

    if args.merge_vad:
        decode_cfg = DecodeConfig(**{**decode_cfg.__dict__, "merge_vad": True})
    if args.no_merge_vad:
        decode_cfg = DecodeConfig(**{**decode_cfg.__dict__, "merge_vad": False})

    if args.merge_length_s > 0:
        decode_cfg = DecodeConfig(**{**decode_cfg.__dict__, "merge_length_s": int(args.merge_length_s)})

    if args.max_single_segment_ms > 0:
        decode_cfg = DecodeConfig(**{**decode_cfg.__dict__, "max_single_segment_ms": int(args.max_single_segment_ms)})

    out_cfg = OutputConfig(fmt=args.format, split_lines=bool(args.split_lines))
    obs_cfg = ObsConfig(verbose=bool(args.verbose))

    result = transcribe_file(
        wav_path=str(inp),
        model_cfg=model_cfg,
        decode_cfg=decode_cfg,
        output_cfg=out_cfg,
        obs_cfg=obs_cfg,
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_text(
            text=result.text,
            out_path=out_path,
            fmt=args.format,
            split_lines=bool(args.split_lines),
            source_name=_stem(inp),
        )
        print(str(out_path))
    else:
        print(result.text)

    if args.verbose:
        print("\n--- META ---")
        print(json.dumps(result.meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
