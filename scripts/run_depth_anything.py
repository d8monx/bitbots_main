#!/usr/bin/env python3
"""Run a Depth Anything V3 ONNX export on a directory of images."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import imageio.v2 as imageio
import numpy as np
import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OrtFail
from PIL import Image


IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class UserError(Exception):
    """An invalid invocation or unusable input."""


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a Depth Anything V3 ONNX model on images and write a GIF, MP4, "
            "or a directory containing 16-bit depth PNGs and float32 NPY files."
        )
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        "--frames-dir",
        dest="input_dir",
        type=Path,
        required=True,
        help="directory containing frames (searched recursively)",
    )
    parser.add_argument(
        "-n",
        "--num-frames",
        type=positive_int,
        help="maximum number of frames to analyze; omitted means all selected frames",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="output .gif/.mp4 file, or a directory for depth PNG/NPY files",
    )
    parser.add_argument(
        "-s",
        "--skip",
        type=positive_int,
        default=1,
        help="analyze one in every N frames (default: 1, every frame)",
    )
    parser.add_argument(
        "-m",
        "--model",
        required=True,
        help="model directory name, for example depth-anything-v3-small",
    )
    parser.add_argument(
        "--input-size",
        type=positive_int,
        default=518,
        help="square ONNX preprocessing size (default: 518)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="playback rate for GIF/MP4 output (default: 10)",
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="ONNX Runtime execution provider (default: auto)",
    )
    parser.add_argument(
        "--models-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def natural_sort_key(path: Path) -> list[tuple[int, Any]]:
    return [
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", str(path))
    ]


def find_frames(input_dir: Path, excluded_dir: Path | None = None) -> list[Path]:
    if not input_dir.exists():
        raise UserError(f"input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise UserError(f"input path is not a directory: {input_dir}")
    frames = sorted(
        (
            path
            for path in input_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            and (
                excluded_dir is None
                or not path.resolve().is_relative_to(excluded_dir)
            )
        ),
        key=natural_sort_key,
    )
    if not frames:
        raise UserError(f"no supported image files found in: {input_dir}")
    return frames


def select_frames(frames: Sequence[Path], skip: int, count: int | None) -> list[Path]:
    selected = list(frames[::skip])
    return selected[:count] if count is not None else selected


def resolve_model(model_name: str, models_root: Path) -> Path:
    if Path(model_name).name != model_name:
        raise UserError("model must be a directory name, not a path")

    model_dir = (models_root / model_name).resolve()
    models_root = models_root.resolve()
    if model_dir.parent != models_root or not model_dir.is_dir():
        available = sorted(
            path.name
            for path in models_root.glob("depth-anything-v3-*")
            if path.is_dir()
        )
        suffix = f"; available: {', '.join(available)}" if available else ""
        raise UserError(f"unknown model {model_name!r}{suffix}")

    model_path = model_dir / "onnx" / "model.onnx"
    if not model_path.is_file():
        raise UserError(f"model file does not exist: {model_path}")
    with model_path.open("rb") as model_file:
        prefix = model_file.read(120)
    if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise UserError(
            f"{model_path} is a Git LFS pointer. Download the model files with "
            f"`git -C {model_dir} lfs pull`."
        )
    external_data_path = model_path.with_name("model.onnx_data")
    if external_data_path.exists() and external_data_path.stat().st_size == 0:
        raise UserError(
            f"external model weights are empty: {external_data_path}. "
            "Re-download the model.onnx_data file completely before running inference."
        )
    return model_path


def execution_providers(provider: str) -> list[str]:
    available = set(ort.get_available_providers())
    if provider == "cpu":
        if "CPUExecutionProvider" not in available:
            raise UserError("ONNX Runtime CPUExecutionProvider is unavailable")
        return ["CPUExecutionProvider"]
    if provider == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise UserError(
                "CUDAExecutionProvider is unavailable; install an ONNX Runtime "
                "CUDA build and a compatible CUDA environment"
            )
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def open_rgb_image(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.float32)
    except OSError as error:
        raise UserError(f"cannot read image {path}: {error}") from error


def preprocess(image_rgb: np.ndarray, size: int) -> np.ndarray:
    resized = np.asarray(
        Image.fromarray(image_rgb.astype(np.uint8)).resize(
            (size, size), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    normalized = (resized / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    channels_first = np.transpose(normalized, (2, 0, 1))
    return channels_first[np.newaxis, np.newaxis, ...].astype(np.float32)


def resize_depth(depth: np.ndarray, width: int, height: int) -> np.ndarray:
    resized = Image.fromarray(depth.astype(np.float32)).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    return np.asarray(resized, dtype=np.float32)


def depth_to_color(depth: np.ndarray) -> np.ndarray:
    finite = np.isfinite(depth)
    if not finite.any():
        raise UserError("model produced a depth map containing no finite values")
    minimum = float(depth[finite].min())
    maximum = float(depth[finite].max())
    if math.isclose(minimum, maximum):
        normalized = np.zeros(depth.shape, dtype=np.uint8)
    else:
        scaled = (depth - minimum) / (maximum - minimum)
        normalized = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)

    gray = normalized
    # A compact perceptual colormap without introducing an OpenCV dependency.
    red = np.clip(1.15 * gray - 10, 0, 255)
    green = np.clip(255 - np.abs(gray.astype(np.int16) - 80) * 2.2, 0, 255)
    blue = np.clip(255 - gray * 1.55, 0, 255)
    return np.stack((red, green, blue), axis=-1).astype(np.uint8)


def infer_depth(
    session: ort.InferenceSession, image_rgb: np.ndarray, input_size: int
) -> np.ndarray:
    model_input = session.get_inputs()
    if len(model_input) != 1:
        raise UserError(
            f"expected one ONNX input, but model declares {len(model_input)}"
        )

    output_names = {output.name for output in session.get_outputs()}
    if "predicted_depth" not in output_names:
        raise UserError("ONNX model does not expose the predicted_depth output")

    result = session.run(
        ["predicted_depth"], {model_input[0].name: preprocess(image_rgb, input_size)}
    )[0]
    depth = np.asarray(result, dtype=np.float32).squeeze()
    if depth.ndim != 2:
        raise UserError(f"unexpected predicted_depth shape: {result.shape}")
    return resize_depth(depth, image_rgb.shape[1], image_rgb.shape[0])


def analyze(
    frames: Sequence[Path], session: ort.InferenceSession, input_size: int
) -> list[np.ndarray]:
    predictions = []
    total = len(frames)
    for index, path in enumerate(frames, start=1):
        print(f"[{index}/{total}] {path}")
        image_rgb = open_rgb_image(path)
        predictions.append(infer_depth(session, image_rgb, input_size))
    return predictions


def depth_to_uint16(depth: np.ndarray) -> np.ndarray:
    finite = np.isfinite(depth)
    if not finite.any():
        raise UserError("model produced a depth map containing no finite values")
    minimum = float(depth[finite].min())
    maximum = float(depth[finite].max())
    if math.isclose(minimum, maximum):
        return np.zeros(depth.shape, dtype=np.uint16)
    scaled = (depth - minimum) / (maximum - minimum)
    return np.clip(scaled * 65535.0, 0, 65535).astype(np.uint16)


def write_png_directory(
    output_dir: Path, frames: Sequence[Path], depths: Sequence[np.ndarray]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_frames = []
    for index, (source_path, depth) in enumerate(zip(frames, depths)):
        stem = f"{index:08d}_{source_path.stem}"
        png_name = f"{stem}_depth.png"
        raw_name = f"{stem}_depth.npy"
        Image.fromarray(depth_to_uint16(depth)).save(output_dir / png_name)
        np.save(output_dir / raw_name, depth)
        finite_depth = depth[np.isfinite(depth)]
        manifest_frames.append(
            {
                "index": index,
                "source": str(source_path),
                "depth_png": png_name,
                "raw_depth_npy": raw_name,
                "shape": list(depth.shape),
                "minimum": float(finite_depth.min()),
                "maximum": float(finite_depth.max()),
            }
        )
    (output_dir / "manifest.json").write_text(
        json.dumps({"frames": manifest_frames}, indent=2) + "\n",
        encoding="utf-8",
    )


def write_animation(
    output_path: Path, depths: Sequence[np.ndarray], fps: float, output_format: str
) -> None:
    colored_depths = [depth_to_color(depth) for depth in depths]
    target_size = (colored_depths[0].shape[1], colored_depths[0].shape[0])
    if output_format == "mp4":
        target_size = (target_size[0] - target_size[0] % 2, target_size[1] - target_size[1] % 2)
        if min(target_size) < 2:
            raise UserError("source frames are too small to encode as MP4")
    colored_depths = [
        frame
        if (frame.shape[1], frame.shape[0]) == target_size
        else np.asarray(
            Image.fromarray(frame).resize(target_size, Image.Resampling.BILINEAR)
        )
        for frame in colored_depths
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "gif":
        writer = imageio.get_writer(output_path, mode="I", fps=fps, loop=0)
    else:
        writer = imageio.get_writer(
            output_path,
            fps=fps,
            codec="libx264",
            format="FFMPEG",
            macro_block_size=None,
            pixelformat="yuv420p",
        )
    with writer:
        for frame in colored_depths:
            writer.append_data(frame)


def output_format(output: Path) -> str:
    suffix = output.suffix.lower()
    if suffix in {".gif", ".mp4"}:
        return suffix[1:]
    if suffix:
        raise UserError(
            f"unsupported output extension {suffix!r}; use .gif, .mp4, or a directory"
        )
    return "png"


def validate_fps(fps: float) -> None:
    if not math.isfinite(fps) or fps <= 0:
        raise UserError("--fps must be a finite number greater than zero")


def main() -> int:
    args = parse_args()
    try:
        validate_fps(args.fps)
        format_name = output_format(args.output)
        output = args.output.expanduser().resolve()
        output_dir = output if format_name == "png" else None
        frames = find_frames(args.input_dir.expanduser().resolve(), output_dir)
        selected_frames = select_frames(frames, args.skip, args.num_frames)
        model_path = resolve_model(args.model, args.models_root.expanduser())

        print(
            f"Selected {len(selected_frames)} of {len(frames)} frames "
            f"(one in every {args.skip})."
        )
        print(f"Loading {model_path}...")
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=execution_providers(args.provider),
        )
        depths = analyze(selected_frames, session, args.input_size)

        if format_name == "png":
            write_png_directory(output, selected_frames, depths)
        else:
            write_animation(output, depths, args.fps, format_name)
        print(f"Saved depth output to {output}")
    except (OSError, RuntimeError, ValueError, UserError, OrtFail) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
