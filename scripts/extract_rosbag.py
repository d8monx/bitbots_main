#!/usr/bin/env python3
"""List or extract topics from ROS 1 and ROS 2 rosbag files."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "List topics or extract messages from a ROS 1/ROS 2 rosbag. "
            "Messages are written as one JSON object per line."
        )
    )
    parser.add_argument(
        "-b",
        "--bag",
        "--bag-path",
        "--bag_path",
        dest="bag_path",
        type=Path,
        required=True,
        help="path to a rosbag directory, .bag file, .db3 file, or .mcap file",
    )
    parser.add_argument(
        "-l",
        "--list",
        "--list-topics",
        dest="list_topics",
        action="store_true",
        help="print only the topic names contained in the rosbag and exit",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        "--output_dir",
        type=Path,
        help="directory in which extracted topic data should be written",
    )
    parser.add_argument(
        "-t",
        "--topics",
        nargs="+",
        metavar="TOPIC",
        help="topics to extract (extracts every topic when omitted)",
    )
    return parser.parse_args()


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {
            "numpy_dtype": str(value.dtype),
            "shape": list(value.shape),
            "data_base64": base64.b64encode(value.tobytes()).decode("ascii"),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return base64.b64encode(bytes(value)).decode("ascii")
    if is_dataclass(value):
        return {
            field.name: getattr(value, field.name)
            for field in fields(value)
            if field.name != "__msgtype__"
        }
    if hasattr(value, "_asdict"):
        return {
            key: item
            for key, item in value._asdict().items()
            if key != "__msgtype__"
        }
    raise TypeError(f"Cannot serialize value of type {type(value).__name__}")


def topic_directory_name(topic: str, used_names: set[str]) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "__", topic.strip("/")) or "root"
    if name in used_names:
        digest = hashlib.sha256(topic.encode("utf-8")).hexdigest()[:10]
        name = f"{name}__{digest}"
    used_names.add(name)
    return name


def image_bytes(message: Any) -> tuple[Any, str]:
    encoding = message.encoding.lower()
    width = int(message.width)
    height = int(message.height)
    step = int(message.step)
    payload = np.frombuffer(message.data, dtype=np.uint8)

    bytes_per_pixel = {
        "mono8": 1,
        "8uc1": 1,
        "rgb8": 3,
        "bgr8": 3,
        "rgba8": 4,
        "bgra8": 4,
    }.get(encoding)
    if bytes_per_pixel is None:
        return bytes(message.data), f"_{encoding}.bin"

    row_size = width * bytes_per_pixel
    if row_size == 0 or step < row_size or len(payload) < step * height:
        raise ValueError(
            f"invalid image dimensions: {width}x{height}, step {step}, "
            f"payload length {len(payload)}"
        )

    rows = payload[: step * height].reshape(height, step)
    pixels = rows[:, :row_size].reshape(height, width, bytes_per_pixel)
    if encoding == "bgr8":
        pixels = pixels[:, :, ::-1]
    elif encoding == "bgra8":
        pixels = pixels[:, :, [2, 1, 0, 3]]
    elif encoding == "rgba8":
        pass
    elif bytes_per_pixel == 1:
        pixels = pixels[:, :, 0]

    from PIL import Image

    image = Image.fromarray(pixels)
    return image, ".png"


def compressed_image_bytes(message: Any) -> tuple[bytes, str]:
    image_format = str(message.format).lower()
    if "jpeg" in image_format or "jpg" in image_format:
        extension = ".jpg"
    elif "png" in image_format:
        extension = ".png"
    elif "webp" in image_format:
        extension = ".webp"
    else:
        extension = ".bin"
    return bytes(message.data), extension


def message_without_payload(message: Any) -> Any:
    if not is_dataclass(message):
        return message
    return {
        field.name: getattr(message, field.name)
        for field in fields(message)
        if field.name not in {"data", "__msgtype__"}
    }


def write_message(
    reader: AnyReader,
    connection: Any,
    timestamp: int,
    raw_message: bytes,
    index: int,
    messages_file: Any,
    media_directory: Path,
) -> None:
    message = reader.deserialize(raw_message, connection.msgtype)
    record: dict[str, Any] = {
        "timestamp_ns": timestamp,
        "message_type": connection.msgtype,
    }

    if connection.msgtype == "sensor_msgs/msg/Image":
        image, extension = image_bytes(message)
        file_path = media_directory / f"{index:08d}_{timestamp}{extension}"
        if extension == ".png":
            image.save(file_path)
        else:
            file_path.write_bytes(image)
        record["image_file"] = file_path.name
        record["message"] = message_without_payload(message)
    elif connection.msgtype == "sensor_msgs/msg/CompressedImage":
        image, extension = compressed_image_bytes(message)
        file_path = media_directory / f"{index:08d}_{timestamp}{extension}"
        file_path.write_bytes(image)
        record["image_file"] = file_path.name
        record["message"] = message_without_payload(message)
    else:
        record["message"] = message

    json.dump(record, messages_file, default=json_default, separators=(",", ":"))
    messages_file.write("\n")


def extract_topics(reader: AnyReader, output_dir: Path, topics: Iterable[str]) -> None:
    requested_topics = set(topics)
    available_topics = {connection.topic for connection in reader.connections}
    missing_topics = sorted(requested_topics - available_topics)
    if missing_topics:
        raise ValueError(
            "topics not found in rosbag: " + ", ".join(missing_topics)
        )

    connections = [
        connection
        for connection in reader.connections
        if not requested_topics or connection.topic in requested_topics
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    used_names: set[str] = set()
    output_by_topic = {}
    handles = {}

    try:
        for connection in connections:
            if connection.topic in output_by_topic:
                continue
            topic_dir = output_dir / topic_directory_name(
                connection.topic, used_names
            )
            topic_dir.mkdir(parents=True, exist_ok=True)
            media_dir = topic_dir / "media"
            media_dir.mkdir(exist_ok=True)
            messages_file = (topic_dir / "messages.jsonl").open(
                "w", encoding="utf-8"
            )
            handles[connection.topic] = messages_file
            output_by_topic[connection.topic] = (topic_dir, media_dir, 0)

        message_index_by_topic = {topic: 0 for topic in output_by_topic}
        for connection, timestamp, raw_message in reader.messages(
            connections=connections
        ):
            index = message_index_by_topic[connection.topic]
            _, media_dir, _ = output_by_topic[connection.topic]
            write_message(
                reader,
                connection,
                timestamp,
                raw_message,
                index,
                handles[connection.topic],
                media_dir,
            )
            message_index_by_topic[connection.topic] += 1

        manifest = {
            "bag_path": str(reader.paths[0]),
            "topics": [
                {
                    "name": topic,
                    "directory": str(output_dir_entry[0].relative_to(output_dir)),
                    "message_count": message_index_by_topic[topic],
                }
                for topic, output_dir_entry in output_by_topic.items()
            ],
        }
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        for handle in handles.values():
            handle.close()

    total = sum(message_index_by_topic.values())
    print(f"Extracted {total} messages from {len(output_by_topic)} topics.")


def main() -> int:
    args = parse_args()
    bag_path = args.bag_path.expanduser().resolve()
    if not bag_path.exists():
        print(f"error: rosbag path does not exist: {bag_path}", file=sys.stderr)
        return 2
    if not args.list_topics and args.output_dir is None:
        print(
            "error: --output-dir is required unless --list-topics is used",
            file=sys.stderr,
        )
        return 2

    try:
        with AnyReader(
            [bag_path], default_typestore=get_typestore(Stores.ROS2_JAZZY)
        ) as reader:
            if args.list_topics:
                for topic in sorted(
                    {connection.topic for connection in reader.connections}
                ):
                    print(topic)
                return 0

            extract_topics(reader, args.output_dir.expanduser().resolve(), args.topics or [])
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
