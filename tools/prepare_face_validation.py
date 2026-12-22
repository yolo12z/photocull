"""Prepare an offline face-validation manifest from root/identity/image files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".pgm", ".webp", ".tif", ".tiff"}


def prepare_manifest(root, output, per_identity=4, source_url=None):
    root = Path(root).resolve()
    output = Path(output).resolve()
    if per_identity < 1:
        raise ValueError("--per-identity must be at least 1")
    if not root.is_dir():
        raise ValueError(f"Image root is not a directory: {root}")

    identities = sorted((path for path in root.iterdir() if path.is_dir()),
                        key=lambda path: path.name)
    if not identities:
        raise ValueError(f"No identity directories found in {root}")

    samples = []
    seen = {}
    for identity in identities:
        images = sorted((path for path in identity.iterdir()
                         if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
                        key=lambda path: path.name)
        if len(images) < per_identity:
            raise ValueError(
                f"Identity {identity.name!r} has {len(images)} images; "
                f"at least {per_identity} required"
            )

        hashes = {}
        for image in images:
            digest = hashlib.sha256()
            with image.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            sha256 = digest.hexdigest()
            if sha256 in seen:
                raise ValueError(f"Duplicate image content: {seen[sha256]} and {image}")
            seen[sha256] = image
            hashes[image] = sha256

        # 整数等距取样包含首尾，重复运行的结果保持一致。
        indices = ([0] if per_identity == 1 else
                   [i * (len(images) - 1) // (per_identity - 1)
                    for i in range(per_identity)])
        for index in indices:
            image = images[index]
            # Windows 跨盘符无法表示相对路径；已有验收入口也支持绝对路径。
            sample_path = (image.as_posix() if image.anchor.lower() != output.anchor.lower()
                           else Path(os.path.relpath(image, output.parent)).as_posix())
            samples.append({
                "path": sample_path,
                "identity": identity.name,
                "sha256": hashes[image],
            })

    description = (
        "Offline original images from identity directories; selected by filename "
        f"with deterministic equal spacing ({per_identity} per identity). "
        "No detection-based filtering or image transformations."
    )
    if source_url:
        description += f" Source: {source_url}"
    payload = {"description": description, "samples": samples}
    if source_url:
        payload["source_url"] = source_url
    # 完成全部身份与候选照片校验后才写入清单。
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialized, encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Offline dataset: root/identity/image")
    parser.add_argument("--output", type=Path, required=True, help="Output manifest JSON")
    parser.add_argument("--per-identity", type=int, default=4,
                        help="Original photos per identity (default: 4)")
    parser.add_argument("--source-url", help="Optional dataset source URL (no download)")
    args = parser.parse_args(argv)
    try:
        payload = prepare_manifest(args.root, args.output, args.per_identity, args.source_url)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {len(payload['samples'])} samples to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
