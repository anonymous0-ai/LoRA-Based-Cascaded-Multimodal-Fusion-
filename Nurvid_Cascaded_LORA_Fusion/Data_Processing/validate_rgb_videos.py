import argparse
import json
import os
from pathlib import Path

import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="Validate RGB video decodability for NurViD.")
    parser.add_argument("--video-dir", required=True, help="Directory containing RGB .mp4 videos.")
    parser.add_argument(
        "--annotations-file",
        default=None,
        help="Optional NurViD annotation json. If set, only annotated video ids are checked.",
    )
    parser.add_argument(
        "--sample-frames",
        type=int,
        default=16,
        help="Number of uniformly sampled frames to decode per video.",
    )
    parser.add_argument(
        "--min-success-ratio",
        type=float,
        default=0.75,
        help="Minimum sampled-frame decode success ratio required to mark a video as valid.",
    )
    parser.add_argument(
        "--output-json",
        default="video_validation_report.json",
        help="Path to write the full validation report json.",
    )
    parser.add_argument(
        "--blacklist-txt",
        default="corrupt_video_ids.txt",
        help="Path to write one corrupt video id per line.",
    )
    return parser.parse_args()


def load_candidate_ids(video_dir, annotations_file=None):
    video_dir = Path(video_dir)
    disk_ids = {path.stem for path in video_dir.glob("*.mp4")}
    if not annotations_file:
        return sorted(disk_ids)

    with open(annotations_file, "r") as f:
        annotations = json.load(f)

    annotated_ids = set(annotations.keys())
    return sorted(disk_ids & annotated_ids)


def sample_frame_indices(total_frames, sample_frames):
    if total_frames <= 0:
        return []
    if total_frames <= sample_frames:
        return list(range(total_frames))
    return [int(idx * (total_frames - 1) / (sample_frames - 1)) for idx in range(sample_frames)]


def validate_video(video_path, sample_frames, min_success_ratio):
    cap = cv2.VideoCapture(str(video_path))
    opened = cap.isOpened()
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    result = {
        "video_id": video_path.stem,
        "path": str(video_path),
        "opened": bool(opened),
        "fps": float(fps) if fps else 0.0,
        "total_frames": int(total_frames),
        "decoded_frames": 0,
        "attempted_frames": 0,
        "success_ratio": 0.0,
        "status": "valid",
        "reason": "",
    }

    if not opened:
        result["status"] = "corrupt"
        result["reason"] = "video_capture_not_opened"
        cap.release()
        return result

    if not fps or fps <= 0 or total_frames <= 0:
        result["status"] = "corrupt"
        result["reason"] = "invalid_metadata"
        cap.release()
        return result

    frame_indices = sample_frame_indices(total_frames, sample_frames)
    result["attempted_frames"] = len(frame_indices)

    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        if frame.size == 0:
            continue
        result["decoded_frames"] += 1

    cap.release()

    if result["attempted_frames"] > 0:
        result["success_ratio"] = result["decoded_frames"] / result["attempted_frames"]

    if result["decoded_frames"] == 0:
        result["status"] = "corrupt"
        result["reason"] = "no_sampled_frames_decoded"
    elif result["success_ratio"] < min_success_ratio:
        result["status"] = "corrupt"
        result["reason"] = f"decode_success_ratio_below_threshold:{result['success_ratio']:.3f}"

    return result


def main():
    args = parse_args()
    candidate_ids = load_candidate_ids(args.video_dir, args.annotations_file)
    video_dir = Path(args.video_dir)

    results = []
    corrupt_ids = []

    for index, video_id in enumerate(candidate_ids, start=1):
        video_path = video_dir / f"{video_id}.mp4"
        result = validate_video(video_path, args.sample_frames, args.min_success_ratio)
        results.append(result)
        if result["status"] != "valid":
            corrupt_ids.append(video_id)

        if index % 50 == 0 or index == len(candidate_ids):
            print(
                f"checked {index}/{len(candidate_ids)} | "
                f"corrupt so far: {len(corrupt_ids)}"
            )

    summary = {
        "video_dir": str(video_dir),
        "annotations_file": args.annotations_file,
        "num_checked": len(candidate_ids),
        "num_corrupt": len(corrupt_ids),
        "percent_corrupt": (100.0 * len(corrupt_ids) / len(candidate_ids)) if candidate_ids else 0.0,
        "sample_frames": args.sample_frames,
        "min_success_ratio": args.min_success_ratio,
        "corrupt_ids": corrupt_ids,
        "results": results,
    }

    with open(args.output_json, "w") as f:
        json.dump(summary, f, indent=2)

    with open(args.blacklist_txt, "w") as f:
        for video_id in corrupt_ids:
            f.write(f"{video_id}\n")

    print("\nValidation summary")
    print(f"checked videos: {summary['num_checked']}")
    print(f"corrupt videos: {summary['num_corrupt']}")
    print(f"percent corrupt: {summary['percent_corrupt']:.2f}%")
    print(f"json report: {args.output_json}")
    print(f"blacklist: {args.blacklist_txt}")


if __name__ == "__main__":
    main()
