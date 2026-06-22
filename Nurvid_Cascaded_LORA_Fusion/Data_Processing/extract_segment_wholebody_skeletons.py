import argparse
import json
import os
from pathlib import Path

import cv2
import mmcv
import numpy as np
from mmengine.registry import init_default_scope
from mmpose.apis import init_model, inference_topdown
from ultralytics import YOLO


DEFAULT_POSE_CFG = "mmpose/configs/wholebody_2d_keypoint/topdown_heatmap/coco-wholebody/td-hm_hrnet-w48_dark-8xb32-210e_coco-wholebody-384x288.py"
DEFAULT_POSE_CKPT = "https://download.openmmlab.com/mmpose/top_down/hrnet/hrnet_w48_coco_wholebody_384x288_dark-f5726563_20200918.pth"


def parse_args():
    parser = argparse.ArgumentParser(description="Extract MMpose whole-body skeletons for NurViD action segments.")
    parser.add_argument("--annotations-file", required=True, help="Path to NurViD annotations json.")
    parser.add_argument("--video-dir", required=True, help="Directory containing NurViD .mp4 videos.")
    parser.add_argument("--output-dir", required=True, help="Directory to save per-segment skeleton .npz files.")
    parser.add_argument("--device", default="cpu", help="Inference device for YOLO/MMPose, e.g. cpu or cuda:0.")
    parser.add_argument("--yolo-weights", required=True, help="Path to YOLO weights file used for person tracking.")
    parser.add_argument("--pose-cfg", default=DEFAULT_POSE_CFG, help="Path to MMPose config file.")
    parser.add_argument("--pose-ckpt", default=DEFAULT_POSE_CKPT, help="Path or URL to MMPose checkpoint.")
    parser.add_argument(
        "--yolo-tracker",
        default="",
        help="Optional Ultralytics tracker config override. Leave empty to use YOLO's default tracker.",
    )
    parser.add_argument("--bbox-thr", type=float, default=0.30, help="Person detection threshold.")
    parser.add_argument("--num-frames", type=int, default=16, help="Number of uniformly sampled frames per segment.")
    parser.add_argument("--min-valid-frames", type=int, default=4, help="Minimum frames with a detected person to keep a segment.")
    parser.add_argument("--max-persons", type=int, default=4, help="Maximum number of people to keep per segment.")
    parser.add_argument("--limit-videos", type=int, default=0, help="Optional limit on number of videos to process.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip segment files that already exist.")
    parser.add_argument("--manifest-json", default="skeleton_manifest.json", help="Summary json output path.")
    return parser.parse_args()


def to_numpy(x):
    if hasattr(x, "cpu"):
        return x.cpu().numpy()
    return np.asarray(x)


def format_segment_id(video_id, start_time, end_time):
    return f"{video_id}_{start_time:.2f}_{end_time:.2f}".replace(".", "p")


def sample_frame_indices(start_frame, end_frame, num_frames):
    if end_frame < start_frame:
        return []
    if end_frame == start_frame:
        return [start_frame] * num_frames
    return [
        int(start_frame + (end_frame - start_frame) * idx / max(num_frames - 1, 1))
        for idx in range(num_frames)
    ]


def track_person_bboxes(yolo_model, frame_bgr, bbox_thr, tracker_name):
    track_kwargs = {
        "source": frame_bgr,
        "persist": True,
        "classes": [0],
        "conf": bbox_thr,
        "verbose": False,
    }
    if tracker_name:
        track_kwargs["tracker"] = tracker_name

    result = yolo_model.track(**track_kwargs)[0]

    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.xyxy is None or len(boxes.xyxy) == 0:
        return []

    xyxy = to_numpy(boxes.xyxy)
    conf = to_numpy(boxes.conf) if boxes.conf is not None else np.ones((len(xyxy),), dtype=np.float32)
    track_ids = to_numpy(boxes.id).astype(np.int64) if boxes.id is not None else -np.ones((len(xyxy),), dtype=np.int64)

    tracked = []
    for idx in range(len(xyxy)):
        tracked.append(
            {
                "track_id": int(track_ids[idx]),
                "bbox": np.concatenate([xyxy[idx], [conf[idx]]]).astype(np.float32),
            }
        )
    return tracked


def extract_poses(pose_model, frame_rgb, tracked_people):
    if not tracked_people:
        return []

    bboxes_xyxy = np.asarray([person["bbox"][:4] for person in tracked_people], dtype=np.float32)
    init_default_scope("mmpose")
    pose_results = inference_topdown(pose_model, frame_rgb, bboxes_xyxy, bbox_format="xyxy")
    poses = []
    for idx, sample in enumerate(pose_results):
        inst = sample.pred_instances
        keypoints = to_numpy(inst.keypoints)[0]
        keypoint_scores = to_numpy(inst.keypoint_scores)[0]
        poses.append(
            {
                "track_id": tracked_people[idx]["track_id"],
                "bbox": tracked_people[idx]["bbox"].astype(np.float32),
                "pose": np.concatenate([keypoints, keypoint_scores[:, None]], axis=1).astype(np.float32),
            }
        )
    return poses


def process_segment(yolo_model, pose_model, video_path, start_time, end_time, num_frames, bbox_thr, max_persons, tracker_name):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or fps <= 0 or total_frames <= 0:
        cap.release()
        return None, 0

    start_frame = max(0, int(start_time * fps))
    end_frame = min(total_frames - 1, int(end_time * fps))
    frame_indices = sample_frame_indices(start_frame, end_frame, num_frames)

    per_frame_detections = []
    track_stats = {}

    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            per_frame_detections.append([])
            continue

        tracked_people = track_person_bboxes(yolo_model, frame_bgr, bbox_thr, tracker_name)
        frame_rgb = mmcv.bgr2rgb(frame_bgr)
        detections = extract_poses(pose_model, frame_rgb, tracked_people)
        per_frame_detections.append(detections)
        for det in detections:
            track_id = det["track_id"]
            if track_id < 0:
                continue
            if track_id not in track_stats:
                track_stats[track_id] = {
                    "track_id": track_id,
                    "valid_frames": 0,
                }
            track_stats[track_id]["valid_frames"] += 1

    cap.release()

    if not track_stats:
        return None, 0

    tracks = sorted(track_stats.values(), key=lambda track: track["valid_frames"], reverse=True)[:max_persons]
    num_tracks = len(tracks)
    first_pose = None
    for detections in per_frame_detections:
        if detections:
            first_pose = detections[0]["pose"]
            break
    if first_pose is None:
        return None, 0

    num_keypoints = first_pose.shape[0]
    skeleton_array = np.zeros((len(per_frame_detections), num_tracks, num_keypoints, 3), dtype=np.float32)
    bbox_array = np.zeros((len(per_frame_detections), num_tracks, 5), dtype=np.float32)
    valid_frames_per_track = [0] * num_tracks
    last_pose_per_track = [None] * num_tracks
    last_bbox_per_track = [None] * num_tracks
    output_track_ids = [track["track_id"] for track in tracks]

    for frame_idx, detections in enumerate(per_frame_detections):
        track_map = {det["track_id"]: det for det in detections}

        for out_idx, track_id in enumerate(output_track_ids):
            det = track_map.get(track_id)
            if det is not None:
                skeleton_array[frame_idx, out_idx] = det["pose"]
                bbox_array[frame_idx, out_idx] = det["bbox"]
                last_pose_per_track[out_idx] = det["pose"]
                last_bbox_per_track[out_idx] = det["bbox"]
                valid_frames_per_track[out_idx] += 1
            elif last_pose_per_track[out_idx] is not None:
                skeleton_array[frame_idx, out_idx] = last_pose_per_track[out_idx]
                bbox_array[frame_idx, out_idx] = last_bbox_per_track[out_idx]

    valid_count = max(valid_frames_per_track) if valid_frames_per_track else 0
    return (skeleton_array, bbox_array, valid_frames_per_track, output_track_ids), valid_count


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.annotations_file, "r") as f:
        annotations = json.load(f)

    video_ids = sorted(annotations.keys())
    if args.limit_videos > 0:
        video_ids = video_ids[: args.limit_videos]

    yolo_model = YOLO(args.yolo_weights)
    init_default_scope("mmpose")
    pose_model = init_model(args.pose_cfg, args.pose_ckpt, device=args.device)

    dataset_meta = pose_model.dataset_meta
    if "keypoint_id2name" in dataset_meta:
        keypoint_names = [dataset_meta["keypoint_id2name"][i] for i in range(dataset_meta["num_keypoints"])]
    elif "keypoint_name" in dataset_meta:
        keypoint_names = list(dataset_meta["keypoint_name"])
    else:
        keypoint_names = None

    manifest = {
        "annotations_file": args.annotations_file,
        "video_dir": args.video_dir,
        "output_dir": str(output_dir),
        "device": args.device,
        "yolo_weights": args.yolo_weights,
        "yolo_tracker": args.yolo_tracker,
        "pose_cfg": args.pose_cfg,
        "pose_ckpt": args.pose_ckpt,
        "num_frames": args.num_frames,
        "bbox_thr": args.bbox_thr,
        "min_valid_frames": args.min_valid_frames,
        "max_persons": args.max_persons,
        "num_videos_considered": len(video_ids),
        "num_segments_saved": 0,
        "num_segments_skipped": 0,
        "segments": [],
        "keypoint_names": keypoint_names,
    }

    for video_index, video_id in enumerate(video_ids, start=1):
        video_path = Path(args.video_dir) / f"{video_id}.mp4"
        if not video_path.exists():
            continue

        video_info = annotations[video_id]
        for ann in video_info.get("annotations", []):
            segment = ann.get("segment")
            action_id = ann.get("actionID")
            if not segment or len(segment) != 2 or action_id is None:
                continue

            start_time, end_time = float(segment[0]), float(segment[1])
            segment_id = format_segment_id(video_id, start_time, end_time)
            output_path = output_dir / f"{segment_id}.npz"

            if args.skip_existing and output_path.exists():
                manifest["segments"].append(
                    {
                        "segment_id": segment_id,
                        "video_id": video_id,
                        "status": "skipped_existing",
                        "action_id": int(action_id),
                        "file": str(output_path),
                    }
                )
                continue

            segment_payload, valid_frames = process_segment(
                yolo_model,
                pose_model,
                video_path,
                start_time,
                end_time,
                args.num_frames,
                args.bbox_thr,
                args.max_persons,
                args.yolo_tracker,
            )

            if segment_payload is None or valid_frames < args.min_valid_frames:
                manifest["num_segments_skipped"] += 1
                manifest["segments"].append(
                    {
                        "segment_id": segment_id,
                        "video_id": video_id,
                        "status": "insufficient_pose_frames",
                        "action_id": int(action_id),
                        "valid_frames": int(valid_frames),
                    }
                )
                continue

            skeleton_array, bbox_array, valid_frames_per_track, track_ids = segment_payload
            np.savez_compressed(
                output_path,
                keypoints=skeleton_array,  # [T, M, K, 3] where channels are x, y, score
                bboxes=bbox_array,         # [T, M, 5] where columns are x1, y1, x2, y2, score
                video_id=video_id,
                action_id=int(action_id) - 1,
                start_time=start_time,
                end_time=end_time,
                valid_frames=int(valid_frames),
                valid_frames_per_track=np.asarray(valid_frames_per_track, dtype=np.int32),
                track_ids=np.asarray(track_ids, dtype=np.int64),
            )
            manifest["num_segments_saved"] += 1
            manifest["segments"].append(
                {
                    "segment_id": segment_id,
                    "video_id": video_id,
                    "status": "saved",
                    "action_id": int(action_id),
                    "valid_frames": int(valid_frames),
                    "valid_frames_per_track": valid_frames_per_track,
                    "track_ids": track_ids,
                    "file": str(output_path),
                }
            )

        if video_index % 10 == 0 or video_index == len(video_ids):
            print(
                f"processed videos: {video_index}/{len(video_ids)} | "
                f"saved segments: {manifest['num_segments_saved']} | "
                f"skipped segments: {manifest['num_segments_skipped']}"
            )

    with open(args.manifest_json, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\nDone")
    print(f"saved segments: {manifest['num_segments_saved']}")
    print(f"skipped segments: {manifest['num_segments_skipped']}")
    print(f"manifest: {args.manifest_json}")


if __name__ == "__main__":
    main()
