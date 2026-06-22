# NurViD Cascaded LoRA Fusion

This directory contains the NurViD-specific preprocessing, unimodal training, and fusion training scripts.

All commands below assume the server workspace:

```bash
conda activate openmm-cuda-env
export CUDA_VISIBLE_DEVICES=1
cd ~/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion
```

GPU note:
- `CUDA_VISIBLE_DEVICES=1` pins runs to the physical `cuda:1` GPU.
- After setting that variable, most PyTorch scripts will see that GPU as local `cuda:0`.
- Keep this export active in the shell before starting training jobs.

Current path settings come from [config.py](/Users/divyamereddy/Library/CloudStorage/Box-Box/Department%20Data%20Folder/Low-Rank-Cascaded-Multimodal-Fusion-main/Nurvid_Cascaded_LORA_Fusion/config.py):

```python
ANNOTATIONS_FILE=/home/mereddd/Nurvid_fusion_work/data/NurViD_annotations.json
VIDEO_DIR=/home/mereddd/Nurvid_fusion_work/data/
TEXT_DIR=/home/mereddd/Nurvid_fusion_work/data/segment_text/
SKELETON_DIR=/home/mereddd/Nurvid_fusion_work/data/segment_skeletons/
STTR_PRETRAINED_WEIGHTS=/home/mereddd/Nurvid_fusion_work/ST-TR/checkpoint_ST-TR/ntu60_xsub_spatial.pt
```

## Preprocessing

### 0. Copy required local files to the server
Some runs depend on local files that are not installed automatically on the server, especially the MMPose config tree.

Create the target directories on the server:

```bash
mkdir -p ~/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/mmpose/configs/wholebody_2d_keypoint/topdown_heatmap/coco-wholebody
mkdir -p ~/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/mmpose/configs/_base_
```

From your local machine, copy the needed MMPose config files:

```bash
scp "/Users/divyamereddy/Documents/Vanderbilt/OELELab/EcoJourney/Activity_Recognition/RTMPose_based/mmpose/configs/_base_/default_runtime.py" mereddd@hyper13.isis.vanderbilt.edu:~/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/mmpose/configs/_base_/
scp "/Users/divyamereddy/Documents/Vanderbilt/OELELab/EcoJourney/Activity_Recognition/RTMPose_based/mmpose/configs/wholebody_2d_keypoint/topdown_heatmap/coco-wholebody/td-hm_hrnet-w48_dark-8xb32-210e_coco-wholebody-384x288.py" mereddd@hyper13.isis.vanderbilt.edu:~/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/mmpose/configs/wholebody_2d_keypoint/topdown_heatmap/coco-wholebody/

scp "/Users/divyamereddy/Documents/Vanderbilt/OELELab/EcoJourney/Activity_Recognition/RTMPose_based/mmpose/configs/wholebody_2d_keypoint/topdown_heatmap/coco-wholebody/td-hm_hrnet-w48_dark-8xb32-210e_coco-wholebody-384x288.py" mereddd@hyper13.isis.vanderbilt.edu:~/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/mmpose/configs/wholebody_2d_keypoint/topdown_heatmap/coco-wholebody/


scp "/Users/divyamereddy/Library/CloudStorage/Box-Box/Department Data Folder/Low-Rank-Cascaded-Multimodal-Fusion-main/Nurvid_Cascaded_LORA_Fusion/Data_Processing/extract_segment_wholebody_skeletons.py" mereddd@hyper13.isis.vanderbilt.edu:~/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/Data_Processing/
```
Copy the current project script itself when needed:

```bash
scp "/Users/divyamereddy/Library/CloudStorage/Box-Box/Department Data Folder/Low-Rank-Cascaded-Multimodal-Fusion-main/Nurvid_Cascaded_LORA_Fusion/Data_Processing/extract_segment_wholebody_skeletons.py" mereddd@hyper13.isis.vanderbilt.edu:~/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/Data_Processing/
```

If you already downloaded the MMPose checkpoint locally and want to avoid runtime download, copy it too:

```bash
scp "/absolute/local/path/hrnet_w48_coco_wholebody_384x288_dark-f5726563_20200918.pth" mereddd@hyper13.isis.vanderbilt.edu:~/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/mmpose/
```

### 1. Segment audio to text
Generates one transcript `.txt` per annotated NurViD segment.

```bash
nohup python Data_Processing/segment_audio_to_text.py \
  --annotations-file /home/mereddd/Nurvid_fusion_work/data/NurViD_annotations.json \
  --video-dir /home/mereddd/Nurvid_fusion_work/data \
  --output-dir /home/mereddd/Nurvid_fusion_work/data/segment_text \
  > nohup_segment_audio_to_text.out 2>&1 &

```

Monitor:

```bash
tail -f nohup_segment_audio_to_text.out
``` 

Optional limit for a smaller run:

```bash
# nohup python Data_Processing/segment_audio_to_text.py \
#   --annotations-file /home/mereddd/Nurvid_fusion_work/data/NurViD_annotations.json \
#   --video-dir /home/mereddd/Nurvid_fusion_work/data \
#   --output-dir /home/mereddd/Nurvid_fusion_work/data/segment_text \
#   --limit 100 \
#   > nohup_segment_audio_to_text_limited.out 2>&1 &
```

### 2. Extract whole-body skeletons
Uses YOLO for person detection/tracking and MMPose for whole-body keypoints.

Before running this, make sure these exist on the server:
- YOLO weights, for example `/home/mereddd/Nurvid_fusion_work/yolov8n.pt`
- MMPose config file, for example:
  `/home/mereddd/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/mmpose/configs/wholebody_2d_keypoint/topdown_heatmap/coco-wholebody/td-hm_hrnet-w48_dark-8xb32-210e_coco-wholebody-384x288.py`

Run:

```bash
nohup python Data_Processing/extract_segment_wholebody_skeletons.py \
  --annotations-file /home/mereddd/Nurvid_fusion_work/data/NurViD_annotations.json \
  --video-dir /home/mereddd/Nurvid_fusion_work/data \
  --output-dir /home/mereddd/Nurvid_fusion_work/data/segment_skeletons \
  --yolo-weights /home/mereddd/Nurvid_fusion_work/yolov8n.pt \
  --pose-cfg /home/mereddd/Nurvid_fusion_work/Nurvid_Cascaded_LORA_Fusion/mmpose/configs/wholebody_2d_keypoint/topdown_heatmap/coco-wholebody/td-hm_hrnet-w48_dark-8xb32-210e_coco-wholebody-384x288.py \
  --pose-ckpt https://download.openmmlab.com/mmpose/top_down/hrnet/hrnet_w48_coco_wholebody_384x288_dark-f5726563_20200918.pth \
  --device cuda:0 \
  --num-frames 16 \
  --max-persons 4 \
  --min-valid-frames 4 \
  --bbox-thr 0.30 \
  --skip-existing \
  --manifest-json skeleton_manifest.json \
  > nohup_segment_skeletons.out 2>&1 &
```

Monitor:

```bash
tail -f nohup_segment_skeletons.out
```

### 3. Optional RGB video validation
Checks which source videos are decodable and logs likely-corrupt files.

```bash
nohup python Data_Processing/validate_rgb_videos.py \
  --video-dir /home/mereddd/Nurvid_fusion_work/data \
  --annotations-file /home/mereddd/Nurvid_fusion_work/data/NurViD_annotations.json \
  --sample-frames 16 \
  --min-success-ratio 0.75 \
  --output-json video_validation_report.json \
  --blacklist-txt corrupt_video_ids.txt \
  > nohup_validate_videos.out 2>&1 &
```

Monitor:

```bash
tail -f nohup_validate_videos.out
```

## Unimodal Training

### 1. Text only BERT

```bash
CUDA_VISIBLE_DEVICES=1 nohup python R1-train_text_only_Bert.py > nohup_r1_text.out 2>&1 &
tail -n 80 nohup_r1_text.out
```

Best checkpoint:

```text
exps/nurvid-exp-1-text-only-bert/best_model.pt
```

### 2. Skeleton only ST-TR

```bash
CUDA_VISIBLE_DEVICES=1 nohup python R2-train_skelton_only_ST-TR.py > nohup_r2_skeleton.out 2>&1 &
tail -n 80 nohup_r2_skeleton.out
```

Best checkpoint:

```text
exps/nurvid-exp-1-skeleton-only-sttr/best_model.pt
```

### 3. RGB only TimeSformer

```bash
CUDA_VISIBLE_DEVICES=1 nohup python R3-train_vision_rgb_only_TimeSformer.py > nohup_r3_vision.out 2>&1 &
tail -n 80 nohup_r3_vision.out
```

Best checkpoint:

```text
exps/nurvid-exp-1-transformer-model_vision_only/best_model.pt
```

## Fusion Training

### 1. RGB + Skeleton fusion with LoRA
Loads the trained RGB-only and skeleton-only checkpoints, freezes those backbones, adds LoRA, and trains the fusion head.

```bash
CUDA_VISIBLE_DEVICES=1 nohup python R2_R3_model_vision_lora_skeleton_lora_fusion.py > nohup_r2_r3_fusion.out 2>&1 &
tail -n 80 nohup_r2_r3_fusion.out
```

Best checkpoint:

```text
exps/nurvid-exp-r2-r3-lora-fusion/best_model.pt
```

### 2. Text + (RGB + Skeleton) fusion with LoRA
Loads the trained `R2_R3` fusion checkpoint and the trained text-only BERT checkpoint, freezes both branches, adds LoRA, and fuses their penultimate embeddings.

```bash
CUDA_VISIBLE_DEVICES=1 nohup python R1_R2_R3_model_text_lora_vision_lora_skeleton_lora_fusion.py > nohup_r1_r2_r3_fusion.out 2>&1 &
tail -n 80 nohup_r1_r2_r3_fusion.out
```

If you want the stronger-dropout version logged separately:

```bash
CUDA_VISIBLE_DEVICES=1 nohup python R1_R2_R3_model_text_lora_vision_lora_skeleton_lora_fusion.py > nohup_r1_r2_r3_fusion_dropout.out 2>&1 &
tail -n 80 nohup_r1_r2_r3_fusion_dropout.out
```

Best checkpoint:

```text
exps/nurvid-exp-r1-r2-r3-lora-fusion/best_model.pt
```

## Useful Log Commands

Track validation accuracy:

```bash
grep "Val Acc" nohup_r1_r2_r3_fusion.out | tail -n 20
grep "Val Acc" nohup_r2_r3_fusion.out | tail -n 20
grep "Val Acc" nohup_r3_vision.out | tail -n 20
grep "Val Acc" nohup_r2_skeleton.out | tail -n 20
grep "Val Acc" nohup_r1_text.out | tail -n 20
```

Track epoch progress:

```bash
grep -n "Epoch" nohup_r1_r2_r3_fusion.out | tail
grep -n "Epoch" nohup_r2_r3_fusion.out | tail
grep -n "Epoch" nohup_r3_vision.out | tail
grep -n "Epoch" nohup_r2_skeleton.out | tail
grep -n "Epoch" nohup_r1_text.out | tail
```

Check running jobs:

```bash
ps -ef | grep R1-train_text_only_Bert.py | grep -v grep
ps -ef | grep R2-train_skelton_only_ST-TR.py | grep -v grep
ps -ef | grep R3-train_vision_rgb_only_TimeSformer.py | grep -v grep
ps -ef | grep R2_R3_model_vision_lora_skeleton_lora_fusion.py | grep -v grep
ps -ef | grep R1_R2_R3_model_text_lora_vision_lora_skeleton_lora_fusion.py | grep -v grep
```

Check GPU usage:

```bash
nvidia-smi
```

## Notes

- Preferred device is physical `cuda:1`. The README commands force that with `CUDA_VISIBLE_DEVICES=1`.
- Segment IDs use the naming convention:
  `videoid_start_end` with `.` replaced by `p`, for example:
  `_bu8Bb7XV5U_289p12_350p61`
- The three-modality fusion only uses samples where all three modalities exist:
  RGB segment, skeleton `.npz`, and transcript `.txt`.
- Some FFmpeg/OpenCV warnings from RGB decoding are expected on this dataset.
