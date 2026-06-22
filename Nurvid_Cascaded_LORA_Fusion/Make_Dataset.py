import os
import json
import cv2
import torch
from torch.utils.data import Dataset


class NurViDDataset(Dataset):
    def __init__(self, annotations, video_dir=None, text_dir=None, transform=None, tokenizer=None, num_frames=8, frame_size=(224, 224), num_classes=177):
        """
        Dataset for NurViD videos and annotations.

        Args:
            annotations (dict): Dictionary of video annotations.
            video_dir (str): Path to the directory containing video files.
            text_dir (str, optional): Path to the directory containing text files. Defaults to None.
            transform (callable, optional): Transformations to be applied to video frames. Defaults to None.
            tokenizer (transformers.PreTrainedTokenizer, optional): Tokenizer for processing text files. Defaults to None.
            num_frames (int): Number of frames per video segment. Defaults to 8.
            frame_size (tuple): Size of each video frame. Defaults to (224, 224).
        """
        self.annotations = annotations
        self.video_dir = video_dir
        self.text_dir = text_dir
        self.transform = transform
        self.tokenizer = tokenizer
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.num_classes = num_classes
        self.samples = self._build_samples()

    def _build_samples(self):
        samples = []
        for video_id, video_info in self.annotations.items():
            for annotation in video_info.get("annotations", []):
                segment = annotation.get("segment")
                action_id = annotation.get("actionID")
                if not segment or len(segment) != 2 or action_id is None:
                    continue
                samples.append(
                    {
                        "video_id": video_id,
                        "start_time": float(segment[0]),
                        "end_time": float(segment[1]),
                        "action_id": int(action_id) - 1,
                    }
                )
        return samples

    def _format_segment_id(self, video_id, start_time, end_time):
        return f"{video_id}_{start_time:.2f}_{end_time:.2f}".replace(".", "p")

    def __len__(self):
        return len(self.samples)

    def _load_video_segment(self, video_path, start_time, end_time):
        """
        Load frames only from the annotated time segment and ensure fixed length.

        Args:
            video_path (str): Path to the video file.
            start_time (float): Segment start time in seconds.
            end_time (float): Segment end time in seconds.

        Returns:
            torch.Tensor: Tensor of shape (num_frames, 3, height, width).
        """
        frames = []
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not fps or fps <= 0 or total_frames <= 0:
            cap.release()
            return None

        start_frame = max(0, int(start_time * fps))
        end_frame = min(total_frames - 1, int(end_time * fps))
        if end_frame < start_frame:
            cap.release()
            return None

        if end_frame == start_frame:
            frame_indices = [start_frame] * self.num_frames
        else:
            frame_indices = [
                int(start_frame + (end_frame - start_frame) * idx / max(self.num_frames - 1, 1))
                for idx in range(self.num_frames)
            ]

        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, self.frame_size)  # Resize frame
            if self.transform:
                frame = self.transform(frame)
            frames.append(frame)

        cap.release()

        # Ensure fixed number of frames
        if len(frames) < self.num_frames and frames:
            # Pad with the last frame
            frames.extend([frames[-1]] * (self.num_frames - len(frames)))

        return torch.stack(frames) if frames else None

    def _load_text(self, text_path):
        """
        Load and tokenize text from a text file.

        Args:
            text_path (str): Path to the text file.

        Returns:
            dict: Tokenized text (ready for model input).
        """
        if not text_path or not self.tokenizer:
            return None
        try:
            with open(text_path, 'r') as f:
                text = f.read().strip()
            return self.tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=128
            )
        except Exception as e:
            print(f"Error loading text from {text_path}: {e}")
            return None  # Return None if text loading fails

    def __getitem__(self, idx):
        sample = self.samples[idx]
        video_id = sample["video_id"]
        start_time = sample["start_time"]
        end_time = sample["end_time"]
        action_id = sample["action_id"]
        video_path = os.path.join(self.video_dir, f"{video_id}.mp4") if self.video_dir else None
        segment_id = self._format_segment_id(video_id, start_time, end_time)
        text_path = os.path.join(self.text_dir, f"{segment_id}.txt") if self.text_dir else None

        # Load video frames only from the labeled segment
        video = (
            self._load_video_segment(video_path, start_time, end_time)
            if video_path and os.path.exists(video_path)
            else None
        )

        # Load text data for the same segment if it has been precomputed
        text = self._load_text(text_path) if text_path and os.path.exists(text_path) else None

        return video, text, torch.tensor(action_id, dtype=torch.long)
