import argparse
import json
import os
import tempfile
import time

from moviepy.editor import AudioFileClip
import speech_recognition as sr


def format_segment_id(video_id, start_time, end_time):
    return f"{video_id}_{start_time:.2f}_{end_time:.2f}".replace(".", "p")


def load_annotations(path):
    with open(path, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    if not isinstance(annotations, dict):
        raise ValueError(f"Expected annotation JSON to be a dict keyed by video id, got {type(annotations)}")
    return annotations


def transcribe_segment(recognizer, video_path, start_time, end_time, max_retries=3, retry_delay=5):
    clip = AudioFileClip(video_path).subclip(start_time, end_time)
    temp_wav = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_wav = temp_file.name
        clip.write_audiofile(temp_wav, logger=None)

        with sr.AudioFile(temp_wav) as source:
            audio_data = recognizer.record(source)

        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                return recognizer.recognize_google(audio_data)
            except sr.RequestError as e:
                last_error = e
                if attempt < max_retries:
                    print(f"Google request failed (attempt {attempt}/{max_retries}), retrying in {retry_delay}s: {e}")
                    time.sleep(retry_delay)
                else:
                    raise
        if last_error is not None:
            raise last_error
    finally:
        clip.close()
        if temp_wav and os.path.exists(temp_wav):
            os.remove(temp_wav)


def main():
    parser = argparse.ArgumentParser(description="Generate segment-level transcripts for NurViD annotations")
    parser.add_argument("--annotations-file", required=True, help="Path to NurViD annotation JSON")
    parser.add_argument("--video-dir", required=True, help="Directory containing full video .mp4 files")
    parser.add_argument("--output-dir", required=True, help="Directory to save segment transcript .txt files")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of segments to process")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    annotations = load_annotations(args.annotations_file)
    recognizer = sr.Recognizer()

    processed = 0
    skipped = 0

    for video_id, video_info in annotations.items():
        video_path = os.path.join(args.video_dir, f"{video_id}.mp4")
        if not os.path.exists(video_path):
            print(f"Skipping missing video: {video_path}")
            skipped += 1
            continue

        for annotation in video_info.get("annotations", []):
            segment = annotation.get("segment")
            action_id = annotation.get("actionID")
            if not segment or len(segment) != 2 or action_id is None:
                skipped += 1
                continue

            start_time = float(segment[0])
            end_time = float(segment[1])
            segment_id = format_segment_id(video_id, start_time, end_time)
            output_path = os.path.join(args.output_dir, f"{segment_id}.txt")

            if os.path.exists(output_path):
                print(f"Exists, skipping: {output_path}")
                continue

            try:
                text = transcribe_segment(recognizer, video_path, start_time, end_time)
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(text.strip())
                processed += 1
                print(f"Saved transcript: {output_path}")
            except sr.UnknownValueError:
                skipped += 1
                print(f"Could not transcribe segment: {segment_id}")
            except sr.RequestError as e:
                skipped += 1
                print(f"Google Speech API request failed for {segment_id}, skipping: {e}")
            except Exception as e:
                skipped += 1
                print(f"Failed segment {segment_id}: {e}")

            if args.limit is not None and processed >= args.limit:
                print(f"Reached processing limit: {args.limit}")
                print(f"Processed: {processed}, Skipped: {skipped}")
                return

    print(f"Processed: {processed}, Skipped: {skipped}")


if __name__ == "__main__":
    main()
