import os
from moviepy.editor import VideoFileClip
import speech_recognition as sr

# Define paths
video_directory = "/home/mereddd/Nurvid_fusion_work/"  # Change to your video directory path
output_directory = "/home/mereddd/Nurvid_fusion_work/data/Audio_files/"  # Change to your output directory path

# Ensure output directory exists
os.makedirs(output_directory, exist_ok=True)

# Initialize speech recognizer
recognizer = sr.Recognizer()

def process_video(video_path, output_file):
    try:
        # Extract audio from video
        video_clip = VideoFileClip(video_path)
        audio_path = video_path.replace(".mp4", ".wav")  # Save audio as WAV
        video_clip.audio.write_audiofile(audio_path, logger=None)
        
        # Recognize speech
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            try:
                text = recognizer.recognize_google(audio_data)
                # Save transcribed text to a file
                with open(output_file, "w", encoding="utf-8") as file:
                    file.write(text)
                print(f"Transcription completed for: {video_path}")
            except sr.UnknownValueError:
                print(f"Could not understand audio in: {video_path}")
            except sr.RequestError as e:
                print(f"API error for {video_path}: {e}")
    finally:
        # Clean up the temporary audio file
        if os.path.exists(audio_path):
            os.remove(audio_path)

# Process all video files in the directory
for file_name in os.listdir(video_directory):
    if file_name.endswith(".mp4"):  # Process only MP4 files
        video_path = os.path.join(video_directory, file_name)
        output_file = os.path.join(output_directory, f"{os.path.splitext(file_name)[0]}.txt")
        process_video(video_path, output_file)
