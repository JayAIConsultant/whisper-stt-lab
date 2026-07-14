# %%
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

audio_path = "audio/Pitch_Audio_63sec.ogg"

with open(audio_path, "rb") as audio_file:
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file
    )

print("Transcription:")
print("-" * 40)
print(transcript.text)

# %%
context_prompt = "INSEAD, IronHack, e-mobility, procurement, cross-functional, Inverto"

with open(audio_path, "rb") as audio_file:
    transcript_prompted = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file,
        prompt=context_prompt
    )

print("Transcription (with prompt):")
print("-" * 40)
print(transcript_prompted.text)

# %%
with open(audio_path, "rb") as audio_file:
    transcript_unprompted = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file
    )

print("Transcription (without prompt):")
print("-" * 40)
print(transcript_unprompted.text)

# %%
from pydub import AudioSegment

# Step 6: Chunking — using the longer pitch recording
chunked_audio_path = "audio/Pitch_Audio_216sec.ogg"

# Load the full audio file
audio = AudioSegment.from_file(chunked_audio_path)

total_duration_ms = len(audio)
print(f"Total duration: {total_duration_ms / 1000:.2f} seconds")

# Define chunk length (60 seconds, in milliseconds)
chunk_length_ms = 60 * 1000

# Split into chunks
chunks = []
for start_ms in range(0, total_duration_ms, chunk_length_ms):
    end_ms = min(start_ms + chunk_length_ms, total_duration_ms)
    chunk = audio[start_ms:end_ms]
    chunks.append(chunk)

print(f"Split into {len(chunks)} chunks")
for i, chunk in enumerate(chunks):
    print(f"Chunk {i}: {len(chunk)/1000:.2f} seconds")

# %%
import io

all_segments = []

for i, chunk in enumerate(chunks):
    print(f"Transcribing chunk {i+1}/{len(chunks)}...")
    
    # Export chunk to an in-memory buffer as mp3 (Whisper needs a real audio format + filename)
    buffer = io.BytesIO()
    chunk.export(buffer, format="mp3")
    buffer.seek(0)
    buffer.name = f"chunk_{i}.mp3"
    
    # Chunk's real start offset in the original audio, in seconds
    chunk_offset_sec = (i * chunk_length_ms) / 1000
    
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=buffer,
        response_format="verbose_json",
        timestamp_granularities=["segment"]
    )
    
    # Adjust each segment's timestamps by the chunk's offset
    for segment in transcript.segments:
        adjusted_segment = {
            "start": segment.start + chunk_offset_sec,
            "end": segment.end + chunk_offset_sec,
            "text": segment.text
        }
        all_segments.append(adjusted_segment)

print(f"\nTotal segments collected: {len(all_segments)}")
for seg in all_segments:
    print(f"[{seg['start']:.2f}s - {seg['end']:.2f}s] {seg['text']}")

# %%
import json

# 1. Plain text export (readable, timestamped)
with open("transcript_output.txt", "w", encoding="utf-8") as f:
    for seg in all_segments:
        f.write(f"[{seg['start']:.2f}s - {seg['end']:.2f}s] {seg['text'].strip()}\n")
print("Saved transcript_output.txt")

# 2. JSON export (structured, machine-readable)
with open("transcript_output.json", "w", encoding="utf-8") as f:
    json.dump(all_segments, f, indent=2, ensure_ascii=False)
print("Saved transcript_output.json")

# 3. SRT export (subtitle format)
def format_srt_timestamp(seconds):
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02}:{mins:02}:{secs:02},{millis:03}"

with open("transcript_output.srt", "w", encoding="utf-8") as f:
    for i, seg in enumerate(all_segments, start=1):
        f.write(f"{i}\n")
        f.write(f"{format_srt_timestamp(seg['start'])} --> {format_srt_timestamp(seg['end'])}\n")
        f.write(f"{seg['text'].strip()}\n\n")
print("Saved transcript_output.srt")


