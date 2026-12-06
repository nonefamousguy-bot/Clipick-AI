import os, json, shutil, subprocess, uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
ROOT = Path(__file__).parent
UPLOADS = ROOT / "uploads"
OUTPUTS = ROOT / "outputs"
UPLOADS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

app = FastAPI(title="Clipick AI")
app.mount("/clips", StaticFiles(directory=OUTPUTS), name="clips")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")

def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-1800:] or "Video processing failed")
    return p.stdout

@app.get("/api/health")
def health():
    return {"ok": True, "ai_configured": bool(os.getenv("OPENAI_API_KEY")), "ffmpeg_available": shutil.which("ffmpeg") is not None}

@app.post("/api/analyze")
async def analyze(
    video: UploadFile = File(...),
    style: str = Form("Best moments"),
    clip_length: int = Form(35),
    max_clips: int = Form(5)
):
    if not video.filename:
        raise HTTPException(400, "Choose a video first.")
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(503, "OPENAI_API_KEY is missing. Add it to your .env file.")
    if shutil.which("ffmpeg") is None:
        raise HTTPException(503, "FFmpeg is not installed on the server.")

    suffix = Path(video.filename).suffix.lower()
    if suffix not in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(400, "Supported formats: MP4, MOV, MKV, WEBM, M4V.")
    job = uuid.uuid4().hex[:10]
    source = UPLOADS / f"{job}{suffix}"
    audio = UPLOADS / f"{job}.mp3"
    try:
        data = await video.read()
        if len(data) > 1024 * 1024 * 500:
            raise HTTPException(413, "Maximum upload size is 500 MB.")
        source.write_bytes(data)

        duration_text = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                             "-of", "default=noprint_wrappers=1:nokey=1", str(source)]).strip()
        duration = float(duration_text)
        run(["ffmpeg", "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
             "-b:a", "48k", str(audio)])

        client = OpenAI()
        with open(audio, "rb") as af:
            transcript = client.audio.transcriptions.create(
                model="whisper-1", file=af, response_format="verbose_json",
                timestamp_granularities=["segment"]
            )
        segments = getattr(transcript, "segments", None) or []
        transcript_rows = []
        for s in segments:
            transcript_rows.append({
                "start": float(s.start), "end": float(s.end),
                "text": str(s.text).strip()
            })
        if not transcript_rows:
            raise RuntimeError("The audio transcript was empty. Try a video with clear speech.")

        compact = transcript_rows[:1200]
        prompt = {
            "task": "Select the most engaging short video moments from this timestamped transcript.",
            "style": style,
            "clip_length_seconds": int(clip_length),
            "max_clips": int(max_clips),
            "video_duration_seconds": duration,
            "rules": [
                "Return only moments supported by the transcript.",
                "Prefer complete thoughts, punchlines, surprising statements, strong reactions or useful insights.",
                "Avoid cutting in the middle of a sentence where possible.",
                "Do not invent events or claim to see visuals; you only have transcript text.",
                "Choose non-overlapping moments when possible.",
                "Return JSON with key clips, each containing start, end, title, reason, score."
            ],
            "timestamped_transcript": compact
        }
        result = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are an expert short-form video editor. Return valid JSON only."},
                {"role": "user", "content": json.dumps(prompt)}
            ],
            temperature=0.3
        )
        parsed = json.loads(result.choices[0].message.content)
        suggestions = parsed.get("clips", [])
        made = []
        for i, item in enumerate(suggestions[:max_clips], start=1):
            start = max(0.0, min(float(item.get("start", 0)), duration))
            end = max(start + 2, min(float(item.get("end", start + clip_length)), duration))
            if end - start > clip_length + 15:
                end = start + clip_length
            if end <= start or start >= duration:
                continue
            outname = f"{job}_clip_{i}.mp4"
            outpath = OUTPUTS / outname
            run(["ffmpeg", "-y", "-ss", str(start), "-i", str(source), "-t",
                 str(end-start), "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "23", "-c:a", "aac", "-movflags", "+faststart", str(outpath)])
            made.append({
                "title": str(item.get("title", f"Moment {i}"))[:100],
                "reason": str(item.get("reason", "Selected from the transcript"))[:240],
                "score": max(0, min(100, int(item.get("score", 75)))),
                "start": round(start, 1), "end": round(end, 1),
                "duration": round(end-start, 1),
                "url": f"/clips/{outname}"
            })
        if not made:
            raise RuntimeError("AI did not find usable clip ranges. Try another video.")
        return {"job_id": job, "duration": duration, "clips": made,
                "note": "AI selection is transcript-based; review clips before publishing."}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e)[:1000])
    finally:
        try:
            audio.unlink(missing_ok=True)
        except Exception:
            pass