import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape
# Settings
AUDIO_FILE = "test_5min.wav"
MEETING_TITLE, MEETING_DATE, MEETING_TIME = "", "", ""
PARTICIPANTS: list[str] = []
TEST_AUDIO_FILE, TEST_MAX_SECONDS = "sample_audio/sample_meeting.wav", 180
OUTPUT_DIR, TEST_MODE = "outputs", False
WHISPER_MODEL_SIZE, WHISPER_MODEL_PATH = "base", ""
WHISPER_DEVICE, LANGUAGE_HINT = "cpu", "en"  # Use "auto" for mixed-language recordings.
WHISPER_BEAM_SIZE = 1  # Set to 5 if accuracy matters more than speed.
INITIAL_PROMPT, TRANSLATION_METHOD = "", "whisper"
ENABLE_PREPROCESSING, ENABLE_DENOISE = True, True
SILENCE_NOISE_DB, SILENCE_MIN_SECONDS = -35, 2.0
LLM_PROVIDER = "ollama"
OLLAMA_URL, OLLAMA_MODEL, OLLAMA_NUM_CTX = "http://localhost:11434", "qwen2.5:1.5b", 8192
ANTHROPIC_MODEL = "claude-sonnet-5-5"
OPENAI_BASE_URL, OPENAI_MODEL = "https://api.openai.com/v1", "gpt-4o-mini"
LLM_TIMEOUT_SECONDS, CHUNK_CHARS = 900, 9000
START_FROM_STAGE, STOP_AFTER_STAGE = 1, 4
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac", ".aac", ".mp4", ".opus", ".wma"}
NOT_SPECIFIED = "Not specified"
WHISPER_CPU_THREADS = 4  # Compare with 8 on the same recording.
BASE_DIR, _WHISPER_MODEL = (Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()), None
# Audio and transcription
def run_cmd(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
def fmt_duration(seconds):
    if not seconds:
        return NOT_SPECIFIED
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    parts = [(hours, "h"), (minutes, "min"), (seconds, "sec")]
    return " ".join(f"{n} {unit}" for n, unit in parts if n) or "0 sec"
def describe_processing():
    models = {"ollama": OLLAMA_MODEL, "anthropic": ANTHROPIC_MODEL, "openai_compatible": OPENAI_MODEL}
    mode = "local" if LLM_PROVIDER == "ollama" else "online"
    return dict(stage_1_audio_and_speech_recognition=f"LOCAL - FFmpeg + Faster-Whisper '{WHISPER_MODEL_SIZE}'",
                stages_2_to_4_llm_processing=f"{mode.upper()} - {LLM_PROVIDER} '{models.get(LLM_PROVIDER)}'",
                llm_mode=mode)
def load_audio(path_str):
    path = Path(path_str).expanduser()
    for base in (BASE_DIR, Path.cwd()):
        candidate = base / path
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Audio file not found: {path_str}")
def validate_audio(path):
    if not path.stat().st_size:
        raise ValueError(f"Empty audio: {path}")
    result = run_cmd(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-of", "json", "-show_format", "-show_streams", str(path)])
    if result.returncode:
        raise ValueError(result.stderr.strip())
    probe = json.loads(result.stdout)
    audio = next((s for s in probe["streams"] if s["codec_type"] == "audio"), None)
    if audio is None:
        raise ValueError("The file contains no audio stream.")
    fmt = probe.get("format", {})
    duration = _to_float(fmt.get("duration")) or _to_float(audio.get("duration"))
    return dict(file_name=path.name, path=str(path), format=fmt.get("format_long_name") or fmt.get("format_name"),
                codec=audio.get("codec_name"), sample_rate_hz=_to_float(audio.get("sample_rate")),
                channels=audio.get("channels"), duration_seconds=duration, duration_readable=fmt_duration(duration),
                bit_rate=_to_float(fmt.get("bit_rate")), size_bytes=path.stat().st_size)
def detect_silence(path: Path):
    r = run_cmd(["ffmpeg", "-hide_banner", "-nostats", "-protocol_whitelist", "file", "-i", str(path),
                 "-af", f"silencedetect=noise={SILENCE_NOISE_DB}dB:d={SILENCE_MIN_SECONDS}", "-f", "null", "-"])
    durations = [float(x) for x in re.findall(r"silence_duration:\s*([\d.]+)", r.stderr)]
    total = sum(durations)
    return {"long_silences_found": len(durations), "total_silence_seconds": round(total, 1)}
def preprocess_audio(src: Path, out_dir: Path, max_seconds: float | None = None) -> Path:
    dst = out_dir / "processed_audio.wav"
    if dst.resolve() == src.resolve():
        raise ValueError("Refusing to overwrite the original audio.")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file", "-i", str(src)]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-vn", "-map", "0:a:0"]
    if ENABLE_PREPROCESSING:
        filters = ["highpass=f=80", "lowpass=f=7500"]          # remove rumble / hiss outside the speech band
        if ENABLE_DENOISE:
            filters.append("afftdn=nr=10:nf=-30")              # mild denoise (low strength protects speech)
        filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")        # even out loudness
        cmd += ["-af", ",".join(filters)]
    cmd += ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)]
    r = run_cmd(cmd)
    if r.returncode != 0 or not dst.is_file() or dst.stat().st_size < 1000:
        raise RuntimeError(f"FFmpeg conversion failed: {r.stderr.strip()[:500]}")
    return dst
def _get_whisper_model():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        import ctranslate2
        from faster_whisper import WhisperModel
        source = WHISPER_MODEL_PATH or WHISPER_MODEL_SIZE
        device = WHISPER_DEVICE
        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
        try:
            _WHISPER_MODEL = WhisperModel(source, device=device, cpu_threads=WHISPER_CPU_THREADS,
                                          compute_type="float16" if device == "cuda" else "int8")
        except Exception:
            if device != "cuda":
                raise
            print("CUDA model load failed. Falling back to CPU.")
            _WHISPER_MODEL = WhisperModel(source, device="cpu", compute_type="int8", cpu_threads=WHISPER_CPU_THREADS)
    return _WHISPER_MODEL
def _run_whisper(audio, language, task):
    segments, info = _get_whisper_model().transcribe(str(audio), language=language, task=task, beam_size=WHISPER_BEAM_SIZE,
        vad_filter=True, vad_parameters={"min_silence_duration_ms": 500}, condition_on_previous_text=False,
        initial_prompt=INITIAL_PROMPT or None)
    return [dict(start=round(s.start, 2), end=round(s.end, 2), text=s.text.strip())
            for s in segments if s.text.strip()], info
def transcribe_audio(audio):
    hint = None if LANGUAGE_HINT == "auto" else LANGUAGE_HINT
    segments, info = _run_whisper(audio, hint, "transcribe")
    language, probability, note = info.language, round(info.language_probability or 0, 3), ""
    if hint is None and language not in {"en", "hi"}:
        scores = dict(getattr(info, "all_language_probs", None) or [])
        use_hindi = scores.get("hi", 0) >= scores.get("en", 0) if scores else language in {"ur", "pa", "bn", "mr", "ne", "sa", "gu"}
        chosen = "hi" if use_hindi else "en"
        note = f"Detected '{language}'; re-transcribed as '{chosen}'."
        segments, _ = _run_whisper(audio, chosen, "transcribe")
        language = chosen
    if not segments:
        raise RuntimeError("No speech was detected in the audio.")
    return dict(language=language, language_probability=probability, language_note=note, segments=segments)
def clean_transcript(text):
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines() if line.strip()]
    from itertools import groupby
    cleaned = []
    for _, group in groupby(lines, key=str.lower):
        run = list(group)
        cleaned.extend(run[:1] if len(run) >= 3 and len(run[0]) > 15 else run)
    return "\n".join(cleaned)
def chunk_text(text: str, max_chars: int) -> list[str]:
    chunks, cur = [], ""
    for line in text.splitlines():
        if cur and len(cur) + len(line) + 1 > max_chars:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        chunks.append(cur)
    return chunks or [text]
def stage1_audio_to_transcript(audio_file, out_dir):
    src = load_audio(audio_file)
    info = validate_audio(src)
    processed = preprocess_audio(src, out_dir, TEST_MAX_SECONDS if TEST_MODE else None)
    proc_info = validate_audio(processed)
    with ThreadPoolExecutor(max_workers=1) as executor:
        silence = executor.submit(detect_silence, processed)
        asr = transcribe_audio(processed)
        language = asr["language"]
        original = clean_transcript("\n".join(segment["text"] for segment in asr["segments"]))
        english, method = original, "Not needed (meeting already in English)"
        if language != "en" and TRANSLATION_METHOD == "llm":
            prompt = "Translate into English. Preserve line breaks, names, dates, numbers and amounts. Return only the translation."
            english = "\n".join(call_llm(prompt, chunk).strip() for chunk in chunk_text(original, CHUNK_CHARS))
            method = f"LLM translation ({LLM_PROVIDER})"
        elif language != "en":
            segments, _ = _run_whisper(processed, language, "translate")
            if not segments:
                raise RuntimeError("Whisper translation produced no text.")
            english = "\n".join(segment["text"] for segment in segments)
            method = "Whisper translate task (local)"
    duration = proc_info["duration_seconds"] or info["duration_seconds"]
    return dict(original_audio_info=info, processed_audio_path=str(processed), processed_audio_info=proc_info,
                silence_info=silence.result(), duration_seconds=duration, duration_readable=fmt_duration(duration),
                detected_language=language, language_probability=asr["language_probability"],
                language_note=asr["language_note"], original_transcript=original, english_transcript=clean_transcript(english),
                translation_method=method, segments=asr["segments"], whisper_model=WHISPER_MODEL_PATH or WHISPER_MODEL_SIZE,
                processing=describe_processing())
# Language model and meeting analysis
def check_llm_ready():
    import requests
    keys = {"anthropic": "ANTHROPIC_API_KEY", "openai_compatible": "OPENAI_API_KEY"}
    if LLM_PROVIDER == "ollama":
        try:
            response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        except (requests.ConnectionError, requests.Timeout) as error:
            raise RuntimeError(f"Could not reach Ollama at {OLLAMA_URL}. Check that Ollama is running.") from error
        response.raise_for_status()
        names = {model["name"] for model in response.json().get("models", [])}
        if not any(name == OLLAMA_MODEL or name.split(":")[0] == OLLAMA_MODEL for name in names):
            raise RuntimeError(f"Install the Ollama model with: ollama pull {OLLAMA_MODEL}")
    elif LLM_PROVIDER not in keys or not os.getenv(keys[LLM_PROVIDER]):
        raise RuntimeError(f"Check LLM_PROVIDER and its API key: {LLM_PROVIDER}")
def call_llm(system, user, json_mode=False):
    import requests
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    headers = {}
    body = dict(messages=messages, temperature=0)
    if LLM_PROVIDER == "ollama":
        url = f"{OLLAMA_URL}/api/chat"
        body = dict(model=OLLAMA_MODEL, messages=messages, stream=False,
                    options=dict(temperature=0, num_ctx=OLLAMA_NUM_CTX))
        if json_mode:
            body["format"] = "json"
    elif LLM_PROVIDER == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
        body.update(model=ANTHROPIC_MODEL, system=system, messages=messages[1:], max_tokens=4096)
    else:
        url = f"{OPENAI_BASE_URL.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        body["model"] = OPENAI_MODEL
        if json_mode:
            body["response_format"] = {"type": "json_object"}
    response = requests.post(url, headers=headers, json=body, timeout=LLM_TIMEOUT_SECONDS)
    response.raise_for_status()
    reply = response.json()
    if LLM_PROVIDER == "ollama":
        return reply["message"]["content"]
    if LLM_PROVIDER == "anthropic":
        return "".join(block["text"] for block in reply["content"] if block["type"] == "text")
    return reply["choices"][0]["message"]["content"]
def llm_json(system, user):
    for _ in range(2):
        reply = call_llm(system, user, json_mode=True)
        try:
            obj = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        user += "\nReturn exactly one valid JSON object."
    raise RuntimeError("The model did not return valid JSON.")
SUMMARY_FIELDS = ("objective", "executive_summary", "key_discussion_points", "conclusions", "main_decisions")
WORK = {"completed_work": "Completed", "ongoing_work": "In Progress", "pending_work": "Pending",
        "work_to_be_completed": "Pending", "future_work": "Planned"}
TASK_LISTS = ("todo_list", "tasks", *WORK)
TASK_FIELDS = ("task", "details", "responsibility", "deadline", "priority", "status")
TEXT_LISTS = ("schedules", "deadlines", "important_dates", "decisions", "budget_information",
              "requirements", "dependencies", "issues", "risks", "other_information")
INTEL_KEYS = (*TASK_LISTS, "responsibilities", "projects", *TEXT_LISTS)
FACTS = ("Use only facts explicitly present in the transcript. Preserve names, dates, deadlines, "
         "technical terms, numbers, currencies and financial ranges. Return one JSON object.")
SUMMARY_PROMPT = FACTS + (" Return strings for objective and executive_summary (1-3 paragraphs), and "
                          "arrays of strings for key_discussion_points, conclusions and main_decisions.")
INTEL_SCHEMA = {**{key: [dict.fromkeys(TASK_FIELDS, "string")] for key in TASK_LISTS},
                "responsibilities": [{"person": "string", "responsibility": "string"}],
                "projects": [{"name": "string", "details": "string", "status": "Discussed or Planned"}],
                **{key: ["string"] for key in TEXT_LISTS}}
INTEL_PROMPT = FACTS + (" Extract the following schema. Use empty arrays where nothing applies and "
                       "'Not specified' for missing owners, dates or priorities. Tasks and to-dos are action items; "
                       "pending work is waiting; work to be completed is outstanding; future work is planned. "
                       "Issues are current problems; risks are potential problems. Schema: ") + json.dumps(INTEL_SCHEMA)
def as_list(value):
    return value if isinstance(value, list) else [value] if value else []
def generate_summary(stage1):
    chunks = chunk_text(stage1["english_transcript"], CHUNK_CHARS)
    parts = [llm_json(SUMMARY_PROMPT, chunk) for chunk in chunks]
    raw = parts[0] if len(parts) == 1 else llm_json(
        SUMMARY_PROMPT, "Merge these partial summaries. Preserve important facts and remove duplicates:\n" + json.dumps(parts))
    result = {key: [str(item).strip() for item in as_list(raw.get(key)) if str(item).strip()]
              for key in SUMMARY_FIELDS[2:]}
    result["objective"] = str(raw.get("objective") or "Not explicitly stated").strip()
    result["executive_summary"] = str(raw.get("executive_summary") or "").strip()
    if not result["executive_summary"]:
        raise RuntimeError("The model returned an empty summary.")
    return result
def render_summary_text(summary):
    return "\n\n".join(f"{key.replace('_', ' ').upper()}\n" +
                       ("\n".join(f"  - {item}" for item in summary[key]) or "  (none)"
                        if isinstance(summary[key], list) else summary[key]) for key in SUMMARY_FIELDS) + "\n"
def field(value):
    text = str(value or "").strip()
    return NOT_SPECIFIED if text.lower() in {"", "none", "null", "n/a", "na", "unknown",
                                           "not mentioned", "not specified", "unspecified"} else text
def normalize_item(key, item):
    if key in TEXT_LISTS:
        return str(item).strip() if item else None
    keys = TASK_FIELDS if key in TASK_LISTS else (
        ("person", "responsibility") if key == "responsibilities" else ("name", "details", "status"))
    if isinstance(item, str) and key != "responsibilities":
        item = {keys[0]: item}
    if not isinstance(item, dict) or field(item.get(keys[0])) == NOT_SPECIFIED:
        return None
    result = {name: field(item.get(name)) for name in keys}
    if key in TASK_LISTS:
        aliases = {"complete": "Completed", "done": "Completed", "ongoing": "In Progress"}
        status = result["status"].replace("_", " ").title()
        status = aliases.get(status.lower(), status)
        allowed = {"Completed", "In Progress", "Pending", "Planned"}
        fallback = NOT_SPECIFIED if "status" in item and status.lower() == "not specified" else WORK.get(key, NOT_SPECIFIED)
        result["status"] = status if status in allowed else fallback
    elif key == "projects":
        status = result["status"].capitalize()
        result["status"] = status if status in {"Discussed", "Planned"} else NOT_SPECIFIED
    return result
def extract_meeting_intelligence(stage1):
    result = {key: [] for key in INTEL_KEYS}
    seen = {key: set() for key in INTEL_KEYS}
    chunks = chunk_text(stage1["english_transcript"], CHUNK_CHARS)
    responses = (llm_json(INTEL_PROMPT, f"TRANSCRIPT:\n{chunk}") for chunk in chunks)
    for raw in responses:
        for key in result:
            for item in as_list(raw.get(key)):
                normalized = normalize_item(key, item)
                signature = json.dumps(normalized, sort_keys=True, ensure_ascii=False).casefold()
                if normalized and signature not in seen[key]:
                    result[key].append(normalized)
                    seen[key].add(signature)
    return result
# Shared minutes layout
TASK_HEADERS = ["Task", "Details", "Responsible", "Deadline", "Priority", "Status"]
EMPTY = ("text", "None mentioned in the meeting.")
def generate_mom(stage1, summary, intel):
    def bullets(items):
        return [("bullets", items) if items else EMPTY]
    def table(headers, rows):
        return [("table", headers, rows) if rows else EMPTY]
    def tasks(items):
        return table(TASK_HEADERS, [[item.get(key, NOT_SPECIFIED) for key in TASK_FIELDS] for item in items])
    names = {item["task"].casefold() for item in intel["tasks"]}
    actions = tasks(intel["tasks"] + [item for item in intel["todo_list"] if item["task"].casefold() not in names])
    if intel["responsibilities"]:
        actions += [("label", "Responsibilities")] + table(
            ["Person", "Responsibility"], [[x["person"], x["responsibility"]] for x in intel["responsibilities"]])
    decisions = {}
    for item in summary["main_decisions"] + intel["decisions"]:
        decisions.setdefault(re.sub(r"\W+", " ", item.casefold()).strip(), item)
    requirements = bullets(intel["requirements"])
    if intel["dependencies"]:
        requirements += [("label", "Dependencies")] + bullets(intel["dependencies"])
    sections = [
        ("Meeting Objective", [("text", summary["objective"])]),
        ("Executive Summary", [("text", summary["executive_summary"])]),
        ("Key Discussion Points", bullets(summary["key_discussion_points"])),
        ("Decisions Made", bullets(list(decisions.values()))), ("Tasks and Responsibilities", actions),
        ("Projects", table(["Project", "Details", "Status"], [[x["name"], x["details"], x["status"]] for x in intel["projects"]])),
        ("Completed Work", tasks(intel["completed_work"])), ("Ongoing Work", tasks(intel["ongoing_work"])),
        ("Pending Work", tasks(intel["pending_work"] + intel["work_to_be_completed"])),
        ("Future Work", tasks(intel["future_work"])), ("Schedule", bullets(intel["schedules"])),
        ("Deadlines", bullets(intel["deadlines"])), ("Important Dates", bullets(intel["important_dates"])),
        ("Budget and Financial Information", bullets(intel["budget_information"])), ("Requirements", requirements),
        ("Issues and Risks", [("label", "Issues")] + bullets(intel["issues"]) + [("label", "Risks")] + bullets(intel["risks"])),
        ("Other Important Information", bullets(intel["other_information"])),
        ("Conclusion", bullets(summary["conclusions"])),
    ]
    proc = stage1["processing"]
    return dict(title=field(MEETING_TITLE), date=field(MEETING_DATE), time=field(MEETING_TIME),
                participants=", ".join(PARTICIPANTS) or NOT_SPECIFIED,
                duration=stage1["duration_readable"] + (" (test mode - audio trimmed)" if TEST_MODE else ""),
                sections=[(f"{i}. {name}", blocks) for i, (name, blocks) in enumerate(sections, 5)],
                appendix=[f"Detected language: {stage1['detected_language']}. Translation: {stage1['translation_method']}.",
                          proc["stage_1_audio_and_speech_recognition"], proc["stages_2_to_4_llm_processing"],
                          "See original_transcript.txt and english_transcript.txt for the transcripts.",
                          f"AI-generated. Review before sharing. Generated {_dt.datetime.now():%d %B %Y, %H:%M}."])
def meeting_details(mom):
    labels = ("1. Meeting Title", "2. Date", "3. Time", "4. Duration", "Participants")
    return list(zip(labels, (mom[key] for key in ("title", "date", "time", "duration", "participants"))))
def document_sections(mom):
    return mom["sections"] + [("Processing Information", [("text", line) for line in mom["appendix"]])]
def create_docx(mom, path):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    doc = Document()
    doc.add_heading("MINUTES OF MEETING", 0).alignment = WD_ALIGN_PARAGRAPH.CENTER
    def add_table(rows, cols):
        table = doc.add_table(rows=0, cols=cols)
        table.style = "Table Grid"
        for row in rows:
            for cell, value in zip(table.add_row().cells, row):
                cell.text = str(value)
    add_table(meeting_details(mom), 2)
    for heading, blocks in document_sections(mom):
        doc.add_heading(heading, 1)
        for kind, value, *rest in blocks:
            if kind == "table":
                add_table([value, *rest[0]], len(value))
            elif kind == "bullets":
                for item in value:
                    doc.add_paragraph(item, style="List Bullet")
            else:
                doc.add_paragraph().add_run(value).bold = kind == "label"
    doc.save(str(path))
def create_pdf(mom, path):
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Table
    styles = getSampleStyleSheet()
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if font_path.is_file():
        pdfmetrics.registerFont(TTFont("DejaVu", str(font_path)))
        for style in styles.byName.values():
            style.fontName = "DejaVu"
    def paragraph(text, style="BodyText"):
        safe = str(text) if font_path.is_file() else str(text).replace("?", "Rs. ")
        return Paragraph(_xml_escape(safe).replace("\n", "<br/>"), styles[style])
    def table(rows, widths, header=False):
        style = [("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E2F3")))
        return Table([[paragraph(value) for value in row] for row in rows], widths, style=style, repeatRows=int(header))
    def footer(canvas, doc):
        canvas.drawCentredString(doc.pagesize[0] / 2, 30, f"Minutes of Meeting - Page {doc.page}")
    story = [paragraph("MINUTES OF MEETING", "Title"), table(meeting_details(mom), [125, 300])]
    for heading, blocks in document_sections(mom):
        story.append(paragraph(heading, "Heading2"))
        for kind, value, *rest in blocks:
            if kind == "table":
                widths = [85, 115, 65, 60, 50, 50] if len(value) == 6 else [425 / len(value)] * len(value)
                story.append(table([value, *rest[0]], widths, True))
            elif kind == "bullets":
                story.extend(Paragraph(_xml_escape(str(item).replace("?", "Rs. ") if not font_path.is_file() else str(item)),
                                       styles["BodyText"], bulletText="") for item in value)
            else:
                story.append(paragraph(value, "Heading3" if kind == "label" else "BodyText"))
    SimpleDocTemplate(str(path), title="Minutes of Meeting").build(story, onFirstPage=footer, onLaterPages=footer)
def stage4_minutes(stage1: dict, summary: dict, intel: dict, out_dir: Path):
    mom = generate_mom(stage1, summary, intel)
    create_docx(mom, out_dir / "meeting_minutes.docx")
    create_pdf(mom, out_dir / "meeting_minutes.pdf")
    return mom
def save_outputs(stage: int, data, out_dir: Path) -> None:
    save_json(out_dir / STAGES[stage - 1][1], data)
    if stage == 1:
        stamped = "\n".join(f"[{fmt_duration(s['start'])} -> {fmt_duration(s['end'])}] {s['text']}" for s in data["segments"])
        transcripts = {key: data[key] for key in ("original_transcript", "english_transcript")}
        for key, body in dict(transcripts, transcript_with_timestamps=stamped).items():
            (out_dir / f"{key}.txt").write_text(body, encoding="utf-8")
    elif stage == 2:
        (out_dir / "summary.txt").write_text(render_summary_text(data), encoding="utf-8")
    elif stage == 4:
        save_json(out_dir / "run_info.json", dict(processing=describe_processing(), test_mode=TEST_MODE,
                                                generated_at=_dt.datetime.now().isoformat(timespec="seconds")))
# Run, save, or resume a stage
STAGES = ((stage1_audio_to_transcript, "stage1_result.json"), (generate_summary, "summary.json"),
          (extract_meeting_intelligence, "meeting_intelligence.json"), (stage4_minutes, "mom_data.json"))
def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
def run_pipeline(audio, out, *, start=1, stop=4, on_stage=print):
    """Run the shared pipeline and optionally report progress to a caller."""
    out.mkdir(parents=True, exist_ok=True)
    if not 1 <= start <= stop <= len(STAGES):
        raise ValueError("Stage range must be between 1 and 4, with start at or before stop.")
    on_stage("Checking local processing tools")
    if start == 1 and not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        raise RuntimeError("Install FFmpeg and ffprobe before running Stage 1.")
    if stop >= 2 or TRANSLATION_METHOD == "llm":
        check_llm_ready()
    results = []
    for number, (stage, checkpoint) in enumerate(STAGES[:stop], 1):
        if number < start:
            result = json.loads((out / checkpoint).read_text(encoding="utf-8"))
        else:
            on_stage(STAGE_LABELS[number - 1])
            args = (audio, out) if number == 1 else (*results, out) if number == 4 else results[:1]
            result = stage(*args)
            save_outputs(number, result, out)
        results.append(result)
    return results


STAGE_LABELS = (
    "Stage 1 of 4 · Preparing audio and transcribing with Whisper",
    "Stage 2 of 4 · Summarizing the meeting with Ollama",
    "Stage 3 of 4 · Extracting decisions and action items with Ollama",
    "Stage 4 of 4 · Creating the Word document and PDF",
)


def main(audio_override=None):
    run_started = time.perf_counter()
    audio = audio_override or (TEST_AUDIO_FILE if TEST_MODE else AUDIO_FILE)
    out = BASE_DIR / ("outputs_test" if TEST_MODE else OUTPUT_DIR)
    try:
        run_pipeline(audio, out, start=START_FROM_STAGE, stop=STOP_AFTER_STAGE)
    except Exception as error:
        print(f"Stopped: {type(error).__name__}: {error}\nEarlier outputs: {out}")
        return False
    print(f"Done: {out}")
    print("\n".join(f"  {p.name} ({p.stat().st_size / 1024:.1f} KB)" for p in sorted(out.iterdir()) if p.is_file()))
    print(f"Total runtime: {time.perf_counter() - run_started:.1f} seconds")
    return True
if __name__ == "__main__":
    audio_arg = next((arg for arg in sys.argv[1:] if not arg.startswith("-") and
                      Path(arg).suffix.lower() in SUPPORTED_EXTENSIONS), None)
    ok = main(audio_arg)
    if "ipykernel" not in sys.modules:
        sys.exit(0 if ok else 1)

