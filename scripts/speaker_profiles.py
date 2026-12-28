import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / ".models"
SEG_MODEL_DIR = MODELS_DIR / "sherpa-onnx-pyannote-segmentation-3-0"
SEG_MODEL = SEG_MODEL_DIR / "model.onnx"
EMB_MODEL = MODELS_DIR / "wespeaker_en_voxceleb_resnet34.onnx"

SEG_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
EMB_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx"
)

PROFILES_DIR = PROJECT_ROOT / "00_profiles"
PEOPLE_JSON = PROFILES_DIR / "people.json"
DICTIONARY_JSON = PROFILES_DIR / "dictionary.json"
SAMPLES_DIR = PROFILES_DIR / "samples"
EMBEDDINGS_DIR = PROFILES_DIR / "embeddings"
UNIDENTIFIED_DIR = PROFILES_DIR / "unidentified"
DIARIZATION_DIR = PROJECT_ROOT / ".state" / "diarization"
TRANSCRIPTS_DIR = PROJECT_ROOT / "04_transcripts"
OUTPUTS_DIR = PROJECT_ROOT / "05_outputs"

SAMPLE_RATE = 16000
VALID_RELATIONSHIPS = ("self", "colleague", "friend", "family", "other")
VALID_DICT_CATEGORIES = ("term", "acronym", "product", "company", "person", "place", "other")


def log_err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def rel_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_people_db() -> dict:
    if not PEOPLE_JSON.exists():
        return {
            "version": 1,
            "thresholds": {"auto_match": 0.62, "suggest_match": 0.45},
            "people": [],
        }
    data = json.loads(PEOPLE_JSON.read_text(encoding="utf-8"))
    data.setdefault("version", 1)
    thresholds = data.setdefault("thresholds", {})
    thresholds.setdefault("auto_match", 0.62)
    thresholds.setdefault("suggest_match", 0.45)
    data.setdefault("people", [])
    return data


def save_people_db(db: dict) -> None:
    write_json_atomic(PEOPLE_JSON, db)


def load_dictionary_db() -> dict:
    if not DICTIONARY_JSON.exists():
        return {"version": 1, "entries": []}
    data = json.loads(DICTIONARY_JSON.read_text(encoding="utf-8"))
    data.setdefault("version", 1)
    data.setdefault("entries", [])
    return data


def save_dictionary_db(db: dict) -> None:
    write_json_atomic(DICTIONARY_JSON, db)


def unique_dict_id(db: dict, term: str) -> str:
    base = slugify(term)
    if base == "person":
        base = "term"
    existing = {e["id"] for e in db.get("entries", [])}
    if base not in existing:
        return base
    n = 2
    while f"{base}-{n}" in existing:
        n += 1
    return f"{base}-{n}"


def find_dict_entry(db: dict, query: str) -> dict | None:
    q = (query or "").strip().lower()
    if not q:
        return None
    for e in db.get("entries", []):
        if e["id"].lower() == q:
            return e
    for e in db.get("entries", []):
        if e["term"].strip().lower() == q:
            return e
    for e in db.get("entries", []):
        for alias in e.get("aliases", []):
            if alias.strip().lower() == q:
                return e
    return None


def slugify(name: str) -> str:
    text = name.strip().lower()
    text = text.replace("æ", "ae").replace("ø", "oe").replace("å", "aa")
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text or "person"


def unique_person_id(db: dict, name: str) -> str:
    base = slugify(name)
    existing = {p["id"] for p in db["people"]}
    if base not in existing:
        return base
    n = 2
    while f"{base}-{n}" in existing:
        n += 1
    return f"{base}-{n}"


def find_person(db: dict, query: str) -> dict | None:
    q = query.strip().lower()
    if not q:
        return None
    for p in db["people"]:
        if p["id"].lower() == q:
            return p
    for p in db["people"]:
        if p["name"].strip().lower() == q:
            return p
    for p in db["people"]:
        for alias in p.get("aliases", []):
            if alias.strip().lower() == q:
                return p
    return None


def parse_aliases(raw: str | None) -> list[str]:
    if not raw:
        return []
    seen = set()
    result = []
    for part in raw.split(","):
        val = part.strip()
        if val and val.lower() not in seen:
            seen.add(val.lower())
            result.append(val)
    return result


def validate_safe_stem(stem: str) -> str:
    if not stem or not stem.strip() or "/" in stem or "\\" in stem or ".." in stem:
        raise ValueError(f"Invalid recording stem: {stem!r}")
    return stem


def validate_safe_id(person_id: str) -> str:
    if not person_id or not re.fullmatch(r"[a-zA-Z0-9_-]+", person_id):
        raise ValueError(f"Invalid person id: {person_id!r}")
    return person_id


def ensure_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH.")
    return exe


def decode_audio_to_wav(src: Path, dst: Path, start: float | None = None, end: float | None = None) -> None:
    ffmpeg = ensure_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]
    if start is not None:
        cmd.extend(["-ss", f"{max(0.0, float(start)):.3f}"])
    if end is not None:
        cmd.extend(["-to", f"{max(0.0, float(end)):.3f}"])
    cmd.extend(["-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(dst)])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({res.returncode}): {res.stderr.strip()}")


def read_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit: {path}")
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    return pcm, sr


def write_wav_int16(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return vec / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def cpu_threads() -> int:
    return max(1, min(4, os.cpu_count() or 2))


def require_models() -> None:
    if not SEG_MODEL.exists() or not EMB_MODEL.exists():
        raise RuntimeError(
            "sherpa-onnx models are missing. Run: "
            ".\\.venv\\Scripts\\python.exe scripts\\speaker_profiles.py setup"
        )


def build_extractor():
    import sherpa_onnx

    require_models()
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(EMB_MODEL),
        num_threads=cpu_threads(),
        debug=False,
        provider="cpu",
    )
    return sherpa_onnx.SpeakerEmbeddingExtractor(cfg)


def build_diarizer(num_speakers: int | None = None, threshold: float = 0.5):
    import sherpa_onnx

    require_models()
    seg_cfg = sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(SEG_MODEL)),
        num_threads=cpu_threads(),
        debug=False,
        provider="cpu",
    )
    emb_cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(EMB_MODEL),
        num_threads=cpu_threads(),
        debug=False,
        provider="cpu",
    )
    num_clusters = int(num_speakers) if num_speakers is not None and num_speakers > 0 else -1
    clustering_cfg = sherpa_onnx.FastClusteringConfig(
        num_clusters=num_clusters,
        threshold=float(threshold),
    )
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=seg_cfg,
        embedding=emb_cfg,
        clustering=clustering_cfg,
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not cfg.validate():
        raise RuntimeError("Invalid OfflineSpeakerDiarizationConfig.")
    return sherpa_onnx.OfflineSpeakerDiarization(cfg)


def compute_embedding(extractor, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray | None:
    if samples.size < int(sample_rate * 0.35):
        return None
    stream = extractor.create_stream()
    stream.accept_waveform(sample_rate, samples.astype(np.float32).tolist())
    stream.input_finished()
    if not extractor.is_ready(stream):
        return None
    vec = np.asarray(extractor.compute(stream), dtype=np.float32)
    return l2_normalize(vec)


def load_all_embeddings() -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    if not EMBEDDINGS_DIR.exists():
        return result
    for path in EMBEDDINGS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            vec = np.asarray(data["embedding"], dtype=np.float32)
            pid = data.get("person_id") or path.stem
            if vec.size > 0 and float(np.linalg.norm(vec)) > 1e-12:
                result[pid] = l2_normalize(vec)
        except Exception as exc:
            log_err(f"Warning: skipping unreadable embedding {path.name}: {exc}")
    return result


def match_embedding(
    vec: np.ndarray | None,
    db: dict,
    embeddings: dict[str, np.ndarray],
    speaker_label_fallback: str,
) -> dict:
    thresholds = db.get("thresholds", {})
    auto_t = float(thresholds.get("auto_match", 0.62))
    suggest_t = float(thresholds.get("suggest_match", 0.45))
    people_by_id = {p["id"]: p for p in db.get("people", [])}

    if vec is None or not embeddings:
        return {
            "status": "unknown",
            "person_id": None,
            "display_name": speaker_label_fallback,
            "score": None,
            "suggested_person_id": None,
            "suggested_name": None,
        }

    best_id = None
    best_score = -1.0
    for pid, pvec in embeddings.items():
        if pid not in people_by_id or pvec.shape != vec.shape:
            continue
        score = cosine_similarity(vec, pvec)
        if score > best_score:
            best_score = score
            best_id = pid

    if best_id is None:
        return {
            "status": "unknown",
            "person_id": None,
            "display_name": speaker_label_fallback,
            "score": None,
            "suggested_person_id": None,
            "suggested_name": None,
        }

    rounded_score = round(best_score, 4)
    best_name = people_by_id[best_id]["name"]

    if best_score >= auto_t:
        return {
            "status": "matched",
            "person_id": best_id,
            "display_name": best_name,
            "score": rounded_score,
            "suggested_person_id": best_id,
            "suggested_name": best_name,
        }
    if best_score >= suggest_t:
        return {
            "status": "suggested",
            "person_id": None,
            "display_name": f"{speaker_label_fallback} (maybe {best_name})",
            "score": rounded_score,
            "suggested_person_id": best_id,
            "suggested_name": best_name,
        }
    return {
        "status": "unknown",
        "person_id": None,
        "display_name": speaker_label_fallback,
        "score": rounded_score,
        "suggested_person_id": None,
        "suggested_name": None,
    }


def speaker_fallback_label(speaker_key: str) -> str:
    m = re.fullmatch(r"SPEAKER_(\d+)", speaker_key)
    if m:
        return f"Speaker {int(m.group(1)) + 1}"
    return speaker_key


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    log_err(f"Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "soundcore-work-profiles/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    if not tmp.exists() or tmp.stat().st_size == 0:
        raise RuntimeError(f"Downloaded file is empty: {url}")
    os.replace(tmp, dst)


def safe_extract_tar_bz2(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:bz2") as tf:
        for member in tf.getmembers():
            member_path = (dest_dir / member.name).resolve()
            if not str(member_path).startswith(str(dest_resolved) + os.sep) and member_path != dest_resolved:
                raise RuntimeError(f"Blocked unsafe tar member path: {member.name}")
        tf.extractall(dest_dir)


def cmd_setup(_args) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not SEG_MODEL.exists():
        archive_path = MODELS_DIR / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
        download_file(SEG_MODEL_URL, archive_path)
        log_err("Extracting segmentation model...")
        safe_extract_tar_bz2(archive_path, MODELS_DIR)
        archive_path.unlink(missing_ok=True)
        if not SEG_MODEL.exists():
            raise RuntimeError(f"Expected model not found after extract: {SEG_MODEL}")
    else:
        log_err(f"Segmentation model already present: {rel_posix(SEG_MODEL)}")

    if not EMB_MODEL.exists():
        download_file(EMB_MODEL_URL, EMB_MODEL)
    else:
        log_err(f"Embedding model already present: {rel_posix(EMB_MODEL)}")

    extractor = build_extractor()
    diarizer = build_diarizer()
    return {
        "ok": True,
        "segmentation_model": rel_posix(SEG_MODEL),
        "embedding_model": rel_posix(EMB_MODEL),
        "embedding_dim": extractor.dim,
        "sample_rate": diarizer.sample_rate,
    }


def collect_speaker_audio(
    samples: np.ndarray,
    segs: list[dict],
    max_total_sec: float,
    gap_sec: float,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    ranked = sorted(segs, key=lambda s: (s["end"] - s["start"]), reverse=True)
    picked = []
    total = 0.0
    for seg in ranked:
        dur = seg["end"] - seg["start"]
        if dur < 0.25:
            continue
        remaining = max_total_sec - total
        if remaining <= 0.25:
            break
        use_end = seg["start"] + min(dur, remaining)
        picked.append((seg["start"], use_end))
        total += use_end - seg["start"]

    if not picked:
        return np.zeros(0, dtype=np.float32)

    picked.sort(key=lambda x: x[0])
    gap = np.zeros(int(sr * gap_sec), dtype=np.float32)
    chunks = []
    for idx, (s, e) in enumerate(picked):
        i0 = max(0, int(round(s * sr)))
        i1 = min(samples.size, int(round(e * sr)))
        if i1 > i0:
            if chunks and gap.size > 0:
                chunks.append(gap)
            chunks.append(samples[i0:i1])
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def merge_segments(raw_segments: list[dict], max_gap: float = 0.5) -> list[dict]:
    if not raw_segments:
        return []
    ordered = sorted(raw_segments, key=lambda s: (s["start"], s["end"]))
    merged = [dict(ordered[0])]
    for seg in ordered[1:]:
        prev = merged[-1]
        if seg["speaker"] == prev["speaker"] and seg["start"] - prev["end"] < max_gap:
            prev["end"] = max(prev["end"], seg["end"])
        else:
            merged.append(dict(seg))
    for seg in merged:
        seg["start"] = round(float(seg["start"]), 3)
        seg["end"] = round(float(seg["end"]), 3)
    return merged


def merge_similar_clusters(
    raw_segments: list[dict],
    samples: np.ndarray,
    sr: int,
    extractor,
    merge_threshold: float = 0.55,
    min_cluster_speech_sec: float = 0.8,
) -> list[dict]:
    if not raw_segments or extractor is None:
        return raw_segments

    def group_segs(segs):
        groups: dict[str, list[dict]] = {}
        for s in segs:
            groups.setdefault(s["speaker"], []).append(s)
        return groups

    def cluster_dur(segs):
        return sum(max(0.0, s["end"] - s["start"]) for s in segs)

    groups = group_segs(raw_segments)
    if len(groups) <= 1:
        return raw_segments

    # Drop ultra-short noise clusters when substantial speech clusters exist
    durations = {k: cluster_dur(v) for k, v in groups.items()}
    has_substantial = any(d >= min_cluster_speech_sec for d in durations.values())
    if has_substantial:
        keep_keys = {k for k, d in durations.items() if d >= min_cluster_speech_sec}
        raw_segments = [s for s in raw_segments if s["speaker"] in keep_keys]
        groups = group_segs(raw_segments)

    if len(groups) <= 1:
        return raw_segments

    embeddings: dict[str, np.ndarray] = {}
    for spk, segs in groups.items():
        audio = collect_speaker_audio(samples, segs, max_total_sec=20.0, gap_sec=0.08, sr=sr)
        vec = compute_embedding(extractor, audio, sr)
        if vec is not None:
            embeddings[spk] = vec

    while len(embeddings) > 1:
        keys = sorted(embeddings.keys())
        best_pair = None
        best_sim = -1.0
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                sim = cosine_similarity(embeddings[keys[i]], embeddings[keys[j]])
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (keys[i], keys[j])
        if best_pair is None or best_sim < merge_threshold:
            break
        k_keep, k_drop = best_pair
        # Keep the cluster with more speech
        if cluster_dur(groups[k_drop]) > cluster_dur(groups[k_keep]):
            k_keep, k_drop = k_drop, k_keep
        groups[k_keep].extend(groups[k_drop])
        del groups[k_drop]
        del embeddings[k_drop]
        for s in raw_segments:
            if s["speaker"] == k_drop:
                s["speaker"] = k_keep
        merged_audio = collect_speaker_audio(samples, groups[k_keep], max_total_sec=20.0, gap_sec=0.08, sr=sr)
        merged_vec = compute_embedding(extractor, merged_audio, sr)
        if merged_vec is not None:
            embeddings[k_keep] = merged_vec

    # Renumber remaining clusters cleanly by first appearance
    ordered = sorted(raw_segments, key=lambda s: (s["start"], s["end"]))
    remap: dict[str, str] = {}
    for s in ordered:
        old = s["speaker"]
        if old not in remap:
            remap[old] = f"SPEAKER_{len(remap):02d}"
        s["speaker"] = remap[old]
    return ordered


def cmd_diarize(args) -> dict:
    audio_path = Path(args.audio_path)
    if not audio_path.is_absolute():
        audio_path = (PROJECT_ROOT / audio_path).resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    stem = validate_safe_stem(audio_path.stem)
    db = load_people_db()
    embeddings = load_all_embeddings()

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "decoded.wav"
        log_err(f"Decoding {audio_path.name} -> 16 kHz mono WAV ...")
        decode_audio_to_wav(audio_path, wav_path)
        samples, sr = read_wav_float32(wav_path)

    duration_sec = round(float(samples.size) / float(sr), 3) if sr else 0.0
    raw_segments: list[dict] = []

    if duration_sec >= 0.5:
        diarizer = build_diarizer(num_speakers=args.num_speakers, threshold=args.threshold)
        log_err(f"Running offline speaker diarization ({duration_sec:.1f}s) ...")
        diar_result = diarizer.process(samples.tolist())
        if hasattr(diar_result, "sort_by_start_time"):
            items = list(diar_result.sort_by_start_time())
        else:
            items = list(diar_result)

        cluster_map: dict[int, str] = {}
        for item in items:
            cid = int(item.speaker)
            if cid not in cluster_map:
                cluster_map[cid] = f"SPEAKER_{len(cluster_map):02d}"
            raw_segments.append(
                {
                    "start": float(item.start),
                    "end": float(item.end),
                    "speaker": cluster_map[cid],
                }
            )

        if not raw_segments:
            raw_segments = [{"start": 0.0, "end": duration_sec, "speaker": "SPEAKER_00"}]

    segments = merge_segments(raw_segments, max_gap=0.5)

    extractor = build_extractor() if segments else None
    if args.num_speakers is None and extractor is not None and len({s["speaker"] for s in segments}) > 1:
        before_n = len({s["speaker"] for s in segments})
        segments = merge_segments(
            merge_similar_clusters(segments, samples, sr, extractor),
            max_gap=0.5,
        )
        after_n = len({s["speaker"] for s in segments})
        if after_n != before_n:
            log_err(f"Merged similar clusters: {before_n} -> {after_n} speaker(s).")

    unid_stem_dir = UNIDENTIFIED_DIR / stem
    if unid_stem_dir.exists():
        shutil.rmtree(unid_stem_dir)

    speakers_info: dict[str, dict] = {}
    speaker_order: list[str] = []
    segs_by_speaker: dict[str, list[dict]] = {}
    for seg in segments:
        spk = seg["speaker"]
        if spk not in segs_by_speaker:
            segs_by_speaker[spk] = []
            speaker_order.append(spk)
        segs_by_speaker[spk].append(seg)

    for spk in speaker_order:
        spk_segs = segs_by_speaker[spk]
        total_speech_sec = round(sum(max(0.0, s["end"] - s["start"]) for s in spk_segs), 2)

        emb_audio = collect_speaker_audio(samples, spk_segs, max_total_sec=20.0, gap_sec=0.08, sr=sr)
        preview_audio = collect_speaker_audio(samples, spk_segs, max_total_sec=12.0, gap_sec=0.15, sr=sr)

        preview_rel = None
        if preview_audio.size > 0:
            clip_path = unid_stem_dir / f"{spk}.wav"
            write_wav_int16(clip_path, preview_audio, sr)
            preview_rel = rel_posix(clip_path)

        vec = compute_embedding(extractor, emb_audio, sr) if extractor is not None else None
        match = match_embedding(vec, db, embeddings, speaker_fallback_label(spk))

        speakers_info[spk] = {
            **match,
            "preview_clip": preview_rel,
            "total_speech_sec": total_speech_sec,
            "segment_count": len(spk_segs),
        }

    result = {
        "version": 1,
        "recording_stem": stem,
        "source_audio": rel_posix(audio_path),
        "duration_sec": duration_sec,
        "diarized_at": utc_now_iso(),
        "speakers": speakers_info,
        "segments": segments,
    }

    out_path = DIARIZATION_DIR / f"{stem}.json"
    write_json_atomic(out_path, result)
    log_err(f"Saved diarization to {rel_posix(out_path)} ({len(speaker_order)} speaker(s), {len(segments)} segment(s)).")
    return result


def recompute_person_embedding(person: dict) -> dict:
    pid = validate_safe_id(person["id"])
    person_sample_dir = SAMPLES_DIR / pid
    wavs = sorted(person_sample_dir.glob("*.wav")) if person_sample_dir.exists() else []
    extractor = build_extractor()

    vectors: list[np.ndarray] = []
    valid_rel_samples: list[str] = []
    for wav in wavs:
        try:
            samples, sr = read_wav_float32(wav)
            vec = compute_embedding(extractor, samples, sr)
            if vec is not None:
                vectors.append(vec)
                valid_rel_samples.append(rel_posix(wav))
        except Exception as exc:
            log_err(f"Warning: could not embed {wav.name}: {exc}")

    emb_path = EMBEDDINGS_DIR / f"{pid}.json"
    if not vectors:
        emb_path.unlink(missing_ok=True)
        person["samples"] = [rel_posix(w) for w in wavs]
        return {"enrolled_clips": 0, "has_embedding": False}

    avg_vec = l2_normalize(np.mean(np.stack(vectors, axis=0), axis=0))
    write_json_atomic(
        emb_path,
        {
            "version": 1,
            "person_id": pid,
            "model": EMB_MODEL.name,
            "sample_count": len(vectors),
            "updated_at": utc_now_iso(),
            "embedding": [round(float(x), 7) for x in avg_vec.tolist()],
        },
    )
    person["samples"] = [rel_posix(w) for w in wavs]
    person["updated_at"] = utc_now_iso()
    return {"enrolled_clips": len(vectors), "has_embedding": True, "dim": int(avg_vec.size)}


def enroll_audio_into_person(
    db: dict,
    person: dict,
    audio_path: Path,
    start: float | None = None,
    end: float | None = None,
    source_recording: str | None = None,
) -> dict:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio sample not found: {audio_path}")
    pid = validate_safe_id(person["id"])
    person_dir = SAMPLES_DIR / pid
    person_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    tag = slugify(source_recording or audio_path.stem)[:32]
    dst_wav = person_dir / f"{ts}_{tag}.wav"
    decode_audio_to_wav(audio_path, dst_wav, start=start, end=end)

    stats = recompute_person_embedding(person)
    save_people_db(db)
    return {
        "person_id": pid,
        "name": person["name"],
        "saved_sample": rel_posix(dst_wav),
        **stats,
    }


def add_person_record(
    db: dict,
    name: str,
    relationship: str = "other",
    role: str = "",
    company: str = "",
    aliases: list[str] | None = None,
    notes: str = "",
) -> dict:
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Person name cannot be empty.")
    rel = (relationship or "other").strip().lower()
    if rel not in VALID_RELATIONSHIPS:
        raise ValueError(f"Invalid relationship {rel!r}. Expected one of: {', '.join(VALID_RELATIONSHIPS)}")
    now = utc_now_iso()
    person = {
        "id": unique_person_id(db, clean_name),
        "name": clean_name,
        "relationship": rel,
        "role": (role or "").strip(),
        "company": (company or "").strip(),
        "aliases": aliases or [],
        "notes": (notes or "").strip(),
        "samples": [],
        "created_at": now,
        "updated_at": now,
    }
    db["people"].append(person)
    save_people_db(db)
    return person


def format_mmss(sec: float) -> str:
    total = max(0, int(round(float(sec))))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def render_transcript_md(stem: str) -> Path:
    stem = validate_safe_stem(stem)
    t_path = TRANSCRIPTS_DIR / f"{stem}.transcript.json"
    if not t_path.exists():
        raise FileNotFoundError(f"Transcript JSON not found: {t_path}")

    data = json.loads(t_path.read_text(encoding="utf-8"))
    db = load_people_db()
    people_by_id = {p["id"]: p for p in db.get("people", [])}

    speakers = data.get("speakers", {})
    resolved_names: dict[str, str] = {}
    participant_lines: list[str] = []

    for spk_key, info in speakers.items():
        pid = info.get("person_id")
        person = people_by_id.get(pid) if pid else None
        display = person["name"] if person else (info.get("name") or speaker_fallback_label(spk_key))
        resolved_names[spk_key] = display

        extras = []
        if person:
            if person.get("relationship"):
                extras.append(person["relationship"])
            role_company = " at ".join(x for x in [person.get("role"), person.get("company")] if x)
            if role_company:
                extras.append(role_company)
        status = info.get("status")
        if status and status != "confirmed":
            if info.get("score") is not None:
                extras.append(f"{status}, score {info['score']:.2f}")
            else:
                extras.append(status)
        suffix = f" ({', '.join(extras)})" if extras else ""
        participant_lines.append(f"- **{display}**{suffix}")

    title = (data.get("title") or "").strip() or data.get("recording_stem", stem)
    category = (data.get("category") or "").strip()
    tags = data.get("tags") if isinstance(data.get("tags"), list) else []
    summary = (data.get("summary") or "").strip()
    key_topics = data.get("key_topics") if isinstance(data.get("key_topics"), list) else []

    lines = [
        f"# {title}",
        "",
        f"- **Recording:** `{data.get('recording_stem', stem)}`",
        f"- **Recorded:** {data.get('recorded_at') or 'Unknown'}",
        f"- **Duration:** {format_mmss(data.get('duration_sec', 0))}",
        f"- **Language:** {data.get('language') or 'auto'}",
    ]
    if category:
        lines.append(f"- **Category:** {category}")
    if tags:
        lines.append(f"- **Tags:** {', '.join(str(t) for t in tags if str(t).strip())}")
    lines.extend([
        f"- **Source Audio:** `{data.get('source_audio', '')}`",
        "",
    ])
    if summary:
        lines.extend(["## Summary", "", summary, ""])
    if key_topics:
        lines.extend(["## Key Topics", ""])
        for topic in key_topics:
            if str(topic).strip():
                lines.append(f"- {str(topic).strip()}")
        lines.append("")
    lines.extend([
        "## Participants",
        "",
    ])
    if participant_lines:
        lines.extend(participant_lines)
    else:
        lines.append("- None detected")

    lines.extend(["", "## Transcript", ""])

    for seg in data.get("segments", []):
        spk_key = seg.get("speaker", "SPEAKER_00")
        name = resolved_names.get(spk_key, speaker_fallback_label(spk_key))
        ts = format_mmss(seg.get("start", 0))
        text = (seg.get("text") or "").strip()
        lines.append(f"[{ts}] **{name}:** {text}")
        lines.append("")

    md_path = TRANSCRIPTS_DIR / f"{stem}.md"
    write_text_atomic(md_path, "\n".join(lines).rstrip() + "\n")
    return md_path


def replace_whole_label(text: str, old_label: str, new_label: str) -> str:
    if not old_label or old_label == new_label:
        return text
    pattern = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(old_label) + r"(?![A-Za-z0-9_])")
    return pattern.sub(lambda _m: new_label, text)


def propagate_name_change_to_transcripts(person_id: str, old_name: str, new_name: str) -> list[str]:
    updated = []
    if not TRANSCRIPTS_DIR.exists():
        return updated
    for t_path in sorted(TRANSCRIPTS_DIR.glob("*.transcript.json")):
        data = json.loads(t_path.read_text(encoding="utf-8"))
        changed = False
        for info in data.get("speakers", {}).values():
            if info.get("person_id") == person_id and info.get("name") != new_name:
                info["name"] = new_name
                changed = True
        if changed:
            write_json_atomic(t_path, data)
            stem = t_path.name[: -len(".transcript.json")]
            render_transcript_md(stem)
            summary_path = OUTPUTS_DIR / f"{stem}.summary.md"
            if summary_path.exists() and old_name and old_name != new_name:
                st = summary_path.read_text(encoding="utf-8")
                new_st = replace_whole_label(st, old_name, new_name)
                if new_st != st:
                    write_text_atomic(summary_path, new_st)
            updated.append(stem)
    return updated


def cmd_people_list(_args) -> dict:
    db = load_people_db()
    people_out = []
    for p in db["people"]:
        emb_path = EMBEDDINGS_DIR / f"{p['id']}.json"
        has_emb = emb_path.exists()
        sample_count = len(p.get("samples", []))
        if has_emb:
            try:
                emb_meta = json.loads(emb_path.read_text(encoding="utf-8"))
                sample_count = max(sample_count, int(emb_meta.get("sample_count", 0)))
            except Exception:
                pass
        people_out.append({**p, "has_embedding": has_emb, "sample_count": sample_count})
    return {"thresholds": db["thresholds"], "people": people_out}


def cmd_people_add(args) -> dict:
    db = load_people_db()
    person = add_person_record(
        db,
        name=args.name,
        relationship=args.relationship,
        role=args.role or "",
        company=args.company or "",
        aliases=parse_aliases(args.aliases),
        notes=args.notes or "",
    )
    enroll_info = None
    if args.sample:
        sample_path = Path(args.sample)
        if not sample_path.is_absolute():
            sample_path = (PROJECT_ROOT / sample_path).resolve()
        enroll_info = enroll_audio_into_person(db, person, sample_path)
    return {"person": person, "enrollment": enroll_info}


def cmd_people_update(args) -> dict:
    db = load_people_db()
    person = find_person(db, args.person_id)
    if not person:
        raise KeyError(f"Person not found: {args.person_id}")

    old_name = person["name"]
    if args.name is not None:
        clean = args.name.strip()
        if not clean:
            raise ValueError("Name cannot be empty.")
        person["name"] = clean
    if args.relationship is not None:
        rel = args.relationship.strip().lower()
        if rel not in VALID_RELATIONSHIPS:
            raise ValueError(f"Invalid relationship {rel!r}.")
        person["relationship"] = rel
    if args.role is not None:
        person["role"] = args.role.strip()
    if args.company is not None:
        person["company"] = args.company.strip()
    if args.aliases is not None:
        person["aliases"] = parse_aliases(args.aliases)
    if args.notes is not None:
        person["notes"] = args.notes.strip()

    person["updated_at"] = utc_now_iso()
    save_people_db(db)

    propagated = []
    if args.propagate and person["name"] != old_name:
        propagated = propagate_name_change_to_transcripts(person["id"], old_name, person["name"])
    return {"person": person, "propagated_recordings": propagated}


def cmd_people_delete(args) -> dict:
    db = load_people_db()
    person = find_person(db, args.person_id)
    if not person:
        raise KeyError(f"Person not found: {args.person_id}")
    pid = validate_safe_id(person["id"])
    db["people"] = [p for p in db["people"] if p["id"] != pid]
    save_people_db(db)

    emb_path = EMBEDDINGS_DIR / f"{pid}.json"
    emb_path.unlink(missing_ok=True)
    sample_dir = SAMPLES_DIR / pid
    if sample_dir.exists():
        shutil.rmtree(sample_dir)

    return {"deleted": True, "id": pid, "name": person["name"]}


def cmd_enroll(args) -> dict:
    db = load_people_db()
    person = find_person(db, args.person)
    if not person:
        raise KeyError(f"Person not found: {args.person}")
    audio_path = Path(args.audio)
    if not audio_path.is_absolute():
        audio_path = (PROJECT_ROOT / audio_path).resolve()
    return enroll_audio_into_person(
        db,
        person,
        audio_path,
        start=args.start,
        end=args.end,
        source_recording=args.source_recording,
    )


def cmd_assign(args) -> dict:
    stem = validate_safe_stem(args.recording)
    speaker_key = args.speaker.strip()
    db = load_people_db()

    person = find_person(db, args.person)
    created = False
    if not person:
        if not args.create:
            raise KeyError(f"Person not found: {args.person}. Pass --create to add them.")
        person = add_person_record(
            db,
            name=args.person,
            relationship=args.relationship or "other",
            role=args.role or "",
            company=args.company or "",
            notes=args.notes or "",
        )
        created = True

    d_path = DIARIZATION_DIR / f"{stem}.json"
    t_path = TRANSCRIPTS_DIR / f"{stem}.transcript.json"
    if not d_path.exists() and not t_path.exists():
        raise FileNotFoundError(f"Neither diarization nor transcript found for recording: {stem}")

    preview_clip_rel = None
    old_labels: set[str] = {speaker_key, speaker_fallback_label(speaker_key)}
    old_person_id = None

    if d_path.exists():
        d_data = json.loads(d_path.read_text(encoding="utf-8"))
        spk_entry = d_data.setdefault("speakers", {}).setdefault(speaker_key, {})
        old_person_id = spk_entry.get("person_id")
        if spk_entry.get("display_name"):
            old_labels.add(spk_entry["display_name"])
        preview_clip_rel = spk_entry.get("preview_clip")

        spk_entry["status"] = "confirmed"
        spk_entry["person_id"] = person["id"]
        spk_entry["display_name"] = person["name"]
        spk_entry["score"] = 1.0
        spk_entry["suggested_person_id"] = person["id"]
        spk_entry["suggested_name"] = person["name"]
        write_json_atomic(d_path, d_data)

    if not preview_clip_rel:
        candidate = UNIDENTIFIED_DIR / stem / f"{speaker_key}.wav"
        if candidate.exists():
            preview_clip_rel = rel_posix(candidate)

    enrolled = None
    if not args.no_enroll and preview_clip_rel:
        clip_path = PROJECT_ROOT / preview_clip_rel
        if clip_path.exists():
            enrolled = enroll_audio_into_person(db, person, clip_path, source_recording=stem)

    md_path = None
    if t_path.exists():
        t_data = json.loads(t_path.read_text(encoding="utf-8"))
        t_spk = t_data.setdefault("speakers", {}).setdefault(speaker_key, {})
        if not old_person_id:
            old_person_id = t_spk.get("person_id")
        if t_spk.get("name"):
            old_labels.add(t_spk["name"])
        t_spk["person_id"] = person["id"]
        t_spk["name"] = person["name"]
        t_spk["status"] = "confirmed"
        t_spk["score"] = 1.0
        write_json_atomic(t_path, t_data)
        md_path = render_transcript_md(stem)

    summary_updated = False
    summary_path = OUTPUTS_DIR / f"{stem}.summary.md"
    if summary_path.exists():
        text = summary_path.read_text(encoding="utf-8")
        new_text = text
        for label in sorted(old_labels, key=len, reverse=True):
            # Avoid accidentally replacing unrelated existing person names unless reassigning away from them
            if (
                label.startswith("SPEAKER_")
                or label.startswith("Speaker ")
                or (old_person_id and old_person_id != person["id"])
            ):
                new_text = replace_whole_label(new_text, label, person["name"])
        if new_text != text:
            write_text_atomic(summary_path, new_text)
            summary_updated = True

    return {
        "recording_stem": stem,
        "speaker": speaker_key,
        "person_id": person["id"],
        "person_name": person["name"],
        "created_person": created,
        "enrolled": enrolled,
        "transcript_md": rel_posix(md_path) if md_path else None,
        "summary_updated": summary_updated,
    }


def cmd_reassign_segment(args) -> dict:
    stem = validate_safe_stem(args.recording)
    t_path = TRANSCRIPTS_DIR / f"{stem}.transcript.json"
    if not t_path.exists():
        raise FileNotFoundError(f"Transcript JSON not found: {t_path}")

    db = load_people_db()
    person = find_person(db, args.person)
    if not person:
        if not args.create:
            raise KeyError(f"Person not found: {args.person}. Pass --create to add them.")
        person = add_person_record(db, name=args.person)

    t_data = json.loads(t_path.read_text(encoding="utf-8"))
    segments = t_data.get("segments", [])
    idx = int(args.segment_index)
    if idx < 0 or idx >= len(segments):
        raise IndexError(f"segment-index {idx} out of range (0..{len(segments) - 1})")

    speakers = t_data.setdefault("speakers", {})
    target_key = None
    for k, info in speakers.items():
        if info.get("person_id") == person["id"]:
            target_key = k
            break
    if not target_key:
        target_key = f"MANUAL_{person['id']}"
        speakers[target_key] = {
            "person_id": person["id"],
            "name": person["name"],
            "status": "confirmed",
            "score": 1.0,
            "suggested_name": person["name"],
            "preview_clip": None,
        }

    segments[idx]["speaker"] = target_key
    write_json_atomic(t_path, t_data)
    md_path = render_transcript_md(stem)

    return {
        "recording_stem": stem,
        "segment_index": idx,
        "speaker_key": target_key,
        "person_id": person["id"],
        "person_name": person["name"],
        "transcript_md": rel_posix(md_path),
    }


def cmd_rescore(args) -> dict:
    db = load_people_db()
    embeddings = load_all_embeddings()
    extractor = build_extractor() if embeddings else None

    if args.recording:
        stem = validate_safe_stem(args.recording)
        files = [DIARIZATION_DIR / f"{stem}.json"]
        if not files[0].exists():
            raise FileNotFoundError(f"Diarization file not found: {files[0]}")
    else:
        files = sorted(DIARIZATION_DIR.glob("*.json")) if DIARIZATION_DIR.exists() else []

    updated_recordings = []
    for d_path in files:
        d_data = json.loads(d_path.read_text(encoding="utf-8"))
        stem = d_data.get("recording_stem") or d_path.stem
        changed = False
        t_path = TRANSCRIPTS_DIR / f"{stem}.transcript.json"
        t_data = json.loads(t_path.read_text(encoding="utf-8")) if t_path.exists() else None
        t_changed = False

        for spk_key, info in d_data.get("speakers", {}).items():
            if info.get("status") == "confirmed":
                continue
            vec = None
            clip_rel = info.get("preview_clip")
            if extractor is not None and clip_rel:
                clip_path = PROJECT_ROOT / clip_rel
                if clip_path.exists():
                    samples, sr = read_wav_float32(clip_path)
                    vec = compute_embedding(extractor, samples, sr)

            match = match_embedding(vec, db, embeddings, speaker_fallback_label(spk_key))
            if any(info.get(k) != v for k, v in match.items()):
                info.update(match)
                changed = True

            if t_data is not None and spk_key in t_data.get("speakers", {}):
                tspk = t_data["speakers"][spk_key]
                if tspk.get("status") != "confirmed":
                    tspk["person_id"] = match["person_id"]
                    tspk["name"] = match["display_name"]
                    tspk["status"] = match["status"]
                    tspk["score"] = match["score"]
                    tspk["suggested_name"] = match["suggested_name"]
                    t_changed = True

        if changed:
            write_json_atomic(d_path, d_data)
            updated_recordings.append(stem)
        if t_changed and t_data is not None:
            write_json_atomic(t_path, t_data)
            render_transcript_md(stem)

    return {"checked": len(files), "updated": len(updated_recordings), "recordings": updated_recordings}


def cmd_rebuild_transcript(args) -> dict:
    md_path = render_transcript_md(args.stem)
    return {"recording_stem": args.stem, "transcript_md": rel_posix(md_path)}


def cmd_update_meta(args) -> dict:
    stem = validate_safe_stem(args.recording)
    t_path = TRANSCRIPTS_DIR / f"{stem}.transcript.json"
    if not t_path.exists():
        raise FileNotFoundError(f"Transcript JSON not found: {t_path}")
    data = json.loads(t_path.read_text(encoding="utf-8"))
    if args.title is not None:
        data["title"] = args.title.strip()
    if args.category is not None:
        data["category"] = args.category.strip()
    if args.tags is not None:
        data["tags"] = parse_aliases(args.tags)
    if args.summary is not None:
        data["summary"] = args.summary.strip()
    write_json_atomic(t_path, data)
    md_path = render_transcript_md(stem)
    return {
        "recording_stem": stem,
        "title": data.get("title", ""),
        "category": data.get("category", ""),
        "tags": data.get("tags", []),
        "summary": data.get("summary", ""),
        "transcript_md": rel_posix(md_path),
    }


def apply_dictionary_to_text(text: str, entries: list[dict]) -> tuple[str, int]:
    if not text or not entries:
        return text, 0

    # Collect (alias, canonical_term, case_sensitive) pairs and apply longest aliases first
    rules: list[tuple[str, str, bool]] = []
    for entry in entries:
        term = (entry.get("term") or "").strip()
        if not term:
            continue
        case_sensitive = bool(entry.get("case_sensitive", False))
        for raw_alias in entry.get("aliases", []) or []:
            alias = str(raw_alias).strip()
            if not alias:
                continue
            if case_sensitive and alias == term:
                continue
            rules.append((alias, term, case_sensitive))

    rules.sort(key=lambda r: len(r[0]), reverse=True)

    result = text
    total_replacements = 0
    for alias, term, case_sensitive in rules:
        flags = 0 if case_sensitive else re.IGNORECASE
        pattern = re.compile(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", flags)

        def _repl(match: re.Match) -> str:
            nonlocal total_replacements
            if match.group(0) != term:
                total_replacements += 1
            return term

        result = pattern.sub(_repl, result)

    return result, total_replacements


def apply_dictionary_to_transcripts(
    recording_stem: str | None = None,
    entry_id: str | None = None,
) -> dict:
    db = load_dictionary_db()
    entries = db.get("entries", [])
    if entry_id:
        entry_id = validate_safe_id(entry_id)
        entries = [e for e in entries if e["id"] == entry_id]
        if not entries:
            raise ValueError(f"Dictionary entry not found: {entry_id}")

    if not TRANSCRIPTS_DIR.exists():
        return {"checked": 0, "updated": 0, "replacements": 0, "recordings": []}

    if recording_stem:
        stem = validate_safe_stem(recording_stem)
        t_files = [TRANSCRIPTS_DIR / f"{stem}.transcript.json"]
        t_files = [p for p in t_files if p.exists()]
    else:
        t_files = sorted(TRANSCRIPTS_DIR.glob("*.transcript.json"))

    updated_recordings: list[str] = []
    total_replacements = 0

    for t_path in t_files:
        stem = t_path.name[: -len(".transcript.json")]
        data = json.loads(t_path.read_text(encoding="utf-8"))
        file_replacements = 0

        for field in ("title", "summary"):
            val = data.get(field)
            if isinstance(val, str) and val:
                new_val, cnt = apply_dictionary_to_text(val, entries)
                if cnt > 0 and new_val != val:
                    data[field] = new_val
                    file_replacements += cnt

        for list_field in ("key_topics", "action_items"):
            items = data.get(list_field)
            if isinstance(items, list):
                new_items = []
                for item in items:
                    if isinstance(item, str) and item:
                        new_item, cnt = apply_dictionary_to_text(item, entries)
                        if cnt > 0 and new_item != item:
                            file_replacements += cnt
                        new_items.append(new_item)
                    else:
                        new_items.append(item)
                data[list_field] = new_items

        for seg in data.get("segments", []):
            txt = seg.get("text")
            if isinstance(txt, str) and txt:
                new_txt, cnt = apply_dictionary_to_text(txt, entries)
                if cnt > 0 and new_txt != txt:
                    seg["text"] = new_txt
                    file_replacements += cnt

        rec_changed = False
        if file_replacements > 0:
            write_json_atomic(t_path, data)
            render_transcript_md(stem)
            rec_changed = True

        summary_path = OUTPUTS_DIR / f"{stem}.summary.md"
        if summary_path.exists():
            st = summary_path.read_text(encoding="utf-8")
            new_st, scnt = apply_dictionary_to_text(st, entries)
            if scnt > 0 and new_st != st:
                write_text_atomic(summary_path, new_st)
                file_replacements += scnt
                rec_changed = True

        if rec_changed:
            updated_recordings.append(stem)
            total_replacements += file_replacements

    return {
        "checked": len(t_files),
        "updated": len(updated_recordings),
        "replacements": total_replacements,
        "recordings": updated_recordings,
    }


def _parse_bool_flag(val: str | bool | None) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    low = str(val).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {val!r}")


def cmd_dictionary_list(_args) -> dict:
    db = load_dictionary_db()
    entries = sorted(db.get("entries", []), key=lambda e: (e.get("term") or "").lower())
    return {"entries": entries, "count": len(entries)}


def cmd_dictionary_add(args) -> dict:
    db = load_dictionary_db()
    clean_term = (args.term or "").strip()
    if not clean_term:
        raise ValueError("Dictionary term cannot be empty.")
    category = (args.category or "term").strip().lower()
    if category not in VALID_DICT_CATEGORIES:
        raise ValueError(
            f"Invalid category {category!r}. Expected one of: {', '.join(VALID_DICT_CATEGORIES)}"
        )
    for existing in db.get("entries", []):
        if existing.get("term", "").strip().lower() == clean_term.lower():
            raise ValueError(f"Dictionary term already exists: {existing['term']!r} (id: {existing['id']})")

    now = utc_now_iso()
    entry = {
        "id": unique_dict_id(db, clean_term),
        "term": clean_term,
        "category": category,
        "aliases": parse_aliases(args.aliases),
        "pronunciation": (args.pronunciation or "").strip(),
        "notes": (args.notes or "").strip(),
        "case_sensitive": bool(args.case_sensitive),
        "created_at": now,
        "updated_at": now,
    }
    db["entries"].append(entry)
    save_dictionary_db(db)

    applied = None
    if getattr(args, "apply", False) and entry["aliases"]:
        applied = apply_dictionary_to_transcripts(entry_id=entry["id"])

    return {"entry": entry, "applied": applied}


def cmd_dictionary_update(args) -> dict:
    db = load_dictionary_db()
    entry_id = validate_safe_id(args.entry_id)
    entry = next((e for e in db.get("entries", []) if e["id"] == entry_id), None)
    if entry is None:
        raise ValueError(f"Dictionary entry not found: {entry_id}")

    if args.term is not None:
        clean_term = args.term.strip()
        if not clean_term:
            raise ValueError("Dictionary term cannot be empty.")
        for other in db.get("entries", []):
            if other["id"] != entry_id and other.get("term", "").strip().lower() == clean_term.lower():
                raise ValueError(f"Another dictionary entry already uses term {other['term']!r}.")
        entry["term"] = clean_term
    if args.category is not None:
        cat = args.category.strip().lower()
        if cat not in VALID_DICT_CATEGORIES:
            raise ValueError(
                f"Invalid category {cat!r}. Expected one of: {', '.join(VALID_DICT_CATEGORIES)}"
            )
        entry["category"] = cat
    if args.aliases is not None:
        entry["aliases"] = parse_aliases(args.aliases)
    if args.pronunciation is not None:
        entry["pronunciation"] = args.pronunciation.strip()
    if args.notes is not None:
        entry["notes"] = args.notes.strip()
    if args.case_sensitive is not None:
        entry["case_sensitive"] = bool(_parse_bool_flag(args.case_sensitive))

    entry["updated_at"] = utc_now_iso()
    save_dictionary_db(db)

    applied = None
    if getattr(args, "apply", False) and entry.get("aliases"):
        applied = apply_dictionary_to_transcripts(entry_id=entry["id"])

    return {"entry": entry, "applied": applied}


def cmd_dictionary_delete(args) -> dict:
    db = load_dictionary_db()
    entry_id = validate_safe_id(args.entry_id)
    entry = next((e for e in db.get("entries", []) if e["id"] == entry_id), None)
    if entry is None:
        raise ValueError(f"Dictionary entry not found: {entry_id}")
    db["entries"] = [e for e in db.get("entries", []) if e["id"] != entry_id]
    save_dictionary_db(db)
    return {"deleted": entry_id, "term": entry["term"]}


def cmd_dictionary_apply(args) -> dict:
    return apply_dictionary_to_transcripts(
        recording_stem=getattr(args, "recording", None),
        entry_id=getattr(args, "entry", None),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local sherpa-onnx speaker diarization and voiceprint manager.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Download and verify local sherpa-onnx ONNX models.")
    p_setup.add_argument("--json", action="store_true")

    p_diar = sub.add_parser("diarize", help="Run offline speaker diarization and voiceprint matching.")
    p_diar.add_argument("audio_path")
    p_diar.add_argument("--num-speakers", type=int, default=None)
    p_diar.add_argument("--threshold", type=float, default=0.85)
    p_diar.add_argument("--json", action="store_true")

    p_people = sub.add_parser("people", help="Manage people directory.")
    psub = p_people.add_subparsers(dest="people_cmd", required=True)

    p_plist = psub.add_parser("list")
    p_plist.add_argument("--json", action="store_true")

    p_padd = psub.add_parser("add")
    p_padd.add_argument("--name", required=True)
    p_padd.add_argument("--relationship", default="other", choices=VALID_RELATIONSHIPS)
    p_padd.add_argument("--role", default="")
    p_padd.add_argument("--company", default="")
    p_padd.add_argument("--aliases", default="")
    p_padd.add_argument("--notes", default="")
    p_padd.add_argument("--sample", default=None)
    p_padd.add_argument("--json", action="store_true")

    p_pupd = psub.add_parser("update")
    p_pupd.add_argument("person_id")
    p_pupd.add_argument("--name", default=None)
    p_pupd.add_argument("--relationship", default=None, choices=VALID_RELATIONSHIPS)
    p_pupd.add_argument("--role", default=None)
    p_pupd.add_argument("--company", default=None)
    p_pupd.add_argument("--aliases", default=None)
    p_pupd.add_argument("--notes", default=None)
    p_pupd.add_argument("--propagate", action="store_true")
    p_pupd.add_argument("--json", action="store_true")

    p_pdel = psub.add_parser("delete")
    p_pdel.add_argument("person_id")
    p_pdel.add_argument("--json", action="store_true")

    p_enroll = sub.add_parser("enroll", help="Enroll an audio clip into a person's voiceprint.")
    p_enroll.add_argument("--person", required=True)
    p_enroll.add_argument("--audio", required=True)
    p_enroll.add_argument("--start", type=float, default=None)
    p_enroll.add_argument("--end", type=float, default=None)
    p_enroll.add_argument("--source-recording", default=None)
    p_enroll.add_argument("--json", action="store_true")

    p_assign = sub.add_parser("assign", help="Assign a detected speaker to a person and learn their voice.")
    p_assign.add_argument("--recording", required=True)
    p_assign.add_argument("--speaker", required=True)
    p_assign.add_argument("--person", required=True)
    p_assign.add_argument("--create", action="store_true")
    p_assign.add_argument("--relationship", default=None, choices=VALID_RELATIONSHIPS)
    p_assign.add_argument("--role", default=None)
    p_assign.add_argument("--company", default=None)
    p_assign.add_argument("--notes", default=None)
    p_assign.add_argument("--no-enroll", action="store_true")
    p_assign.add_argument("--json", action="store_true")

    p_rseg = sub.add_parser("reassign-segment", help="Reassign a single transcript segment's speaker.")
    p_rseg.add_argument("--recording", required=True)
    p_rseg.add_argument("--segment-index", type=int, required=True)
    p_rseg.add_argument("--person", required=True)
    p_rseg.add_argument("--create", action="store_true")
    p_rseg.add_argument("--json", action="store_true")

    p_rescore = sub.add_parser("rescore", help="Re-match unconfirmed speakers against updated voiceprints.")
    p_rescore.add_argument("--recording", default=None)
    p_rescore.add_argument("--json", action="store_true")

    p_rebuild = sub.add_parser("rebuild-transcript", help="Render transcript Markdown from transcript JSON.")
    p_rebuild.add_argument("stem")
    p_rebuild.add_argument("--json", action="store_true")

    p_meta = sub.add_parser("update-meta", help="Update overview metadata on a transcript JSON and re-render Markdown.")
    p_meta.add_argument("--recording", required=True)
    p_meta.add_argument("--title", default=None)
    p_meta.add_argument("--category", default=None)
    p_meta.add_argument("--tags", default=None)
    p_meta.add_argument("--summary", default=None)
    p_meta.add_argument("--json", action="store_true")

    p_dict = sub.add_parser("dictionary", help="Manage custom transcription dictionary and terminology.")
    dsub = p_dict.add_subparsers(dest="dict_cmd", required=True)

    p_dlist = dsub.add_parser("list")
    p_dlist.add_argument("--json", action="store_true")

    p_dadd = dsub.add_parser("add")
    p_dadd.add_argument("--term", required=True)
    p_dadd.add_argument("--category", default="term", choices=VALID_DICT_CATEGORIES)
    p_dadd.add_argument("--aliases", default="")
    p_dadd.add_argument("--pronunciation", default="")
    p_dadd.add_argument("--notes", default="")
    p_dadd.add_argument("--case-sensitive", action="store_true")
    p_dadd.add_argument("--apply", action="store_true")
    p_dadd.add_argument("--json", action="store_true")

    p_dupd = dsub.add_parser("update")
    p_dupd.add_argument("entry_id")
    p_dupd.add_argument("--term", default=None)
    p_dupd.add_argument("--category", default=None, choices=VALID_DICT_CATEGORIES)
    p_dupd.add_argument("--aliases", default=None)
    p_dupd.add_argument("--pronunciation", default=None)
    p_dupd.add_argument("--notes", default=None)
    p_dupd.add_argument("--case-sensitive", default=None)
    p_dupd.add_argument("--apply", action="store_true")
    p_dupd.add_argument("--json", action="store_true")

    p_ddel = dsub.add_parser("delete")
    p_ddel.add_argument("entry_id")
    p_ddel.add_argument("--json", action="store_true")

    p_dapply = dsub.add_parser("apply")
    p_dapply.add_argument("--recording", default=None)
    p_dapply.add_argument("--entry", default=None)
    p_dapply.add_argument("--json", action="store_true")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "setup":
            out = cmd_setup(args)
        elif args.command == "diarize":
            out = cmd_diarize(args)
        elif args.command == "people":
            if args.people_cmd == "list":
                out = cmd_people_list(args)
            elif args.people_cmd == "add":
                out = cmd_people_add(args)
            elif args.people_cmd == "update":
                out = cmd_people_update(args)
            elif args.people_cmd == "delete":
                out = cmd_people_delete(args)
            else:
                raise ValueError(f"Unknown people subcommand: {args.people_cmd}")
        elif args.command == "enroll":
            out = cmd_enroll(args)
        elif args.command == "assign":
            out = cmd_assign(args)
        elif args.command == "reassign-segment":
            out = cmd_reassign_segment(args)
        elif args.command == "rescore":
            out = cmd_rescore(args)
        elif args.command == "rebuild-transcript":
            out = cmd_rebuild_transcript(args)
        elif args.command == "update-meta":
            out = cmd_update_meta(args)
        elif args.command == "dictionary":
            if args.dict_cmd == "list":
                out = cmd_dictionary_list(args)
            elif args.dict_cmd == "add":
                out = cmd_dictionary_add(args)
            elif args.dict_cmd == "update":
                out = cmd_dictionary_update(args)
            elif args.dict_cmd == "delete":
                out = cmd_dictionary_delete(args)
            elif args.dict_cmd == "apply":
                out = cmd_dictionary_apply(args)
            else:
                raise ValueError(f"Unknown dictionary subcommand: {args.dict_cmd}")
        else:
            raise ValueError(f"Unknown command: {args.command}")

        if getattr(args, "json", False):
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
        else:
            log_err(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
