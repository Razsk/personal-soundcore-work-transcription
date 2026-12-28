import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import speaker_profiles as sp  # noqa: E402


class TestPureHelpers(unittest.TestCase):
    def test_slugify_and_unique_person_id(self):
        self.assertEqual(sp.slugify("Alex Jensen"), "alex-jensen")
        self.assertEqual(sp.slugify("  Søren Ø.  "), "soeren-oe")
        self.assertEqual(sp.slugify("!!!"), "person")

        db = {"people": [{"id": "alex", "name": "Alex"}]}
        self.assertEqual(sp.unique_person_id(db, "Alex"), "alex-2")
        db["people"].append({"id": "alex-2", "name": "Alex 2"})
        self.assertEqual(sp.unique_person_id(db, "Alex"), "alex-3")

    def test_parse_aliases_deduplicates_case_insensitively(self):
        self.assertEqual(sp.parse_aliases(None), [])
        self.assertEqual(sp.parse_aliases(""), [])
        self.assertEqual(
            sp.parse_aliases("Al, alex , AL ,  Lex "),
            ["Al", "alex", "Lex"],
        )

    def test_find_person_by_id_name_and_alias(self):
        db = {
            "people": [
                {
                    "id": "alex-j",
                    "name": "Alex Jensen",
                    "aliases": ["AJ", "Lex"],
                }
            ]
        }
        self.assertEqual(sp.find_person(db, "alex-j")["id"], "alex-j")
        self.assertEqual(sp.find_person(db, "alex jensen")["id"], "alex-j")
        self.assertEqual(sp.find_person(db, "aj")["id"], "alex-j")
        self.assertIsNone(sp.find_person(db, "unknown"))

    def test_validate_safe_stem_blocks_path_traversal(self):
        self.assertEqual(
            sp.validate_safe_stem("2026-12-25_18-39-21_abc123"),
            "2026-12-25_18-39-21_abc123",
        )
        for bad in ("", "   ", "../secret", "a/b", "a\\b", ".."):
            with self.assertRaises(ValueError):
                sp.validate_safe_stem(bad)

    def test_validate_safe_id_blocks_invalid_ids(self):
        self.assertEqual(sp.validate_safe_id("alex_1-test"), "alex_1-test")
        for bad in ("", "../etc", "has space", "a/b"):
            with self.assertRaises(ValueError):
                sp.validate_safe_id(bad)

    def test_l2_normalize_and_cosine_similarity(self):
        v = np.array([3.0, 4.0], dtype=np.float32)
        n = sp.l2_normalize(v)
        self.assertAlmostEqual(float(np.linalg.norm(n)), 1.0, places=5)
        self.assertAlmostEqual(sp.cosine_similarity(v, v), 1.0, places=5)
        self.assertAlmostEqual(
            sp.cosine_similarity(
                np.array([1.0, 0.0], dtype=np.float32),
                np.array([0.0, 1.0], dtype=np.float32),
            ),
            0.0,
            places=5,
        )
        self.assertEqual(
            sp.cosine_similarity(
                np.zeros(2, dtype=np.float32),
                np.array([1.0, 0.0], dtype=np.float32),
            ),
            0.0,
        )

    def test_match_embedding_thresholds(self):
        db = {
            "thresholds": {"auto_match": 0.62, "suggest_match": 0.45},
            "people": [{"id": "alice", "name": "Alice"}],
        }
        embeddings = {"alice": np.array([1.0, 0.0], dtype=np.float32)}

        # Strong match -> matched
        res_match = sp.match_embedding(
            np.array([0.95, 0.31], dtype=np.float32), db, embeddings, "Speaker 1"
        )
        self.assertEqual(res_match["status"], "matched")
        self.assertEqual(res_match["person_id"], "alice")

        # Mid match -> suggested
        res_suggest = sp.match_embedding(
            np.array([0.55, 0.835], dtype=np.float32), db, embeddings, "Speaker 1"
        )
        self.assertEqual(res_suggest["status"], "suggested")
        self.assertEqual(res_suggest["suggested_person_id"], "alice")
        self.assertIsNone(res_suggest["person_id"])

        # Low match -> unknown
        res_unknown = sp.match_embedding(
            np.array([0.1, 0.995], dtype=np.float32), db, embeddings, "Speaker 1"
        )
        self.assertEqual(res_unknown["status"], "unknown")
        self.assertIsNone(res_unknown["person_id"])

    def test_speaker_fallback_label_and_format_mmss(self):
        self.assertEqual(sp.speaker_fallback_label("SPEAKER_00"), "Speaker 1")
        self.assertEqual(sp.speaker_fallback_label("SPEAKER_02"), "Speaker 3")
        self.assertEqual(sp.speaker_fallback_label("custom"), "custom")

        self.assertEqual(sp.format_mmss(0), "00:00")
        self.assertEqual(sp.format_mmss(65.4), "01:05")
        self.assertEqual(sp.format_mmss(3661), "01:01:01")

    def test_replace_whole_label(self):
        text = "Speaker 1 met Speaker 10 and Speaker 1."
        self.assertEqual(
            sp.replace_whole_label(text, "Speaker 1", "Alice"),
            "Alice met Speaker 10 and Alice.",
        )

    def test_merge_segments(self):
        raw = [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
            {"start": 1.3, "end": 2.5, "speaker": "SPEAKER_00"},  # gap 0.3 <= 0.5 -> merge
            {"start": 2.6, "end": 4.0, "speaker": "SPEAKER_01"},  # different speaker
            {"start": 5.0, "end": 6.0, "speaker": "SPEAKER_01"},  # gap 1.0 > 0.5 -> separate
        ]
        merged = sp.merge_segments(raw, max_gap=0.5)
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0], {"start": 0.0, "end": 2.5, "speaker": "SPEAKER_00"})
        self.assertEqual(merged[1], {"start": 2.6, "end": 4.0, "speaker": "SPEAKER_01"})
        self.assertEqual(merged[2], {"start": 5.0, "end": 6.0, "speaker": "SPEAKER_01"})


class TestTranscriptRenderingAndPropagation(unittest.TestCase):
    def test_cloud_only_transcript_renders_and_propagates_renames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profiles = root / "00_profiles"
            transcripts = root / "04_transcripts"
            outputs = root / "05_outputs"
            diar = root / ".state" / "diarization"
            for d in (profiles, transcripts, outputs, diar):
                d.mkdir(parents=True, exist_ok=True)

            people_json = profiles / "people.json"
            people_json.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "thresholds": {"auto_match": 0.62, "suggest_match": 0.45},
                        "people": [
                            {
                                "id": "alex",
                                "name": "Alex",
                                "relationship": "colleague",
                                "role": "Engineer",
                                "company": "Acme",
                                "aliases": [],
                                "notes": "",
                                "samples": [],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            stem = "2026-12-27_09-00-00_test_abc123"
            t_json = transcripts / f"{stem}.transcript.json"
            t_json.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "recording_stem": stem,
                        "title": "Architecture Sync",
                        "category": "Work Meeting",
                        "tags": ["sync", "architecture"],
                        "summary": "Alex reviewed the pipeline.",
                        "key_topics": ["Cloud transcription"],
                        "action_items": [],
                        "source_audio": f"03_processed/{stem}.ogg",
                        "recorded_at": "2026-12-27 09:00:00",
                        "duration_sec": 12.0,
                        "language": "en",
                        "transcribed_at": "2026-12-27T09:05:00Z",
                        "speakers": {
                            "SPEAKER_00": {
                                "person_id": "alex",
                                "name": "Alex",
                                "status": "confirmed",
                                "score": None,
                                "suggested_name": None,
                                "preview_clip": None,
                            },
                            "SPEAKER_01": {
                                "person_id": None,
                                "name": "Speaker 2",
                                "status": "unknown",
                                "score": None,
                                "suggested_name": None,
                                "preview_clip": None,
                            },
                        },
                        "segments": [
                            {
                                "start": 0.5,
                                "end": 4.2,
                                "speaker": "SPEAKER_00",
                                "text": "Cloud transcription keeps the CPU cool.",
                            },
                            {
                                "start": 5.0,
                                "end": 8.0,
                                "speaker": "SPEAKER_01",
                                "text": "Agreed.",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            summary_md = outputs / f"{stem}.summary.md"
            summary_md.write_text("Alex led the meeting.\n", encoding="utf-8")

            with mock.patch.multiple(
                sp,
                PEOPLE_JSON=people_json,
                TRANSCRIPTS_DIR=transcripts,
                OUTPUTS_DIR=outputs,
                DIARIZATION_DIR=diar,
            ):
                md_path = sp.render_transcript_md(stem)
                md = md_path.read_text(encoding="utf-8")
                self.assertIn("# Architecture Sync", md)
                self.assertIn("- **Alex** (colleague, Engineer at Acme)", md)
                self.assertIn("- **Speaker 2** (unknown)", md)
                self.assertIn("[00:00] **Alex:** Cloud transcription keeps the CPU cool.", md)
                self.assertIn("[00:05] **Speaker 2:** Agreed.", md)

                # Update person name in people.json and propagate
                db = sp.load_people_db()
                db["people"][0]["name"] = "Alexander"
                sp.save_people_db(db)
                updated = sp.propagate_name_change_to_transcripts("alex", "Alex", "Alexander")
                self.assertIn(stem, updated)
                self.assertIn("Alexander", md_path.read_text(encoding="utf-8"))
                self.assertIn("Alexander led the meeting.", summary_md.read_text(encoding="utf-8"))


class TestCustomDictionary(unittest.TestCase):
    def test_apply_dictionary_to_text_respects_boundaries_longest_match_and_case(self):
        entries = [
            {
                "id": "soundcore-work",
                "term": "Soundcore Work",
                "aliases": ["sound core work"],
                "case_sensitive": False,
            },
            {
                "id": "soundcore",
                "term": "Soundcore",
                "aliases": ["sound core"],
                "case_sensitive": False,
            },
            {
                "id": "aarhus",
                "term": "Aarhus",
                "aliases": ["Århus"],
                "case_sensitive": False,
            },
            {
                "id": "api",
                "term": "API",
                "aliases": ["Api"],
                "case_sensitive": True,
            },
        ]

        text = "Vi brugte sound core work og sound core i århus med Api og api (århusianer)."
        new_text, count = sp.apply_dictionary_to_text(text, entries)
        self.assertEqual(
            new_text,
            "Vi brugte Soundcore Work og Soundcore i Aarhus med API og api (århusianer).",
        )
        self.assertEqual(count, 4)

        # Idempotent on second run
        again_text, again_count = sp.apply_dictionary_to_text(new_text, entries)
        self.assertEqual(again_text, new_text)
        self.assertEqual(again_count, 0)

    def test_dictionary_crud_and_apply_to_transcripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profiles = root / "00_profiles"
            transcripts = root / "04_transcripts"
            outputs = root / "05_outputs"
            for d in (profiles, transcripts, outputs):
                d.mkdir(parents=True, exist_ok=True)

            people_json = profiles / "people.json"
            people_json.write_text(
                json.dumps({"version": 1, "thresholds": {"auto_match": 0.62, "suggest_match": 0.45}, "people": []}),
                encoding="utf-8",
            )
            dict_json = profiles / "dictionary.json"

            stem = "2026-12-27_10-00-00_demo"
            t_json = transcripts / f"{stem}.transcript.json"
            t_json.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "recording_stem": stem,
                        "title": "sound core sync",
                        "category": "Work Meeting",
                        "tags": [],
                        "summary": "Discussed sound core setup.",
                        "key_topics": ["sound core"],
                        "action_items": ["Test sound core"],
                        "source_audio": f"03_processed/{stem}.ogg",
                        "recorded_at": "2026-12-27 10:00:00",
                        "duration_sec": 30.0,
                        "language": "en",
                        "speakers": {
                            "SPEAKER_00": {"person_id": None, "name": "Speaker 1", "status": "unknown", "score": None}
                        },
                        "segments": [
                            {"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00", "text": "We tested sound core today."}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            summary_md = outputs / f"{stem}.summary.md"
            summary_md.write_text("# Summary\nWe tested sound core today.\n", encoding="utf-8")

            with mock.patch.multiple(
                sp,
                PEOPLE_JSON=people_json,
                DICTIONARY_JSON=dict_json,
                TRANSCRIPTS_DIR=transcripts,
                OUTPUTS_DIR=outputs,
            ):
                parser = sp.build_parser()

                # Add
                add_args = parser.parse_args([
                    "dictionary", "add",
                    "--term", "Soundcore",
                    "--category", "product",
                    "--aliases", "sound core, soundкор",
                    "--pronunciation", "sound-kor",
                    "--notes", "Anker brand",
                    "--apply",
                ])
                add_res = sp.cmd_dictionary_add(add_args)
                entry_id = add_res["entry"]["id"]
                self.assertEqual(entry_id, "soundcore")
                self.assertEqual(add_res["applied"]["updated"], 1)
                self.assertGreaterEqual(add_res["applied"]["replacements"], 5)

                # Verify transcript JSON, rendered MD, and summary MD were updated
                updated_t = json.loads(t_json.read_text(encoding="utf-8"))
                self.assertEqual(updated_t["title"], "Soundcore sync")
                self.assertEqual(updated_t["segments"][0]["text"], "We tested Soundcore today.")
                self.assertIn("We tested Soundcore today.", (transcripts / f"{stem}.md").read_text(encoding="utf-8"))
                self.assertIn("We tested Soundcore today.", summary_md.read_text(encoding="utf-8"))

                # List
                list_res = sp.cmd_dictionary_list(parser.parse_args(["dictionary", "list"]))
                self.assertEqual(list_res["count"], 1)

                # Update
                upd_args = parser.parse_args([
                    "dictionary", "update", entry_id,
                    "--notes", "Updated note",
                    "--case-sensitive", "true",
                ])
                upd_res = sp.cmd_dictionary_update(upd_args)
                self.assertEqual(upd_res["entry"]["notes"], "Updated note")
                self.assertTrue(upd_res["entry"]["case_sensitive"])

                # Delete
                del_res = sp.cmd_dictionary_delete(parser.parse_args(["dictionary", "delete", entry_id]))
                self.assertEqual(del_res["deleted"], entry_id)
                self.assertEqual(sp.cmd_dictionary_list(parser.parse_args(["dictionary", "list"]))["count"], 0)


if __name__ == "__main__":
    unittest.main()
