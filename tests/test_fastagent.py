import asyncio
import copy
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastagent.config import DEFAULT_CONFIG, is_sensitive_path
from fastagent.compare import cancel_neon_compare, get_compare_job, run_neon_compare, start_neon_compare
from fastagent.editor import edit_file_scoped, write_file_scoped
from fastagent.reader import batch_read, parse_file_spec
from fastagent.reducer import chat_json_detailed, resolve_api_key
from fastagent.repomap import repo_map
from fastagent.search import batch_grep
from fastagent.solver import fast_solve, prefilter_task
from fastagent.telemetry import get_trace, list_runs, record_run, save_feedback


class FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.headers = {"content-type": "text/event-stream"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def aread(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    async def aiter_lines(self):
        if self.status_code >= 400:
            return
        choice = self._payload["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []
        usage = self._payload.get("usage")
        chunks = []
        if content:
            mid = max(1, len(content) // 2)
            chunks.append({"choices": [{"delta": {"content": content[:mid]}, "finish_reason": None}]})
            chunks.append(
                {
                    "choices": [
                        {
                            "delta": {"content": content[mid:]},
                            "finish_reason": None if tool_calls else choice.get("finish_reason", "stop"),
                        }
                    ]
                }
            )
        if tool_calls:
            for idx, tc in enumerate(tool_calls):
                chunks.append(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": idx,
                                            "id": tc["id"],
                                            "type": "function",
                                            "function": {
                                                "name": tc["function"]["name"],
                                                "arguments": tc["function"]["arguments"],
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": choice.get("finish_reason", "tool_calls")
                                if idx == len(tool_calls) - 1
                                else None,
                            }
                        ]
                    }
                )
        if usage:
            chunks.append({"choices": [], "usage": usage})
        for c in chunks:
            yield "data: " + json.dumps(c)
        yield "data: [DONE]"


class FakeAsyncClient:
    def __init__(self, responses: list[FakeResponse]):
        self._responses = list(responses)
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def stream(self, method, url, json=None, headers=None):
        self.calls.append({"method": method, "url": url, "json": json, "headers": headers})
        return self._responses.pop(0)


class FastReadTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = copy.deepcopy(DEFAULT_CONFIG)
        self.cfg["llm"]["keychain_service"] = ""
        self.cfg["llm"]["opencode_db_path"] = ""
        self.cfg["telemetry"]["logs_dir"] = str(self.root / "logs")

    def test_parse_file_spec(self):
        f = self.root / "demo.py"
        f.write_text("a\nb\nc\n")
        self.assertEqual(parse_file_spec(f"{f}:1-2"), (str(f), 1, 2))
        self.assertEqual(parse_file_spec({"path": str(f), "start_line": 2, "end_line": 3}), (str(f), 2, 3))

    def test_sensitive_path_filter(self):
        self.assertTrue(is_sensitive_path(self.root / ".env"))
        self.assertTrue(is_sensitive_path(self.root / ".env.production"))
        self.assertFalse(is_sensitive_path(self.root / ".env.example"))
        self.assertTrue(is_sensitive_path(self.root / ".ssh" / "id_rsa"))
        self.assertTrue(is_sensitive_path(self.root / "mcp_config.json"))
        self.assertFalse(is_sensitive_path(self.root / "app.py"))

    def test_resolve_api_key_from_opencode_sqlite(self):
        db_path = self.root / "opencode.db"
        con = sqlite3.connect(db_path)
        con.execute("CREATE TABLE credential (id TEXT, integration_id TEXT, value TEXT, active INTEGER, time_updated INTEGER)")
        con.execute(
            "INSERT INTO credential VALUES (?, ?, ?, ?, ?)",
            ("c1", "example-provider", json.dumps({"type": "api", "key": "sk-test-opencode"}), 1, 100),
        )
        con.commit()
        con.close()
        llm_cfg = copy.deepcopy(self.cfg["llm"])
        llm_cfg["opencode_db_path"] = str(db_path)
        llm_cfg["opencode_integration_id"] = "example-provider"
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_api_key(llm_cfg), "sk-test-opencode")

    async def test_batch_read_raw_and_errors(self):
        f1 = self.root / "a.py"
        f1.write_text("line1\nline2\nline3\n")
        f2 = self.root / "bin.dat"
        f2.write_bytes(b"\x00\x01\x02\x03")
        f3 = self.root / ".env"
        f3.write_text("SECRET=123\n")
        missing = self.root / "missing.py"

        res = await batch_read([f"{f1}:2-3", str(f2), str(f3), str(missing)], self.cfg)
        self.assertEqual(res["mode"], "raw")
        self.assertFalse(res["truncated"])
        self.assertEqual(res["files_read"], 1)
        self.assertEqual(res["files"][0]["content"], "L2: line2\nL3: line3")
        statuses = {Path(e["path"]).name: e["status"] for e in res["errors"]}
        self.assertEqual(statuses["bin.dat"], "binary_skipped")
        self.assertEqual(statuses[".env"], "denied_sensitive")
        self.assertEqual(statuses["missing.py"], "missing")

    async def test_batch_read_over_budget_fallback_without_key(self):
        f1 = self.root / "big.txt"
        f1.write_text("\n".join(f"row {i} " + ("x" * 60) for i in range(40)))
        self.cfg["max_raw_bytes"] = 600
        with patch.dict(os.environ, {}, clear=True):
            res = await batch_read([str(f1)], self.cfg, query="find row 10")
        self.assertEqual(res["mode"], "raw_truncated")
        self.assertEqual(res["reducer_status"], "unconfigured")
        self.assertTrue(res["truncated"])

    async def test_batch_read_reduced_with_mock_llm_max(self):
        f1 = self.root / "big1.py"
        f1.write_text("\n".join(f"def fn_{i}(): return {i}" for i in range(80)))
        self.cfg["max_raw_bytes"] = 200
        fake_resp = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "relevant": True,
                                    "hits": [
                                        {
                                            "file": str(f1),
                                            "lines": "L11",
                                            "evidence": "def fn_10(): return 10",
                                        }
                                    ],
                                }
                            )
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 20,
                    "total_tokens": 70,
                    "completion_tokens_details": {"reasoning_tokens": 12},
                },
            },
        )
        fake_client = FakeAsyncClient([fake_resp])
        with patch.dict(os.environ, {"FASTAGENT_API_KEY": "sk-test"}):
            with patch("fastagent.reducer.make_async_client", return_value=fake_client):
                res = await batch_read([str(f1)], self.cfg, query="where is fn_10")
        self.assertEqual(res["mode"], "reduced")
        self.assertEqual(res["worker_effort"], "max")
        self.assertEqual(len(res["findings"]), 1)
        self.assertEqual(res["findings"][0]["lines"], "L11")
        self.assertEqual(res["reducer_usage"]["reasoning_tokens"], 12)
        self.assertEqual(fake_client.calls[0]["json"]["reasoning_effort"], "max")
        self.assertTrue(fake_client.calls[0]["json"]["stream"])

    async def test_fast_solve_happy_path_low_to_max(self):
        f1 = self.root / "calc.py"
        f1.write_text("def add(a, b):\n    return a + b\n")
        dec_resp = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {"route": "deepseek", "confidence": 0.92, "reason": "Scoped coding task."}
                            )
                        },
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45},
            },
        )
        work_resp = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "status": "ok",
                                    "answer": "Use assert add(1, 2) == 3",
                                    "citations": [f"{f1}:L1-L2"],
                                    "caveats": "",
                                }
                            )
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 60,
                    "completion_tokens": 40,
                    "total_tokens": 100,
                    "completion_tokens_details": {"reasoning_tokens": 25},
                },
            },
        )
        fake_client = FakeAsyncClient([dec_resp, work_resp])
        with patch.dict(os.environ, {"FASTAGENT_API_KEY": "sk-test"}):
            with patch("fastagent.solver.make_async_client", return_value=fake_client):
                res = await fast_solve("Write a unit test", self.cfg, files=[str(f1)])
        self.assertEqual(res["route"], "deepseek")
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["decision_effort"], "low")
        self.assertEqual(res["worker_effort"], "max")
        self.assertEqual(fake_client.calls[0]["json"]["reasoning_effort"], "low")
        self.assertEqual(fake_client.calls[1]["json"]["reasoning_effort"], "max")
        self.assertTrue(fake_client.calls[0]["json"]["stream"])
        self.assertTrue(fake_client.calls[1]["json"]["stream"])
        self.assertIn("Use assert add", res["answer"])

    async def test_fast_solve_neon_rejection_skips_worker(self):
        dec_resp = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {"route": "neon", "confidence": 0.95, "reason": "Requires UI and architecture."}
                            )
                        },
                    }
                ],
                "usage": {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37},
            },
        )
        fake_client = FakeAsyncClient([dec_resp])
        with patch.dict(os.environ, {"FASTAGENT_API_KEY": "sk-test"}):
            with patch("fastagent.solver.make_async_client", return_value=fake_client):
                res = await fast_solve("Design system architecture and edit config", self.cfg, cwd=str(self.root))
        self.assertEqual(res["route"], "neon")
        self.assertEqual(res["status"], "local_required")
        self.assertEqual(len(fake_client.calls), 1)

    async def test_fast_solve_worker_error_falls_back_to_neon(self):
        dec_resp = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {"route": "deepseek", "confidence": 0.9, "reason": "Scoped task."}
                            )
                        },
                    }
                ],
                "usage": {"total_tokens": 20},
            },
        )
        work_resp = FakeResponse(500, {"error": "server error"})
        fake_client = FakeAsyncClient([dec_resp, work_resp])
        with patch.dict(os.environ, {"FASTAGENT_API_KEY": "sk-test"}):
            with patch("fastagent.solver.make_async_client", return_value=fake_client):
                res = await fast_solve("Read and analyze code snippet", self.cfg, cwd=str(self.root))
        self.assertEqual(res["route"], "neon")
        self.assertEqual(res["status"], "local_required")
        self.assertEqual(res["error"], "worker_http_500")

    async def test_prefilter_rule_skip_zero_llm_calls(self):
        ok1, r1 = prefilter_task("今天天气怎么样", "", None, "")
        self.assertFalse(ok1)
        self.assertEqual(r1, "no_workspace_or_files")
        ok2, r2 = prefilter_task("打开网页点击登录按钮并截图", str(self.root), None, "")
        self.assertFalse(ok2)
        self.assertEqual(r2, "host_browser_or_external_tool_task")
        ok3, r3 = prefilter_task("Read buggy.py and fix the off-by-one bug", str(self.root), None, "")
        self.assertTrue(ok3)
        self.assertEqual(r3, "sweet_spot_candidate")

        fake_client = FakeAsyncClient([])
        with patch.dict(os.environ, {"FASTAGENT_API_KEY": "sk-test"}):
            with patch("fastagent.solver.make_async_client", return_value=fake_client):
                res = await fast_solve("今天天气怎么样", self.cfg)
        self.assertEqual(res["status"], "local_required")
        self.assertEqual(res["decision"], "rule_skip")
        self.assertEqual(len(fake_client.calls), 0)

    def test_editor_scoped_edit_write_and_security(self):
        target_file = self.root / "mod.py"
        target_file.write_text("x = 1\ny = 1\n")
        amb = edit_file_scoped("mod.py", "1", "2", self.root)
        self.assertEqual(amb["status"], "ambiguous_target")
        ok_edit = edit_file_scoped("mod.py", "x = 1", "x = 2", self.root)
        self.assertEqual(ok_edit["status"], "ok")
        self.assertIn("-x = 1", ok_edit["diff"])
        self.assertIn("+x = 2", ok_edit["diff"])
        self.assertEqual(target_file.read_text(), "x = 2\ny = 1\n")

        ok_write = write_file_scoped("sub/new.py", "def hi():\n    return 1\n", self.root)
        self.assertEqual(ok_write["status"], "ok")
        self.assertTrue(ok_write["created"])
        self.assertTrue((self.root / "sub" / "new.py").exists())

        esc = write_file_scoped("../escape.py", "bad", self.root)
        self.assertEqual(esc["status"], "outside_workspace")
        env_blk = write_file_scoped(".env", "SECRET=1", self.root)
        self.assertEqual(env_blk["status"], "denied_sensitive")
        git_blk = edit_file_scoped(".git/config", "a", "b", self.root)
        self.assertEqual(git_blk["status"], "denied_sensitive")

    async def test_fast_solve_v2_multiturn_read_write_agent(self):
        buggy = self.root / "buggy.py"
        buggy.write_text("def add_one(x):\n    return x + 2\n")
        dec_resp = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {"route": "deepseek", "confidence": 0.95, "reason": "Scoped single-file bug fix."}
                            )
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )
        turn1 = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {"id": "tc1", "type": "function", "function": {"name": "repo_map", "arguments": "{}"}},
                                {
                                    "id": "tc2",
                                    "type": "function",
                                    "function": {"name": "batch_read", "arguments": json.dumps({"files": ["buggy.py"]})},
                                },
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
            },
        )
        turn2 = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "tc3",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps(
                                            {"path": "buggy.py", "target": "return x + 2", "replacement": "return x + 1"}
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
            },
        )
        turn3 = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Fixed add_one in buggy.py:L1-L2."},
                    }
                ],
                "usage": {"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75},
            },
        )
        fake_client = FakeAsyncClient([dec_resp, turn1, turn2, turn3])
        with patch.dict(os.environ, {"FASTAGENT_API_KEY": "sk-test"}):
            with patch("fastagent.solver.make_async_client", return_value=fake_client):
                res = await fast_solve("Read buggy.py and fix the add_one bug", self.cfg, cwd=str(self.root))
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["route"], "deepseek")
        self.assertEqual(res["turns"], 3)
        self.assertEqual(res["tool_calls_count"], 3)
        self.assertEqual(buggy.read_text(), "def add_one(x):\n    return x + 1\n")
        self.assertEqual(len(res["files_modified"]), 1)
        self.assertEqual(res["files_modified"][0]["rel_path"], "buggy.py")
        tr = get_trace(self.cfg, res["request_id"])
        self.assertEqual(len(tr["agent_steps"]), 3)
        self.assertEqual(len(tr["files_modified"]), 1)
        listed = list_runs(self.cfg)
        self.assertEqual(listed["kpis"]["total_runs"], 1)

    async def test_fast_solve_v2_allow_write_false_omits_write_tools(self):
        (self.root / "a.py").write_text("x = 1\n")
        dec_resp = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {"route": "deepseek", "confidence": 0.9, "reason": "Read-only code review."}
                            )
                        },
                    }
                ],
                "usage": {"total_tokens": 20},
            },
        )
        turn1 = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Reviewed a.py:L1."},
                    }
                ],
                "usage": {"total_tokens": 20},
            },
        )
        fake_client = FakeAsyncClient([dec_resp, turn1])
        with patch.dict(os.environ, {"FASTAGENT_API_KEY": "sk-test"}):
            with patch("fastagent.solver.make_async_client", return_value=fake_client):
                res = await fast_solve(
                    "Read a.py and summarize it",
                    self.cfg,
                    cwd=str(self.root),
                    allow_write=False,
                )
        self.assertEqual(res["status"], "ok")
        tool_names = [t["function"]["name"] for t in fake_client.calls[1]["json"]["tools"]]
        self.assertIn("repo_map", tool_names)
        self.assertIn("batch_read", tool_names)
        self.assertNotIn("edit_file", tool_names)
        self.assertNotIn("write_file", tool_names)

    async def test_batch_grep_and_repo_map(self):
        sub = self.root / "pkg"
        sub.mkdir()
        (sub / "mod.py").write_text("class Auth:\n    def check(self):\n        return 'ok'\n")
        (sub / "util.js").write_text("export function parseToken(x) { return x; }\n")
        (self.root / "package-lock.json").write_text('{"name": "Auth"}\n')
        (self.root / "bundle.min.js").write_text("function Auth(){return 1}\n")
        (self.root / ".env").write_text("Auth=secret\n")

        grep_res = await batch_grep(str(self.root), ["Auth", "parseToken"], self.cfg)
        self.assertEqual(grep_res["mode"], "raw")
        combined = "\n".join(m["output"] for m in grep_res["matches"])
        self.assertIn("mod.py", combined)
        self.assertIn("util.js", combined)
        self.assertNotIn("package-lock.json", combined)
        self.assertNotIn("bundle.min.js", combined)
        self.assertNotIn(".env", combined)

        targeted_res = await batch_grep(str(self.root), ["Auth"], self.cfg, glob="*.min.js")
        self.assertIn("bundle.min.js", targeted_res["matches"][0]["output"])

        grep_trace = get_trace(self.cfg, grep_res["request_id"])
        self.assertEqual(grep_trace["root"], str(self.root.resolve()))
        self.assertEqual(grep_trace["patterns"], ["Auth", "parseToken"])
        resolved_names = {Path(p).name for p in grep_trace["files_resolved"]}
        self.assertEqual(resolved_names, {"mod.py", "util.js"})
        self.assertEqual(len(grep_trace["matches"]), 2)
        self.assertGreaterEqual(grep_trace["matches"][0]["match_lines"], 1)
        self.assertIn("Auth", grep_trace["matches"][0]["preview"])
        self.assertIn("parseToken", grep_trace["matches"][1]["preview"])

        map_res = await repo_map(str(self.root), self.cfg)
        paths = {f["path"]: f["symbols"] for f in map_res["files"]}
        self.assertIn("pkg/mod.py", paths)
        self.assertIn("class Auth (L1)", paths["pkg/mod.py"])
        self.assertIn("  def Auth.check (L2)", paths["pkg/mod.py"])
        self.assertIn("pkg/util.js", paths)
        self.assertIn("parseToken (L1)", paths["pkg/util.js"])
        self.assertNotIn(".env", paths)

        map_trace = get_trace(self.cfg, map_res["request_id"])
        self.assertEqual(map_trace["root"], str(self.root.resolve()))
        self.assertIn(str((sub / "mod.py").resolve()), map_trace["files_resolved"])
        self.assertTrue(any(rf["path"] == "pkg/mod.py" for rf in map_trace["repo_files"]))

    def test_telemetry_retention_kpis_and_feedback(self):
        self.cfg["telemetry"]["max_traces"] = 2
        for idx, (rid, st, ms) in enumerate([("aaaaaa01", "ok", 1000), ("aaaaaa02", "local_required", 2000), ("aaaaaa03", "ok", 3000)]):
            record_run(
                self.cfg,
                {"request_id": rid, "tool": "fast_solve", "route": "deepseek" if st == "ok" else "neon", "status": st, "total_ms": ms, "reasoning_tokens": 100 * (idx + 1), "tok_per_s": 50.0},
                {"task": f"t{idx}", "file_specs": []},
            )
        traces = list((self.root / "logs" / "traces").glob("*.json"))
        self.assertEqual(len(traces), 2)
        mode = (self.root / "logs" / "events.jsonl").stat().st_mode & 0o777
        self.assertEqual(mode, 0o600)
        fb = save_feedback(self.cfg, "aaaaaa03", "win", "great")
        self.assertEqual(fb["status"], "ok")
        listed = list_runs(self.cfg)
        self.assertEqual(listed["kpis"]["total_runs"], 3)
        self.assertEqual(listed["kpis"]["sweet_spot_hits"], 2)
        self.assertEqual(listed["runs"][0]["request_id"], "aaaaaa03")
        self.assertEqual(listed["runs"][0]["feedback_label"], "win")
        tr = get_trace(self.cfg, "aaaaaa03")
        self.assertEqual(tr["task"], "t2")
        self.assertEqual(tr["feedback"]["label"], "win")

    async def test_chat_json_detailed_and_neon_compare(self):
        f1 = self.root / "sample.py"
        f1.write_text("x = 1\n")
        fake_resp = FakeResponse(
            200,
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "{\"ok\":true}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "completion_tokens_details": {"reasoning_tokens": 8}},
            },
        )
        fake_client = FakeAsyncClient([fake_resp])
        parsed, usage, err, meta = await chat_json_detailed(fake_client, "https://api.example.com/v1/chat/completions", "k", "m", "s", "u", "max", 100)
        self.assertIsNone(err)
        self.assertEqual(parsed, {"ok": True})
        self.assertEqual(usage["reasoning_tokens"], 8)
        self.assertIn("ttfb_ms", meta)

        record_run(
            self.cfg,
            {"request_id": "bbbbbb01", "tool": "fast_solve", "route": "deepseek", "status": "ok", "total_ms": 5000, "worker_usage": {"completion_tokens": 50, "reasoning_tokens": 30}},
            {"task": "Explain x", "file_specs": [str(f1)], "answer": "x is 1"},
        )

        class FakeProc:
            returncode = 0
            pid = 99999
            async def communicate(self):
                ndjson = "\n".join([
                    json.dumps({"event": "init"}),
                    json.dumps({"event": "result", "result": {"conversation_id": "conv1", "status": "SUCCESS", "response": "Neon says x is 1", "duration_seconds": 10.0, "num_turns": 1, "usage": {"thinking_tokens": 200, "output_tokens": 20}}}),
                ])
                return ndjson.encode(), b""

        with patch("fastagent.compare._resolve_agy", return_value="/usr/bin/true"):
            with patch("fastagent.compare.asyncio.create_subprocess_exec", return_value=FakeProc()):
                cmp_res = await run_neon_compare("bbbbbb01", self.cfg, baseline_model="gemini-4-neon-high")
        self.assertEqual(cmp_res["status"], "SUCCESS")
        self.assertEqual(cmp_res["neon_elapsed_ms"], 10000)
        self.assertEqual(cmp_res["speedup_ratio"], 2.0)
        self.assertEqual(cmp_res["neon_response"], "Neon says x is 1")
        tr = get_trace(self.cfg, "bbbbbb01")
        self.assertEqual(len(tr["comparisons"]), 1)

    async def test_v2_monitor_net_diff_pre_edit_compare_and_kpis(self):
        target = self.root / "multi.py"
        target.write_text("a = 1\nb = 2\n")
        dec_resp = FakeResponse(
            200,
            {
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"route": "deepseek", "confidence": 0.95, "reason": "Scoped edit."})}}],
                "usage": {"total_tokens": 20},
            },
        )
        turn1 = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {"id": "e1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "multi.py", "target": "a = 1", "replacement": "a = 10"})}},
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )
        turn2 = FakeResponse(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {"id": "e2", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "multi.py", "target": "b = 2", "replacement": "b = 20"})}},
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35},
            },
        )
        turn3 = FakeResponse(
            200,
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "Updated multi.py:L1-L2."}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
            },
        )
        fake_client = FakeAsyncClient([dec_resp, turn1, turn2, turn3])
        with patch.dict(os.environ, {"FASTAGENT_API_KEY": "sk-test"}):
            with patch("fastagent.solver.make_async_client", return_value=fake_client):
                res = await fast_solve("Edit multi.py a and b values", self.cfg, cwd=str(self.root))
        self.assertEqual(res["status"], "ok")
        self.assertEqual(target.read_text(), "a = 10\nb = 20\n")

        tr = get_trace(self.cfg, res["request_id"])
        self.assertEqual(tr["event"]["stage"], "agent_ok")
        self.assertIn("Edit multi.py", tr["event"]["task_preview"])
        self.assertEqual(len(tr["turns_detail"]), 3)
        self.assertEqual(tr["turns_detail"][0]["tool_names"], ["edit_file"])
        self.assertIn("output_preview", tr["agent_steps"][0])
        net_diff = tr["files_modified"][0]["diff"]
        self.assertIn("-a = 1", net_diff)
        self.assertIn("+a = 10", net_diff)
        self.assertIn("-b = 2", net_diff)
        self.assertIn("+b = 20", net_diff)
        resolved_key = str(target.resolve())
        self.assertEqual(tr["files_before"][resolved_key]["content"], "a = 1\nb = 2\n")

        captured_prompts = []

        class FakeProc:
            returncode = 0
            pid = 99998
            async def communicate(self):
                return json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "Neon diff", "duration_seconds": 8.0, "num_turns": 1, "usage": {}}}).encode(), b""

        def fake_exec(*args, **kwargs):
            captured_prompts.append(args[-1])
            return FakeProc()

        with patch("fastagent.compare._resolve_agy", return_value="/usr/bin/true"):
            with patch("fastagent.compare.asyncio.create_subprocess_exec", side_effect=fake_exec):
                cmp_res = await run_neon_compare(res["request_id"], self.cfg)
        self.assertTrue(cmp_res["used_pre_edit_snapshot"])
        self.assertIn("-a = 1", cmp_res["fast_diffs"])
        self.assertIn("L1: a = 1", captured_prompts[0])
        self.assertNotIn("a = 10", captured_prompts[0])

        record_run(self.cfg, {"request_id": "cccccc01", "tool": "batch_grep", "route": "local", "status": "ok", "total_ms": 5}, {})
        await fast_solve("今天天气怎么样", self.cfg)
        self.assertEqual(save_feedback(self.cfg, res["request_id"], "edit_error", "bad")["status"], "ok")
        listed_ds = list_runs(self.cfg, deepseek_only=True)
        self.assertEqual(listed_ds["kpis"]["visible_runs"], 1)
        self.assertEqual(listed_ds["kpis"]["rule_skipped_count"], 1)
        self.assertEqual(listed_ds["kpis"]["write_runs_count"], 1)
        self.assertEqual(listed_ds["kpis"]["avg_turns"], 3.0)
        self.assertEqual(listed_ds["kpis"]["win_rate"], 0.0)
        self.assertEqual(len(listed_ds["runs"]), 1)
        self.assertEqual(listed_ds["runs"][0]["route"], "deepseek")
        self.assertEqual(len(list_runs(self.cfg, deepseek_only=True, stage_filter="write_runs")["runs"]), 1)
        self.assertEqual(len(list_runs(self.cfg, deepseek_only=True, stage_filter="read_runs")["runs"]), 0)
        self.assertEqual(len(list_runs(self.cfg, deepseek_only=True, stage_filter="rule_skip")["runs"]), 1)

    async def test_async_neon_compare_job_lifecycle(self):
        f1 = self.root / "x.py"
        f1.write_text("v = 1\n")
        record_run(
            self.cfg,
            {"request_id": "dddddd01", "tool": "fast_solve", "route": "deepseek", "status": "ok", "total_ms": 2000},
            {"task": "Explain x.py", "file_specs": [str(f1)], "answer": "v is 1"},
        )

        captured_kwargs = {}

        class FakeStream:
            def __init__(self, lines):
                self._lines = list(lines)

            async def readline(self):
                if not self._lines:
                    return b""
                await asyncio.sleep(0.01)
                return self._lines.pop(0)

            async def read(self):
                return b""

        class FakeStreamingProc:
            returncode = 0
            pid = 99997

            def __init__(self):
                self.stdout = FakeStream(
                    [
                        (json.dumps({"event": "init"}) + "\n").encode(),
                        (json.dumps({"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "v is 1"}}) + "\n").encode(),
                        (json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "Neon v is 1", "duration_seconds": 4.0, "num_turns": 1, "usage": {}}}) + "\n").encode(),
                    ]
                )
                self.stderr = FakeStream([])

            async def wait(self):
                return 0

            def kill(self):
                pass

        def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            return FakeStreamingProc()

        with patch("fastagent.compare._resolve_agy", return_value="/usr/bin/true"):
            with patch("fastagent.compare.asyncio.create_subprocess_exec", side_effect=fake_exec):
                started = start_neon_compare("dddddd01", self.cfg, baseline_model="gemini-4-neon-high")
                self.assertEqual(started["status"], "running")
                cmp_id = started["cmp_id"]
                job = started
                for _ in range(30):
                    await asyncio.sleep(0.02)
                    job = get_compare_job(cmp_id)
                    if job["status"] != "running":
                        break
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["chars_received"], len("v is 1"))
        self.assertEqual(job["comparison"]["neon_response"], "Neon v is 1")
        self.assertEqual(captured_kwargs.get("stdin"), asyncio.subprocess.DEVNULL)
        self.assertGreaterEqual(captured_kwargs.get("limit", 0), 4 * 1024 * 1024)

        class HangingProc:
            returncode = None
            pid = 99996
            stdout = None

            async def communicate(self):
                await asyncio.sleep(10)
                return b"", b""

            async def wait(self):
                return -9

            def kill(self):
                pass

        with patch("fastagent.compare._resolve_agy", return_value="/usr/bin/true"):
            with patch("fastagent.compare.asyncio.create_subprocess_exec", return_value=HangingProc()):
                started2 = start_neon_compare("dddddd01", self.cfg, baseline_model="gemini-4-neon-medium")
                self.assertEqual(started2["status"], "running")
                await asyncio.sleep(0.01)
                cancelled = await cancel_neon_compare(started2["cmp_id"])
                self.assertEqual(cancelled["status"], "cancelled")

    async def test_compare_three_modes_and_recursion_guard(self):
        with patch.dict(os.environ, {"FASTAGENT_DISABLE_RECURSION": "1"}):
            guard_res = await fast_solve("Read a.py and fix bug", self.cfg, cwd=str(self.root))
        self.assertEqual(guard_res["decision"], "rule_skip")
        self.assertEqual(guard_res["reason"], "compare_recursion_guard")

        big_path = str(self.root / "big.py")
        (self.root / "big.py").write_text("line1\nline2\n")
        record_run(
            self.cfg,
            {"request_id": "eeeeee01", "tool": "fast_solve", "route": "deepseek", "status": "ok", "total_ms": 5000},
            {
                "task": "Audit big.py across workspace",
                "cwd": str(self.root),
                "files_resolved": [big_path],
                "answer": "big.py:L1-L2",
            },
        )

        captured = []

        class FakeStream:
            def __init__(self, lines):
                self._lines = list(lines)

            async def readline(self):
                if not self._lines:
                    return b""
                return self._lines.pop(0)

            async def read(self):
                return b""

        class FakeReadonlyProc:
            returncode = 0
            pid = 99995

            def __init__(self):
                self.stdout = FakeStream(
                    [
                        (json.dumps({"event": "init"}) + "\n").encode(),
                        (
                            json.dumps(
                                {
                                    "event": "step_update",
                                    "step_update": {
                                        "step_type": "tool",
                                        "state": "DONE",
                                        "tool_name": "read_file",
                                        "duration_seconds": 0.25,
                                        "tool_info": {"parameters": {"Path": big_path}},
                                    },
                                }
                            )
                            + "\n"
                        ).encode(),
                        (
                            json.dumps(
                                {
                                    "event": "result",
                                    "result": {"status": "SUCCESS", "response": "Verified big.py:L1", "duration_seconds": 2.0, "num_turns": 2, "usage": {}},
                                }
                            )
                            + "\n"
                        ).encode(),
                    ]
                )
                self.stderr = FakeStream([])

            async def wait(self):
                return 0

            def kill(self):
                pass

        def fake_exec(*args, **kwargs):
            captured.append((args, kwargs))
            return FakeReadonlyProc()

        with patch("fastagent.compare._resolve_agy", return_value="/usr/bin/true"):
            with patch("fastagent.compare.asyncio.create_subprocess_exec", side_effect=fake_exec):
                ro_cmp = await run_neon_compare("eeeeee01", self.cfg)
        self.assertEqual(ro_cmp["compare_mode"], "agent_readonly")
        self.assertEqual(ro_cmp["neon_tool_calls_count"], 1)
        self.assertEqual(ro_cmp["neon_tool_calls"][0]["tool"], "read_file")
        args0, kwargs0 = captured[0]
        self.assertIn("--add-dir", args0)
        self.assertIn(str(self.root.resolve()), args0)
        self.assertIn("--settings", args0)
        settings_val = json.loads(args0[args0.index("--settings") + 1])
        self.assertIn("command(rg)", settings_val["permissions"]["allow"])
        self.assertIn("write_file(*)", settings_val["permissions"]["deny"])
        self.assertIn("mcp(*)", settings_val["permissions"]["deny"])
        self.assertEqual(kwargs0["env"]["FASTAGENT_DISABLE_RECURSION"], "1")
        self.assertNotIn("L1: line1", args0[-1])


if __name__ == "__main__":
    unittest.main()
