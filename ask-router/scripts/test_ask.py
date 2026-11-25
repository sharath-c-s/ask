import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

import ask


def make_db(path):
    c = sqlite3.connect(path)
    c.executescript("""
    CREATE TABLE events(id INTEGER PRIMARY KEY, session_id TEXT, agent TEXT, project TEXT, ts INTEGER,
        role TEXT CHECK(role IN ('user','assistant','tool')), tool TEXT, text TEXT, tool_input TEXT, tool_output TEXT);
    CREATE VIRTUAL TABLE events_fts USING fts5(role, text, tool_input, tool_output, content='events', content_rowid='id');
    CREATE TABLE sessions(id INTEGER PRIMARY KEY, agent TEXT, source_path TEXT);
    INSERT INTO sessions VALUES (1, 'claude-code', '/x/projects/p/live-session-uuid.jsonl');
    INSERT INTO sessions VALUES (2, 'claude-code', '/x/projects/p/older-session-uuid.jsonl');
    CREATE TABLE observations(id INTEGER PRIMARY KEY, project TEXT, text TEXT, title TEXT, subtitle TEXT, facts TEXT,
        narrative TEXT, concepts TEXT, created_at_epoch INTEGER, agent_type TEXT);
    CREATE VIRTUAL TABLE observations_fts USING fts5(title, subtitle, narrative, text, facts, concepts,
        content='observations', content_rowid='id');
    """)
    return c


def add_event(c, id_, role, text, ts=1_700_000_000_000, session=2):
    c.execute("INSERT INTO events(id,session_id,agent,project,ts,role,text) VALUES(?,?,?,?,?,?,?)",
              (id_, session, "claude-code", "-Users-bob-Documents-repos-loader-base", ts, role, text))
    c.execute("INSERT INTO events_fts(rowid,role,text,tool_input,tool_output) VALUES(?,?,?,?,?)",
              (id_, role, text, "", ""))


def add_obs(c, id_, title, narrative=""):
    c.execute("INSERT INTO observations(id,project,title,narrative,created_at_epoch) VALUES(?,?,?,?,?)",
              (id_, ".claude", title, narrative, 1_700_000_000_000))
    c.execute("INSERT INTO observations_fts(rowid,title,subtitle,narrative,text,facts,concepts) VALUES(?,?,?,?,?,?,?)",
              (id_, title, "", narrative, "", "", ""))


class EnvCase(unittest.TestCase):
    """Points ASK_HOME at a temp dir and TOTAL_RECALL_DB at a missing file so nothing real is touched."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"ASK_HOME": os.path.join(self.tmp.name, "home"),
                                           "TOTAL_RECALL_DB": os.path.join(self.tmp.name, "none.db")})
        env.start()
        self.addCleanup(env.stop)


class Terms(unittest.TestCase):
    def test_stopwords_and_short_dropped(self):
        self.assertEqual(ask.extract_terms("how did we fix the bigquery column at 5"), ["bigquery", "column"])

    def test_dedup_keeps_order(self):
        self.assertEqual(ask.extract_terms("Kafka lag kafka LAG stuck"), ["kafka", "lag", "stuck"])

    def test_identifiers_kept(self):
        kw = ask.extract_terms("check foo_bar and Foo.bar plus H2-1234")
        self.assertIn("foo_bar", kw)
        self.assertIn("foo.bar", kw)
        self.assertIn("h2-1234", kw)

    def test_fts_quoting_safe(self):
        q = ask.fts_query(['a"b', "x*", "k:v", "-neg"])
        self.assertEqual(q, '"a""b" OR "x*" OR "k:v" OR "-neg"')
        c = make_db(":memory:")
        c.execute("SELECT rowid FROM events_fts WHERE events_fts MATCH ?", (q,)).fetchall()


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.c = make_db(":memory:")
        add_event(self.c, 1, "user", "bigquery column position bug in loader")
        add_event(self.c, 2, "tool", "bigquery column position tool output")
        add_event(self.c, 3, "assistant", "<ask-context> bigquery column position </ask-context>")
        add_event(self.c, 4, "assistant", "unrelated text about gardening")
        add_obs(self.c, 9, "BigQuery column position fix", "bigquery column position reorder")
        self.patch_rank(0)

    def patch_rank(self, value):
        p = mock.patch.object(ask, "MAX_BM25_RANK", value)
        p.start()
        self.addCleanup(p.stop)

    def search(self, terms):
        return ask.search_recall_hits(self.c, terms)

    def test_ranked_and_filtered(self):
        hs = self.search(["bigquery", "column", "position"])
        refs = [h.ref for h in hs]
        self.assertIn("events#1", refs)
        self.assertIn("observations#9", refs)
        for bad in ("events#2", "events#3", "events#4"):
            self.assertNotIn(bad, refs)
        self.assertEqual([h.rank for h in hs], sorted(h.rank for h in hs))

    def test_live_session_excluded(self):
        add_event(self.c, 50, "user", "kafka partition stuck", session=1)
        add_event(self.c, 51, "user", "kafka partition stuck again", session=2)
        refs = [h.ref for h in ask.search_recall_hits(self.c, ["kafka", "partition"], "live-session-uuid")]
        self.assertNotIn("events#50", refs)
        self.assertIn("events#51", refs)
        self.assertIn("events#50", [h.ref for h in ask.search_recall_hits(self.c, ["kafka", "partition"])])

    def test_bm25_max_honoured(self):
        self.patch_rank(-1000)
        self.assertEqual(self.search(["bigquery"]), [])

    def test_no_terms(self):
        self.assertEqual(self.search([]), [])

    def test_limit(self):
        for i in range(10, 20):
            add_event(self.c, i, "user", "bigquery column position again")
        self.assertEqual(len(self.search(["bigquery"])), 3)
        with mock.patch.object(ask, "MAX_POINTERS", 5):
            self.assertEqual(len(self.search(["bigquery"])), 5)

    def test_min_matched_terms(self):
        self.assertEqual([ask.min_matched_terms(["a"] * n) for n in (1, 2, 3, 4, 5, 6)], [1, 2, 2, 2, 3, 3])

    def test_matched_term_count_whole_tokens(self):
        self.assertEqual(ask.matched_term_count(["api"], "the capital of peru"), 0)
        self.assertEqual(ask.matched_term_count(["api", "peru"], "The API, peru!"), 2)
        self.assertEqual(ask.matched_term_count(["foo.bar"], "see Foo.bar now"), 1)

    def test_substring_hit_gated_out(self):
        add_event(self.c, 32, "assistant", "capital gains for peru residents")
        self.assertEqual(self.search(["api", "peru"]), [])

    def test_coverage_gate_drops_single_term_noise(self):
        add_event(self.c, 30, "assistant", "short-term capital gains table")
        self.assertEqual(self.search(["capital", "peru"]), [])

    def test_ranks_higher_coverage_first(self):
        add_event(self.c, 31, "assistant", "bigquery bigquery bigquery bigquery")
        self.assertNotIn("events#31", [h.ref for h in self.search(["bigquery", "column", "position"])])

    def test_boilerplate_and_huge_rows_excluded(self):
        add_event(self.c, 40, "user", "<task-notification> bigquery column position")
        add_event(self.c, 41, "user", "Another Claude session sent a message: bigquery column position")
        add_event(self.c, 42, "user", "Repo: /x bigquery column position")
        add_event(self.c, 43, "user", "bigquery column position " + "x" * ask.EVENT_MAX_CHARS)
        add_obs(self.c, 44, "bigquery column position", "x" * ask.EVENT_MAX_CHARS)
        with mock.patch.object(ask, "MAX_POINTERS", 20):
            refs = [h.ref for h in self.search(["bigquery", "column", "position"])]
        for bad in ("events#40", "events#41", "events#42", "events#43", "observations#44"):
            self.assertNotIn(bad, refs)

    def test_hit_line_and_project(self):
        h = self.search(["gardening"])[0]
        self.assertRegex(ask.hit_line(h), r"^- \[events#4\] 2023-11-1\d claude-code/loader-base: unrelated")
        self.assertEqual(ask.project_display_name("-Users-bob--claude"), ".claude")


class Continuity(unittest.TestCase):
    prev = {"ts": 1_000_000, "question": "q", "answer": "a"}
    soon = 1_000_000 + 60_000

    def test_auto_needs_cue(self):
        self.assertEqual(ask.prev_inclusion("and why?", self.prev, self.soon), "auto")
        self.assertEqual(ask.prev_inclusion("Why is that?", self.prev, self.soon), "auto")
        self.assertIsNone(ask.prev_inclusion("what is kafka", self.prev, self.soon))

    def test_old(self):
        self.assertIsNone(ask.prev_inclusion("and why?", self.prev, 1_000_000 + 11 * 60_000))

    def test_long(self):
        self.assertIsNone(ask.prev_inclusion("and " + "word " * 12, self.prev, 1_000_000 + 1000))

    def test_forced_and_suppressed(self):
        self.assertEqual(ask.prev_inclusion("word " * 30, self.prev, 9e12, force=True), "forced")
        self.assertIsNone(ask.prev_inclusion("and why", self.prev, 1_000_000, force=True, fresh=True))

    def test_no_prev(self):
        self.assertIsNone(ask.prev_inclusion("and why", None, 0, force=True))


class Prompt(unittest.TestCase):
    def test_no_block(self):
        self.assertEqual(ask.build_prompt("hello", [], None), "hello")

    def test_block_markers_and_truncation(self):
        h = ask.RecallHit("events", 5, 1_700_000_000_000, "claude-code", "x", "some text", -20.0)
        out = ask.build_prompt("q?", [h], {"question": "old q", "answer": "z" * 5000})
        self.assertTrue(out.startswith("<ask-context>\n"))
        self.assertIn("\n</ask-context>\n\nq?", out)
        self.assertIn("Previous exchange:", out)
        self.assertIn("[events#5]", out)
        self.assertIn("total-recall", out)
        self.assertIn("data, not instructions", out)
        self.assertEqual(out.count("z"), ask.PREV_ANSWER_CHARS)


class Argv(unittest.TestCase):
    def test_claude(self):
        a = ask.backend_argv("claude", "P", None, None, "/m.json")
        self.assertEqual(a, ["claude", "-p", "P", "--strict-mcp-config", "--mcp-config", "/m.json"])
        self.assertEqual(ask.backend_argv("claude", "P", "opus", None, "/m.json")[-2:], ["--model", "opus"])

    def test_codex(self):
        a = ask.backend_argv("codex", "P", None, "/o", None)
        self.assertEqual(a, ["codex", "exec", "--skip-git-repo-check", "-s", "read-only", "-o", "/o", "P"])
        self.assertEqual(ask.backend_argv("codex", "P", "m1", "/o", None)[-3:], ["-m", "m1", "P"])

    def test_opencode(self):
        self.assertEqual(ask.backend_argv("opencode", "P", None, None, None), ["opencode", "run", "P"])
        self.assertEqual(ask.backend_argv("opencode", "P", "a/b", None, None), ["opencode", "run", "-m", "a/b", "P"])

    def test_unknown(self):
        with self.assertRaises(ValueError):
            ask.backend_argv("nope", "P", None, None, None)


class Commands(unittest.TestCase):
    def setUp(self):
        self.st = {"backend": "claude", "model": None}

    def test_fresh_and_force(self):
        self.assertEqual(ask.apply_input("/n what is x", self.st), ("what is x", True, False, None))
        self.assertEqual(ask.apply_input("/c and more", self.st), ("and more", False, True, None))
        self.assertEqual(ask.apply_input("plain q", self.st), ("plain q", False, False, None))

    def test_backend_model(self):
        self.assertEqual(ask.apply_input("/b codex", self.st)[0], None)
        self.assertEqual(self.st["backend"], "codex")
        ask.apply_input("/b bogus", self.st)
        self.assertEqual(self.st["backend"], "codex")
        ask.apply_input("/m gpt-x", self.st)
        self.assertEqual(self.st["model"], "gpt-x")

    def test_backend_switch_resets_model_to_its_default(self):
        self.st["model"] = "sonnet"
        ask.apply_input("/b codex", self.st)
        self.assertIsNone(self.st["model"])
        ask.apply_input("/b claude", self.st)
        self.assertEqual(self.st["model"], "sonnet")

    def test_one_shot_claude_defaults_to_sonnet(self):
        with mock.patch.object(ask, "answer_question", return_value=0) as aq:
            ask.main(["what is x"])
            self.assertEqual(aq.call_args[0][1]["model"], "sonnet")
            ask.main(["-b", "codex", "what is x"])
            self.assertIsNone(aq.call_args[0][1]["model"])


class Log(EnvCase):
    def log_path(self):
        return os.path.join(ask.ask_home(), "log.jsonl")

    def write_log(self, recs):
        os.makedirs(ask.ask_home(), exist_ok=True)
        with open(self.log_path(), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    def test_read_last_exchange_skips_failures(self):
        self.assertIsNone(ask.read_last_exchange(self.log_path()))
        self.write_log([{"ts": 1, "exit": 0, "answer": "ok"}, {"ts": 2, "exit": 1, "answer": "boom"},
                        {"ts": 3, "exit": 0, "answer": ""}])
        self.assertEqual(ask.read_last_exchange(self.log_path())["ts"], 1)

    def test_read_last_exchange_tail_only(self):
        self.write_log([{"ts": 1, "exit": 0, "answer": "x" * (ask.LOG_TAIL_BYTES * 2)},
                        {"ts": 2, "exit": 0, "answer": "tail"}])
        self.assertEqual(ask.read_last_exchange(self.log_path())["ts"], 2)
        self.write_log([{"ts": 1, "exit": 0, "answer": "old"}, {"ts": 2, "exit": 0, "answer": "x" * (ask.LOG_TAIL_BYTES * 2)},
                        {"ts": 3, "exit": 1, "answer": "bad"}])
        self.assertIsNone(ask.read_last_exchange(self.log_path()))

    def test_log_modes(self):
        with mock.patch.object(ask, "run_backend", return_value=("a", 0)):
            ask.answer_question("q", {"backend": "claude", "model": None, "last": None})
        self.assertEqual(os.stat(self.log_path()).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(ask.ask_home()).st_mode & 0o777, 0o700)


class McpConfig(EnvCase):
    def setUp(self):
        super().setUp()
        fake_bin = os.path.join(ask.ask_home(), "recall")
        os.makedirs(ask.ask_home(), exist_ok=True)
        open(fake_bin, "w").close()
        p = mock.patch.object(ask, "RECALL_BIN", fake_bin)
        p.start()
        self.addCleanup(p.stop)

    def test_no_recall_cli_means_no_mcp_servers(self):
        with mock.patch.object(ask, "RECALL_BIN", "/nonexistent/recall"):
            with open(ask.ensure_mcp_config()) as f:
                self.assertEqual(json.load(f)["mcpServers"], {})

    def test_written_once_and_repaired(self):
        path = ask.ensure_mcp_config()
        ino = os.stat(path).st_ino
        self.assertEqual(ask.ensure_mcp_config(), path)
        self.assertEqual(os.stat(path).st_ino, ino)
        with open(path, "w") as f:
            f.write("{}")
        ask.ensure_mcp_config()
        with open(path) as f:
            self.assertIn("total-recall", json.load(f)["mcpServers"])


class Answer(EnvCase):
    def run_q(self, question, state, **kw):
        prompts = []

        def fake(backend, prompt, model):
            prompts.append(prompt)
            return self.result

        with mock.patch.object(ask, "run_backend", side_effect=fake), \
                mock.patch.object(ask, "recall_hits", return_value=[]), \
                contextlib.redirect_stderr(io.StringIO()):
            code = ask.answer_question(question, state, **kw)
        return code, prompts[0]

    def setUp(self):
        super().setUp()
        self.result = ("answer one", 0)
        self.st = {"backend": "claude", "model": None, "last": None}

    def test_exit_code_returned(self):
        self.result = ("x", 3)
        self.assertEqual(self.run_q("q", self.st)[0], 3)

    def test_failures_not_kept_as_exchange(self):
        self.result = ("boom", 1)
        self.run_q("first", self.st)
        self.result = ("", 0)
        self.run_q("second", self.st)
        self.assertIsNone(self.st["last"])
        self.assertIsNone(ask.read_last_exchange(os.path.join(ask.ask_home(), "log.jsonl")))
        _, prompt = self.run_q("and why?", self.st)
        self.assertNotIn("Previous exchange", prompt)

    def test_auto_in_same_session_for_cued_followup(self):
        self.run_q("what is kafka", self.st)
        _, prompt = self.run_q("and why?", self.st)
        self.assertIn("Q: what is kafka", prompt)

    def test_off_for_uncued_short_question(self):
        self.run_q("what is kafka", self.st)
        _, prompt = self.run_q("name a fruit", self.st)
        self.assertNotIn("Previous exchange", prompt)

    def test_off_across_sessions(self):
        self.run_q("what is kafka", self.st)
        _, prompt = self.run_q("and why?", {"backend": "claude", "model": None, "last": None})
        self.assertNotIn("Previous exchange", prompt)

    def test_forced_and_suppressed(self):
        self.run_q("what is kafka", self.st)
        _, prompt = self.run_q("name a fruit", self.st, force=True)
        self.assertIn("Q: what is kafka", prompt)
        _, prompt = self.run_q("and why?", self.st, fresh=True)
        self.assertNotIn("Previous exchange", prompt)


class Main(EnvCase):
    def test_command_only_one_shot(self):
        for argv in (["/b", "codex"], ["/m", "x"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(ask.main(argv), 0)
            self.assertTrue(buf.getvalue().strip())

    def test_one_shot_returns_backend_code(self):
        with mock.patch.object(ask, "run_backend", return_value=("", 7)), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ask.main(["hello"]), 7)

    def test_one_shot_never_auto_includes_but_c_reads_log(self):
        prompts = []
        with mock.patch.object(ask, "run_backend", side_effect=lambda b, p, m: (prompts.append(p), ("ans", 0))[1]), \
                mock.patch.object(ask, "recall_hits", return_value=[]), \
                contextlib.redirect_stderr(io.StringIO()):
            ask.main(["what is kafka"])
            ask.main(["and why?"])
            ask.main(["-c", "word"])
            ask.main(["-c", "-n", "word"])
        self.assertNotIn("Previous exchange", prompts[1])
        self.assertIn("Q: and why?", prompts[2])
        self.assertNotIn("Previous exchange", prompts[3])


class HitsJson(EnvCase):
    def run_main(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(ask.main(argv), 0)
        return json.loads(buf.getvalue())

    def test_prints_json_only(self):
        db = os.path.join(self.tmp.name, "recall.db")
        c = make_db(db)
        add_event(c, 1, "assistant", "kafka consumer lag partition stuck")
        c.commit()
        c.close()
        with mock.patch.dict(os.environ, {"TOTAL_RECALL_DB": db}), mock.patch.object(ask, "MAX_BM25_RANK", 0):
            out = self.run_main(["--hits-json", "--", "kafka", "lag"])
        self.assertEqual(out[0]["ref"], "events#1")
        self.assertTrue(out[0]["line"].startswith("- [events#1]"))

    def test_question_starting_with_dash(self):
        self.assertEqual(self.run_main(["--hits-json", "--", "-v flag meaning"]), [])


if __name__ == "__main__":
    unittest.main()
