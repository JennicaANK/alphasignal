"""
Unit tests for src/agents/nodes.py

Covers the case where upstream agents failed and left `financials` and
`sentiment` as None in the state. No API calls: the RAG pipeline and the
LLM helper are replaced with stubs.
"""

import sys
import types

from src.agents import nodes


def _failed_state(**overrides):
    """State as it looks after extract_financials and analyze_sentiment both failed."""
    state = {
        "ticker":           "AAPL",
        "filing_date":      "2026-11-03",
        "company_name":     "Apple Inc.",
        "financials":       None,
        "sentiment":        None,
        "confidence_score": 0.0,
        "confidence_label": "LOW",
        "needs_recheck":    False,
        "recheck_count":    2,
        "errors":           ["extract_financials failed: boom"],
        "completed_steps":  [],
    }
    state.update(overrides)
    return state


class TestCheckConfidenceWithNone:

    def test_does_not_crash_and_scores_low(self):
        result = nodes.check_confidence(_failed_state(recheck_count=0))
        assert result["confidence_label"] == "LOW"
        assert result["confidence_score"] == 0.0   # 0 metrics, 0 sentiment, minus error penalty
        assert result["needs_recheck"] is True
        assert result["completed_steps"] == ["check_confidence"]


class TestWriteReportWithNone:

    def test_does_not_crash_and_writes_report(self, monkeypatch, tmp_path):
        # Stub the RAG module (would otherwise import chromadb) and the LLM call.
        fake_rag = types.ModuleType("src.rag.rag_pipeline")
        fake_rag.query_rag = lambda q, ticker=None, verbose=True: {
            "answer": "stub answer", "confidence": {"confidence": 0.5},
        }
        monkeypatch.setitem(sys.modules, "src.rag.rag_pipeline", fake_rag)

        prompts = []
        def fake_chat(messages, **kwargs):
            prompts.append(messages[-1]["content"])
            return "## Executive Summary\nstub body"
        monkeypatch.setattr(nodes.llm, "chat", fake_chat)
        monkeypatch.chdir(tmp_path)   # report is written under ./reports

        state  = _failed_state()
        result = nodes.write_report(state)

        assert result["completed_steps"] == ["write_report"]
        assert result["errors"] == state["errors"]           # no new error added
        assert "stub body" in result["report"]
        assert (tmp_path / result["report_path"]).exists()
        assert "Revenue:        N/A" in prompts[0]           # missing data shown as N/A


class TestChatJsonFallback:
    """llm.chat retries without JSON mode when Groq rejects the generation."""

    def _install_fake_groq(self, monkeypatch, fail_json):
        calls = []

        class BadRequestError(Exception):
            pass

        class _Completions:
            def create(self, **kwargs):
                calls.append(kwargs)
                if fail_json and "response_format" in kwargs:
                    raise BadRequestError("Error code: 400 - {'code': 'json_validate_failed'}")
                msg    = types.SimpleNamespace(content='  {"ok": true}  ')
                choice = types.SimpleNamespace(message=msg, finish_reason="stop")
                return types.SimpleNamespace(choices=[choice])

        class Groq:
            def __init__(self, api_key=None):
                self.chat = types.SimpleNamespace(completions=_Completions())

        fake = types.ModuleType("groq")
        fake.Groq, fake.BadRequestError = Groq, BadRequestError
        monkeypatch.setitem(sys.modules, "groq", fake)
        monkeypatch.setenv("GROQ_API_KEY", "test-key")
        return calls

    def test_json_mode_success(self, monkeypatch):
        calls = self._install_fake_groq(monkeypatch, fail_json=False)
        out   = nodes.llm.chat([{"role": "user", "content": "x"}], temperature=0, max_tokens=50, json_mode=True)
        assert out == '{"ok": true}'
        assert len(calls) == 1
        assert calls[0]["response_format"] == {"type": "json_object"}

    def test_falls_back_without_json_mode(self, monkeypatch):
        calls = self._install_fake_groq(monkeypatch, fail_json=True)
        out   = nodes.llm.chat([{"role": "user", "content": "x"}], temperature=0, max_tokens=50, json_mode=True)
        assert nodes.llm.parse_llm_json(out) == {"ok": True}
        assert len(calls) == 2
        assert "response_format" not in calls[1]
