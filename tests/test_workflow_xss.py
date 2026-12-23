"""Regression tests: untrusted trace content must not execute HTML/JS in the workflow iframe."""
import json

import streamlit as st

from src import workflow_ui


def test_render_trace_escapes_untrusted_html(monkeypatch):
    captured = {}
    monkeypatch.setattr(st, "iframe", lambda html, **kwargs: captured.update(html=html, kwargs=kwargs))

    payload = '<img src=x onerror=alert(999)>'
    trace = {
        "tone": "warn",
        "end": "Blocked " + payload,
        "steps": [
            {"id": "user", "ms": 4, "st": "done", "inn": payload, "out": payload,
             "log": "Received " + payload, "matches": [[payload, 0.9]]},
            {"id": "ai", "ms": 1, "st": "done", "stream": payload, "log": "ok"},
        ],
    }
    workflow_ui.render_trace(trace)

    html = captured["html"]
    assert "<img" not in html
    assert "function esc(" in html
    assert "\\u003cimg src=x onerror=alert(999)\\u003e" in html


def test_render_trace_prevents_script_breakout(monkeypatch):
    captured = {}
    monkeypatch.setattr(st, "iframe", lambda html, **kwargs: captured.update(html=html, kwargs=kwargs))

    trace = {"tone": "danger", "end": "</script><script>alert(1)</script>", "steps": []}
    workflow_ui.render_trace(trace)

    html = captured["html"]
    assert "</script><script>alert(1)</script>" not in html
    assert html.count("</script>") == 1
