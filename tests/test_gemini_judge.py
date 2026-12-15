import asyncio
from unittest import mock

from langchain_google_genai import ChatGoogleGenerativeAI

from gemini_judge import RagasSafeGemini


def _make():
    return RagasSafeGemini(model="gemini-3.6-flash", google_api_key="fake", temperature=0)


def test_async_generate_drops_temperature_kwarg():
    # Ragas passes temperature=... on every judge call; the pinned Gemini wrapper forwards
    # it to send_message_async(), which rejects it (TypeError).
    with mock.patch.object(ChatGoogleGenerativeAI, "_agenerate", new=mock.AsyncMock(return_value="ok")) as parent:
        out = asyncio.run(_make()._agenerate([], temperature=0.5, stop=None))
    assert out == "ok"
    assert "temperature" not in parent.call_args.kwargs


def test_sync_generate_drops_temperature_kwarg():
    with mock.patch.object(ChatGoogleGenerativeAI, "_generate", return_value="ok") as parent:
        out = _make()._generate([], temperature=0.5)
    assert out == "ok"
    assert "temperature" not in parent.call_args.kwargs


def test_parent_private_methods_still_accept_kwargs():
    # RagasSafeGemini overrides underscore (library-internal) methods. If an upgrade renames
    # them or drops **kwargs, the wrapper would silently stop working and every metric would
    # go NaN again, so fail loudly here instead.
    import inspect
    for name in ("_generate", "_agenerate"):
        params = inspect.signature(getattr(ChatGoogleGenerativeAI, name)).parameters
        assert any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()), name
