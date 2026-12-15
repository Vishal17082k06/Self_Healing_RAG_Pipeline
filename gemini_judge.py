from langchain_google_genai import ChatGoogleGenerativeAI


class RagasSafeGemini(ChatGoogleGenerativeAI):
    """Gemini judge that tolerates Ragas 0.1.x.

    Ragas passes `temperature=` into every judge call. langchain-google-genai 0.0.11
    forwards unknown kwargs to ChatSession.send_message_async(), which rejects it with a
    TypeError, so every metric came back NaN. Temperature is already set on the model, so
    dropping the per-call value loses nothing.
    shortcut: stripping one kwarg, remove once langchain-google-genai/ragas are upgraded.
    """

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        kwargs.pop("temperature", None)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        kwargs.pop("temperature", None)
        return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
