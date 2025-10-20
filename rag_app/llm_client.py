from openai import OpenAI, Stream
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk


class LlmClient:
    def __init__(self, api_key: str, model: str, url: str | None = None):
        self.client = OpenAI(
            base_url=url or "https://api.openai.com/v1", api_key=api_key
        )
        self.model = model

    def ask(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content.strip()

    def ask_stream(self, prompt: str):
        def stream():
            with self.client.chat.completions.stream(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                for event in stream:
                    if event.choices[0].delta.content:
                        yield event.choices[0].delta.content
        return stream