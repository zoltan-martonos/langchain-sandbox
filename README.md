# LangGraph joke prompt chain

A small command-line example of LangGraph prompt chaining with a local Ollama
chat model. Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and
[Ollama](https://ollama.com/) running on its default local endpoint.

Pull the default model once, then run the workflow:

```bash
ollama pull llama3.2
uv run python joke.py "cats"
```

The workflow generates a joke and passes it through if it contains `?` or `!`.
Otherwise, it improves the joke with wordplay and polishes it with a surprising
twist. Set `OLLAMA_MODEL` to the name of another model already pulled in Ollama:

```bash
OLLAMA_MODEL=qwen2.5:3b uv run python joke.py "cats"
```

The non-network workflow tests run with:

```bash
uv run python -m unittest discover -s tests
```
