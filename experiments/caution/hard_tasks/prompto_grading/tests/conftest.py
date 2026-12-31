import sys

# The providers these tests do not use count as not installed (they are optional): importing them takes many seconds.
sys.modules.update(dict.fromkeys(["vertexai", "google.generativeai", "anthropic", "ollama", "huggingface_hub"]))
