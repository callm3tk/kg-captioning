"""K2a v1. The only sample-specific input to Ollama is the K1 caption."""
from . import prompts
from .k2_refiner import refine
from .ollama_client import OllamaClient, OllamaError

VERSION = "k2a-v1"
EXTENSION = """Preserve the direction and meaning of relationships.
Do not infer a more specific action, ownership,
location or relationship than the original caption states.

Preserve explicit singular and plural distinctions.

Do not include explanations in the final answer.

Return only the rewritten English caption."""
SYSTEM = prompts.SYSTEM + "\n\n" + EXTENSION


def payload(config, caption):
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("Expected a single K1 caption")
    return dict(config, system=SYSTEM, prompt=prompts.USER.format(k1_caption=caption))


def input_bound(caption):
    # Same conservative UTF-8 and template allowance as K2b.
    return len((SYSTEM + prompts.USER.format(k1_caption=caption)).encode("utf8")) + 48


class InstructionClient(OllamaClient):
    def generate(self, caption):
        options = self.config["options"]
        if input_bound(caption) + options["num_predict"] > options["num_ctx"]:
            raise OllamaError("K2a context overflow")
        return self._request("generate", payload(self.config, caption))


def refine_caption(client, image_id, caption):
    row = refine(client, image_id, caption)
    row.update(method="k2a", prompt_version=VERSION, k2a_caption=row.pop("k2_caption"),
               input_token_upper_bound=input_bound(caption))
    return row
