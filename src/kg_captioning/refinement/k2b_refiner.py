"""K2b v1 uses the frozen K2 transport, validation and timing."""
from .fact_serializer import compact
from .k2_refiner import refine
from .ollama_client import OllamaError
from .prompts import SYSTEM as K2_SYSTEM

VERSION = "k2b-v1"
EXTENSION = """Additional factual context is provided as a
structured representation of the original caption.

Use these facts only to preserve the original
meaning during rewriting.

Entity identifiers are internal references.
Repeated identifiers refer to the same entity.
Different identifiers represent separate references
whose identity should not be assumed to be the same
or necessarily different in the real image.

Preserve the direction and meaning of relationships.
Do not infer a more specific action, ownership,
location or relationship than the provided facts.

Preserve explicit singular and plural distinctions.

Do not include entity identifiers, structured data
or explanations in the final answer.

Return only the rewritten English caption."""
SYSTEM = K2_SYSTEM + "\n\n" + EXTENSION
USER = "Caption:\n{k1_caption}\n\nStructured facts:\n{serialized_facts}"


def prompt(item):
    return USER.format(k1_caption=item["k1_caption"], serialized_facts=compact(item["structured_facts"]))


def input_bound(item):
    # Byte-level BPE: at most one token per UTF-8 byte. The pinned Qwen
    # no-tools template adds 5 special markers, roles and line breaks.
    return len((SYSTEM + prompt(item)).encode("utf8")) + 48


def check_budget(item, options):
    if input_bound(item) + options["num_predict"] > options["num_ctx"]:
        raise OllamaError("context overflow: conservative input bound plus generation budget")


class FactRequest:
    def __init__(self, client, item):
        self.client, self.item = client, item
        self.digest, self.config = client.digest, client.config

    def generate(self, caption):
        if caption != self.item["k1_caption"]:
            raise OllamaError("Mismatched K1 caption")
        check_budget(self.item, self.config["options"])
        return self.client._request("generate", {
            **self.config, "system": SYSTEM, "prompt": prompt(self.item),
        })


def refine_facts(client, item):
    row = refine(FactRequest(client, item), item["image_id"], item["k1_caption"])
    row.update(item, method="k2b", prompt_version=VERSION,
               k2b_caption=row.pop("k2_caption"), input_token_upper_bound=input_bound(item),
               generation_tokens_per_second=row["tokens_per_second"])
    return row
