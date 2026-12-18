"""Build and independently hash exact 1024-token CountBenchQA image prompts."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from verl.utils.tokenizer.deepseek_v41_vl import build_deepseek_v41_vl_processor

MODEL = os.environ["MODEL_PATH"]
SOURCE = Path(os.environ["COUNTBENCH_SOURCE"])
OUT = Path(os.environ["FIXED_DATA_DIR"])
OUT.mkdir(parents=True, exist_ok=False)
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
processor = build_deepseek_v41_vl_processor(tok, MODEL, thinking=False)


def render(body):
    message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": body}]}]
    return processor.apply_chat_template(message, tokenize=False, enable_thinking=False)


instructions = [
    "Read the question at the end and count only the objects it asks about.",
    "Use the following visual inspection guide if it helps you check the image.",
    "The names of regions describe where to look and do not suggest a count.",
]
for region in ("upper left", "upper middle", "upper right", "middle left", "center", "middle right",
               "lower left", "lower middle", "lower right"):
    instructions.extend((
        f"Examine the {region} region for visible instances of the requested object.",
        f"When an object extends beyond the {region} region, keep its identity in mind before visiting the next region.",
        "Trace the outline when objects touch so adjacent instances can be distinguished.",
        "Check foreground and background separately when the scene contains overlapping items.",
        "Treat a part that belongs to an object already counted as part of the same instance.",
        "Count each object once even if it appears across a boundary in this inspection order.",
        "Use visual details to distinguish the category named in the question from nearby objects.",
        "After checking this region, compare it with the neighboring region to catch omissions.",
    ))
endings = ["Review the image once more.", "Check the edges.", "Look again.", "Verify.", "Proceed."]


def fit_prefix(original, image, cache):
    rendered = render(original)
    ids, _ = processor.prepare_training_prompt({"rendered_text": rendered}, [image])
    expansion = len(ids) - len(tok.encode(rendered, add_special_tokens=False))
    target = 1024 - expansion

    def count(prefix):
        return len(tok.encode(render("\n" + prefix + "\n" + original), add_special_tokens=False))

    gap = 1024 - len(ids)
    prefix = cache.get(gap)
    if prefix is None or count(prefix) != target:
        parts = []
        for sentence in instructions:
            trial = " ".join(parts + [sentence])
            if count(trial) > target:
                break
            parts.append(sentence)
        prefix = " ".join(parts)
        for ending in endings:
            if count(prefix + " " + ending) <= target:
                prefix += " " + ending
        # Complete the last few positions with ordinary visible text tokens.
        # Re-tokenize the whole chat, since BPE merges can cross string boundaries.
        for suffix in (" Check", " Again", " .", " ✓"):
            while count(prefix) < count(prefix + suffix) <= target:
                prefix += suffix
        if count(prefix) != target:
            raise ValueError(f"Cannot construct a {target}-token compact prompt")
        cache[gap] = prefix
    body = "\n" + prefix + "\n" + original
    final, mm = processor.prepare_training_prompt({"rendered_text": render(body)}, [image])
    assert len(final) == mm["token_types"].shape[-1] == 1024
    assert final.count(processor.image_token_id) == ids.count(processor.image_token_id) == 184
    return body, final, len(ids)


table = pq.read_table(SOURCE)
rows = table.to_pylist()
cache, catalog = {}, {}
for row in rows:
    message, = row["prompt"]
    assert message["content"].startswith("<image>") and row["extra_info"]["split"] == "train"
    blob = row["images"][0]["bytes"]
    with Image.open(BytesIO(blob)) as source:
        image = source.convert("RGB")
    assert image.size == (448, 448)
    original = message["content"][len("<image>"):]
    body, ids, old_length = fit_prefix(original, image, cache)
    message["content"] = "<image>" + body
    idx = int(row["extra_info"]["index"])
    assert idx not in catalog
    catalog[idx] = dict(prompt_ids_sha256=sha256(json.dumps(ids).encode()).hexdigest(),
                        image_sha256=sha256(blob).hexdigest(), original_length=old_length,
                        text_after_image=body.strip(), expanded_length=len(ids))
assert len(catalog) == 450
parquet = OUT / "countbenchqa_lite_train.parquet"
pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), parquet)
assert len(pq.read_table(parquet, columns=["prompt"])) == 450
manifest = dict(source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                parquet_sha256=sha256(parquet.read_bytes()).hexdigest(), rows=catalog)
(OUT / "catalog.json").write_text(json.dumps(manifest, ensure_ascii=False) + "\n", encoding="utf-8")
print("exact_countbenchqa_prompts", len(catalog), "expanded_tokens", 1024,
      "parquet_sha256", manifest["parquet_sha256"], flush=True)
