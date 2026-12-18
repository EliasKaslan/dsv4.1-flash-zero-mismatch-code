"""Record which checkouts the training interpreter would import, without importing their runtimes."""
import importlib.util
import json
import os
import subprocess
from pathlib import Path

BASES = {
    "verl": ("41cc535e644e2a495de963534e9d8d37a51dbe64", "verl/utils/dsv41_determinism.py"),
    "fsdp_turbo": ("936583ced05ab3e00aa5790054546215d9c838af", "docs/zh/features/dsv41_bsnd_rl.md"),
    "vllm_ascend": ("16c3159dd375721a94d293d5ef8c82302daad8f3", "vllm_ascend/ops/dsv41_training_indexer.py"),
    "vllm": ("fd46ca5adaee11331a4c2f1b74483fef491f03cf", None),
}


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def inspect():
    receipts = {}
    for module, (base, marker) in BASES.items():
        spec = importlib.util.find_spec(module)
        if spec is None or not spec.origin:
            raise RuntimeError(f"Missing source package {module}, check PYTHONPATH")
        source = Path(spec.origin).resolve().parent
        root = Path(git(source, "rev-parse", "--show-toplevel"))
        if not (root / module).samefile(source):
            raise RuntimeError(f"{module} did not resolve to its Git checkout: {source}")
        tip = git(root, "rev-parse", "HEAD")
        git(root, "merge-base", "--is-ancestor", base, tip)
        arm = os.environ.get("DSV41_ARM")
        pinned = arm in ("native", "native-a5") or marker is None
        expected = base
        if arm == "native-a5" and module == "vllm_ascend":
            # Unwrap MRV2 cache tuples and forward the integer index length sum out buffer.
            expected = "86d4567dfa373c8bb8781737cceec29f1d4d5d05"
        if arm == "native-a5" and module == "verl":
            # Native preprocessing returns a list of ImageInput objects under images.
            expected = "eea0aa6f5df3a1088c2cf85e1004325940041411"
        if (pinned and tip != expected) or (not pinned and not (root / marker).is_file()):
            raise RuntimeError(f"Unexpected code version for {module}: {root} at {tip}")
        if git(root, "status", "--porcelain", "--untracked-files=no"):
            raise RuntimeError(f"Tracked source differs from recorded HEAD in {root}")
        receipts[module] = {"base": base, "head": tip, "source": str(source)}
    return receipts


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
