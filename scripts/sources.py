"""Verify actual imports and the allocated Ray nodes before starting RL."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess

def inspect():
    driver = Path(__file__).resolve().parent
    pins = json.loads((driver.parent / "code-pins.json").read_bytes())
    checkout = driver.parent

    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != checkout:
        raise RuntimeError("Use the public source checkout, not an enclosing repository")
    tip = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no", "--", "trees", "scripts", "ops", "code-pins.json"):
        raise RuntimeError("Tracked source or launch settings were edited")
    result = {}
    for name, module in (("verl","verl"), ("FSDPTurbo","fsdp_turbo"), ("vllm-ascend","vllm_ascend"), ("vllm","vllm")):
        spec = importlib.util.find_spec(module)
        if not spec or not spec.origin:
            raise RuntimeError(f"Missing {module}")
        root = Path(spec.origin).resolve().parents[1]
        if root != (checkout / "trees" / name).resolve():
            raise RuntimeError(f"Unexpected import of {name} from {root}")
        if name == "vllm-ascend" and not (root/module/"_cann_ops_custom/vendors/custom_transformer").is_dir():
            raise RuntimeError(f"Missing compiled Ascend custom ops in {root}. Set ASCEND_ROOT to the built checkout.")
        result[name] = {"public_commit": tip, "source": str(root),
                        "public_tree": git("rev-parse", f"HEAD:trees/{name}"),
                        "archived_commit": pins[name]["aligned"]}
    for path in (Path(os.environ["MODEL_PATH"])/"config.json",Path(os.environ["TRAIN_FILE"]),Path(os.environ["VERL_DSV41_FIXED_CATALOG"])):
        if not path.is_file():
            raise FileNotFoundError(path)
    keys = ("PROFILE","DSV41_WORLD_SIZE","VERL_DSV41_RUN_DIR","MY_ENV_DSV41_CHUNKED_LOGPROB",
            "MY_ENV_DSV41_SWAP_BLOCK_INPUT","MY_ENV_DSV41_CP_GATHER_OUTPUT","MY_ENV_DSV41_SLEEP_LEVEL",
            "VERL_DSV41_V2_LOGPROBS","VERL_DSV41_CP_LOCAL_SCORES","MODEL_PATH")
    return {"host":socket.gethostname(),"sources":result,"env":{k:os.environ[k] for k in keys}}

def remote_inspect():
    # Re-import on the worker so __file__ is resolved on that host.
    from sources import inspect as check
    return check()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster",action="store_true")
    args = parser.parse_args()
    local = inspect()
    rows = [local]
    if args.cluster and os.environ["DSV41_WORLD_SIZE"] == "64":
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        ray.init(address=os.environ["RAY_ADDRESS"],logging_level="ERROR")
        nodes = [n for n in ray.nodes() if n["Alive"]]
        if len(nodes)!=8 or any(n["Resources"].get("NPU")!=8 for n in nodes):
            raise RuntimeError("Expected exactly eight active Ray nodes with eight NPUs each")
        tasks = [ray.remote(num_cpus=0)(remote_inspect).options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"],soft=False)).remote() for n in nodes]
        rows = ray.get(tasks,timeout=300)
        ray.shutdown()
        if len({x["host"] for x in rows})!=8 or any(
                x["env"]!=local["env"] or x["sources"]!=local["sources"] for x in rows):
            raise RuntimeError(f"Inconsistent hostnames, runtime settings or sources: {rows}")
    print(json.dumps(rows,indent=2))
