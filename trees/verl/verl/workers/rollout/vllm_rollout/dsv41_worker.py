"""Worker for the eight-rank strict CountBenchQA recipe."""
import json
import os
from pathlib import Path

from vllm.distributed import get_ep_group
from vllm_ascend.worker.worker import NPUWorker

from verl.utils.dsv41_determinism import enable_level3


class Level3NPUWorker(NPUWorker):
    def init_device(self):
        enable_level3()
        result = super().init_device()
        enable_level3()
        return result

    def load_model(self):
        enable_level3()
        result = super().load_model()
        level = enable_level3()
        parallel = self.parallel_config
        record = {
            "dp_rank": parallel.data_parallel_rank,
            "tp": parallel.tensor_parallel_size,
            "dp": parallel.data_parallel_size,
            "ep": get_ep_group().world_size if parallel.enable_expert_parallel else 1,
            "level": level,
            "model": self.model_config.model,
            "pid": os.getpid(),
        }
        world = int(os.environ.get("NDEVICES_PER_NODE", "8"))
        if (record["tp"], record["dp"], record["ep"]) != (1, world, world):
            raise RuntimeError(f"Unexpected rollout topology: {record}")
        root = Path(os.environ["VERL_DSV41_RUN_DIR"]) / "workers"
        root.mkdir(parents=True, exist_ok=True)
        with (root / f"dp{parallel.data_parallel_rank:02d}.json").open("x") as stream:
            json.dump(record, stream)
        return result
