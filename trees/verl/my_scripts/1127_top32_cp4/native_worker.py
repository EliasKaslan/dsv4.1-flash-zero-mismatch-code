"""Observation-only worker for timing the unmodified 1127 checkout."""
import json
import os
from pathlib import Path

import torch_npu
from vllm.distributed import get_ep_group
from vllm_ascend.worker.worker import NPUWorker


class ObservedNativeWorker(NPUWorker):
    def load_model(self):
        result = super().load_model()
        config = self.parallel_config
        world = int(os.environ["NDEVICES_PER_NODE"])
        topology = (config.tensor_parallel_size, config.data_parallel_size, get_ep_group().world_size)
        level = int(torch_npu._C._npu_get_deterministic_level())
        if topology != (1, world, world) or level == 3:
            raise RuntimeError(f"Native control unexpectedly uses topology {topology}, deterministic level {level}")
        folder = Path(os.environ["VERL_DSV41_RUN_DIR"]) / "workers"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / f"dp{config.data_parallel_rank:02d}.json").open("x") as stream:
            json.dump({"dp_rank": config.data_parallel_rank, "tp": topology[0], "dp": topology[1],
                       "ep": topology[2], "level": level, "pid": os.getpid()}, stream)
        return result
