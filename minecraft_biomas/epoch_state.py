"""Estado de la última época terminada de un barrido."""

import random

import numpy as np
import torch


class EpochState:
    def __init__(self, path, series):
        self.path = path
        self.series = series

    def save(self, model, optimizer, scheduler, loaders, device, history, best):
        numpy_rng = list(np.random.get_state())
        numpy_rng[1] = numpy_rng[1].tolist()
        state = {
            "series": self.series,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "loaders": {k: v.generator.get_state() for k, v in loaders.items()},
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
            "python_rng": random.getstate(),
            "numpy_rng": numpy_rng,
            "history": history,
            "best": best,
        }
        temp = self.path.with_suffix(".tmp")
        try:
            torch.save(state, temp)
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)

    def restore(self, model, optimizer, scheduler, loaders, epochs):
        if not self.path.is_file():
            return None
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if state["series"] != self.series or len(state["history"]) > epochs:
            return None
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler:
            scheduler.load_state_dict(state["scheduler"])
        for name, loader in loaders.items():
            loader.generator.set_state(state["loaders"][name])
        torch.set_rng_state(state["cpu_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        rng = state["numpy_rng"]
        np.random.set_state((rng[0], np.array(rng[1], dtype=np.uint32), *rng[2:]))
        return state["history"], state["best"]
