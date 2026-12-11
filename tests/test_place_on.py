from types import SimpleNamespace

from distill.infra.train_utils import place_on


class M:
    def __init__(self, dmap=None):
        self.moved = None
        if dmap is not None:
            self.hf_device_map = dmap

    def to(self, d):
        self.moved = d
        return self


def test_plain_model_is_moved():
    m = M()
    assert place_on(m, "mps") is m and m.moved == "mps"


def test_single_device_dispatch_is_moved():
    m = M({"": "mps"})
    place_on(m, "mps")
    assert m.moved == "mps"


def test_offloaded_model_is_left_alone():
    m = M({"model.embed": 0, "model.layers": "cpu", "lm_head": "disk"})
    assert place_on(m, "cuda") is m and m.moved is None
