"""Build and minimal-forward regression tests for Master configurations."""

from pathlib import Path

import pytest
import torch

from ultralytics import YOLO
from ultralytics.nn.modules import ES_MOE
from ultralytics.nn.modules.moe import SharedExpertMoE
from ultralytics.nn.tasks import DetectionModel, load_checkpoint


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "relative_path",
    [
        "ultralytics/cfg/models/26/yolo26-master-n.yaml",
        "ultralytics/cfg/models/26/yolo26.yaml",
        "ultralytics/cfg/models/master/v0_15/det/yolo-master-tiny.yaml",
        "ultralytics/cfg/models/master/v0_10/det/yolo-master-moa-n.yaml",
        "ultralytics/cfg/models/master/v0_10/det/yolo-master-mot-n.yaml",
        "ultralytics/cfg/models/master/v0_8/det/yolo-master-moe-mot-shared-n.yaml",
    ],
)
def test_master_config_builds_and_forwards(relative_path):
    model = YOLO(ROOT / relative_path).model
    with torch.no_grad():
        result = model(torch.zeros(1, 3, 64, 64))
    assert result is not None


def test_yolo26_master_uses_current_sppf_signature():
    text = (ROOT / "ultralytics/cfg/models/26/yolo26-master-n.yaml").read_text()
    assert "SPPF, [1024, 5]" in text


def test_shared_expert_config_reuses_pool_and_isolates_model_builds():
    config = ROOT / "ultralytics/cfg/models/master/v0_8/det/yolo-master-moe-mot-shared-n.yaml"

    first_model = YOLO(config).model
    first_blocks = [module for module in first_model.modules() if isinstance(module, SharedExpertMoE)]
    assert len(first_blocks) == 2
    assert first_blocks[0].fused_experts is first_blocks[1].fused_experts
    assert first_blocks[0].get_pool_info()["is_owner"] is True
    assert first_blocks[1].get_pool_info()["is_owner"] is False

    second_model = YOLO(config).model
    second_blocks = [module for module in second_model.modules() if isinstance(module, SharedExpertMoE)]
    assert second_blocks[0].fused_experts is second_blocks[1].fused_experts
    assert first_blocks[0].fused_experts is not second_blocks[0].fused_experts


@pytest.mark.parametrize(("scale", "params"), [("n", 2_694_364), ("s", 9_706_828), ("m", 23_911_564)])
def test_esmoe_release_config_builds_the_released_architecture(scale, params):
    """Each release YAML rebuilds YOLO-Master-EsMoE-{N,S,M}.pt exactly: 3 experts per block, all active (#318)."""
    model = YOLO(ROOT / f"ultralytics/cfg/models/master/v0/det/yolo-master-esmoe-{scale}-release.yaml").model
    blocks = [module for module in model.modules() if isinstance(module, ES_MOE)]

    assert len(blocks) == 4
    assert all(block.num_experts == 3 and not block.use_top_k for block in blocks)
    assert sum(parameter.numel() for parameter in model.parameters()) == params


def test_checkpoint_with_short_es_moe_rows_rebuilds_identically(tmp_path):
    """Training a checkpoint rebuilds it from its stored YAML; short ES_MOE rows must not take newer defaults (#318)."""
    model = YOLO(ROOT / "ultralytics/cfg/models/master/v0/det/yolo-master-esmoe-n-release.yaml").model
    for row in model.yaml["backbone"]:
        if row[2] == "ES_MOE":
            row[3] = row[3][:1]  # stored like the released checkpoints: [-1, 1, ES_MOE, [256]]
    torch.save({"model": model}, tmp_path / "esmoe.pt")

    loaded, _ = load_checkpoint(tmp_path / "esmoe.pt")
    rebuilt = DetectionModel(loaded.yaml, verbose=False)

    assert next(row[3] for row in loaded.yaml["backbone"] if row[2] == "ES_MOE") == [256, 3, 8, None]
    assert {k: v.shape for k, v in rebuilt.state_dict().items()} == {k: v.shape for k, v in loaded.state_dict().items()}
