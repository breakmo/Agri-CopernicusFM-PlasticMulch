# -*- coding: utf-8 -*-
"""
Self-contained dual-weight verification test for the GitHub release package.
Checks:
  1. Pure model repository hygiene (no Web API files, no unrelated baselines, no oversized files in src/).
  2. Continued-pretraining BACKBONE weights (`agri_copernicusfm_backbone.pth`): strict loading + multi-scale feature extraction.
  3. Full fine-tuned mulch weights (`agri_copernicusfm_mulch.pth`): strict loading + plastic mulch fractional regression [0, 1].
  4. Safety guard: passing backbone weights into AgriCopernicusFMPredictor raises a clear ValueError.
"""

import sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def main():
    print("=" * 72)
    print("[VERIFY] Checking Agri-CopernicusFM Dual-Weight GitHub Release Package")
    print(f"[*] Repository root: {REPO_ROOT}")
    print("=" * 72)

    # 1. Hygiene check
    assert not (REPO_ROOT / "api").exists(), "Web API directory should not be present!"
    models_dir = REPO_ROOT / "src" / "models"
    forbidden = ["CopernicusFM", "DOFA", "SatMAE", "ViT", "MyCopernicusFM_V2"]
    found = [d for d in forbidden if (models_dir / d).exists()]
    assert not found, f"Unexpected directories found in src/models: {found}"
    oversized_code = [
        p for p in (REPO_ROOT / "src").rglob("*")
        if p.is_file() and p.stat().st_size > 10 * 1024 * 1024
    ]
    assert not oversized_code, f"Oversized files inside src/: {oversized_code}"
    print("[PASS 1/4] Codebase hygiene verified (pure model + training/inference code, zero Web API bloat).")

    from inference import AgriCopernicusFMBackbone, AgriCopernicusFMPredictor

    torch.manual_seed(0)
    fake_patch = torch.randn(15, 224, 224, dtype=torch.float32)
    fake_meta = torch.tensor([100.45, 38.93, 18742.0, 5.0176], dtype=torch.float32)

    # 2. Backbone feature extraction check
    backbone_weights = REPO_ROOT / "weights" / "agri_copernicusfm_backbone.pth"
    assert backbone_weights.exists(), f"Backbone weights not found at {backbone_weights}"
    backbone = AgriCopernicusFMBackbone(weights_path=backbone_weights)
    feat_out = backbone.extract_features([fake_patch], [fake_meta])
    ms_feats = feat_out["multi_scale_features"]
    g_emb = feat_out["global_embedding"]
    assert len(ms_feats) == 4 and all(f.shape == (1, 768, 14, 14) for f in ms_feats)
    assert g_emb.shape == (1, 768) and torch.isfinite(g_emb).all()
    print(
        f"[PASS 2/4] Backbone ({backbone_weights.name}, {backbone_weights.stat().st_size / 1024**2:.1f} MB) "
        f"verified: 4x {tuple(ms_feats[0].shape)} + global {tuple(g_emb.shape)}."
    )

    # 3. Fine-tuned mulch predictor check
    mulch_weights = REPO_ROOT / "weights" / "agri_copernicusfm_mulch.pth"
    assert mulch_weights.exists(), f"Fine-tuned mulch weights not found at {mulch_weights}"
    predictor = AgriCopernicusFMPredictor(weights_path=mulch_weights)
    pred = predictor.predict_batch([fake_patch], [fake_meta])
    assert pred.shape == (1, 224, 224) and torch.isfinite(pred).all()
    assert 0.0 <= float(pred.min()) and float(pred.max()) <= 1.0
    print(
        f"[PASS 3/4] Fine-tuned mulch model ({mulch_weights.name}, {mulch_weights.stat().st_size / 1024**2:.1f} MB) "
        f"verified: shape={tuple(pred.shape)}, range=[{pred.min():.4f}, {pred.max():.4f}]."
    )

    # 4. Guardrail check: passing backbone weights to mulch predictor must fail loudly
    guard_triggered = False
    try:
        AgriCopernicusFMPredictor(weights_path=backbone_weights)
    except ValueError:
        guard_triggered = True
    assert guard_triggered, "Expected ValueError when passing backbone weights to AgriCopernicusFMPredictor!"
    print("[PASS 4/4] Weight-type safety guard verified (prevents accidental backbone loading in mulch predictor).")

    print("=" * 72)
    print("[SUCCESS] Dual-weight release package is clean, verified, and ready for GitHub!")
    print("=" * 72)


if __name__ == "__main__":
    main()
