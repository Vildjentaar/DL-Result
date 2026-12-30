"""Paired inference ablation. Run directly from the repository root:
    python evidence/check_inputs.py --device cpu --out outputs/repeat.json
"""
from pathlib import Path
import sys
import json
import hashlib
import argparse

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "app" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
from songgen.cover.band_train import metrics, partitions
from songgen.cover.band_cover import load_planner


def digest(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


@torch.inference_mode()
def counts(model, z, chord, groove, style):
    batches = [model(a, b) for a, b in zip(z.split(64), style.split(64))]
    guess = torch.cat([a for a, _ in batches]).argmax(-1)
    beats = torch.cat([b for _, b in batches])
    mask = chord >= 0
    ref = groove > 0
    data = dict(
        roots_correct=int(((guess // 3 == chord // 3) & mask).sum()),
        n_slots=int(mask.sum()),
        thresholds=list(map(float, model.groove_thresholds)),
    )
    for key, t in [("calibrated", model.groove_thresholds), ("fixed", [0.5] * 5)]:
        on = ((beats >= 0) if key == "fixed" else (beats.sigmoid() >= beats.new_tensor(t)[None, None, :, None])) & (groove >= 0)
        data[key] = dict(tp=int((on & ref).sum()), fp=int((on & ~ref).sum()), fn=int((~on & ref).sum()))
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "evidence" / "band_data.npz")
    parser.add_argument("--base", type=Path, default=REPO_ROOT / "models" / "band_planner_clean_v2.pt")
    parser.add_argument("--v2b", type=Path, default=REPO_ROOT / "models" / "band_planner_v2b_s202.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "ablation_repeat.json")
    args = parser.parse_args()

    torch.set_num_threads(4)
    train, val, (x, chord, groove, style) = partitions(args.data, None, args.device)
    report = dict(
        torch_version=str(torch.__version__),
        device=args.device,
        sha256={p.name: digest(p) for p in [args.data, args.base, args.v2b]},
        all_train=len(train[0]),
        style_labeled_train=int((train[-1] != 0).sum()),
        validation=len(val[0]),
        internal_test=len(x),
        results={},
    )
    for name, file in [("clean", args.base), ("v2b", args.v2b)]:
        model = load_planner(file).to(args.device).eval()
        assert model.groove_thresholds is not None
        for mode in (["full"] if name == "clean" else ["full", "no_pitch", "no_onsets", "no_lead"]):
            z = x.clone()
            if mode in ("no_pitch", "no_lead"):
                z[..., :12] = 0
            if mode in ("no_onsets", "no_lead"):
                z[..., 12:] = 0
            result = metrics(model, z, chord, groove, style, 64, thresholds=model.groove_thresholds)
            result["counts"] = counts(model, z, chord, groove, style)
            report["results"][name + "_" + mode] = result

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
