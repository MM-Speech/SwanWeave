"""Evaluate paired audio: python -m evaluation.evaluate --help."""

import argparse
from collections import defaultdict
import json
import math
import re
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import resample_poly
from scipy.stats import rankdata
import soundfile as sf
from tqdm import tqdm

from evaluation.binaural import BinauralDecoder
from evaluation.metric.clap import CLAPMetric
from evaluation.metric.crw import CRWMetric
from evaluation.metric.fad import FADMetric
from evaluation.metric.fd import FDMetric
from evaluation.metric.fsad import FSADMetric
from evaluation.metric.fsad_legacy import FSADLegacyMetric
from evaluation.metric.gcc import GCCMetric
from evaluation.metric.kl import KLMetric
from evaluation.metric.lsd import LSDMetric

METRICS = ("fd", "fad", "kl", "lsd", "lsd_legacy", "clap", "gcc", "gcc_legacy",
           "crw", "crw_legacy", "fsad", "fsad_legacy")
DISTRIBUTIONS = {"fd": ("panns_embedding", FDMetric),
                 "fad": ("vggish_patches", FADMetric),
                 "fsad": ("fsad_feature", FSADMetric),
                 "fsad_legacy": ("fsad_legacy_feature", FSADLegacyMetric)}
STEREO_METRICS = {"lsd", "gcc", "crw", "fsad"}
LEGACY_METRICS = {"lsd_legacy", "gcc_legacy", "crw_legacy", "fsad_legacy"}


def load_manifest(path, audio_root=None):
    path = Path(path).expanduser().absolute()
    base = Path(audio_root).expanduser().resolve() if audio_root else path.parent
    rows, ids = [], set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number}: expected a JSON object")
            row.setdefault("target_path", row.get("wav_path"))
            for key in ("target_path", "pred_path"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Line {line_number}: missing {key}")
                value = Path(row[key]).expanduser()
                row[key] = str((value if value.is_absolute() else base / value).resolve())
            if row.get("src_wav_path"):
                source = Path(row["src_wav_path"]).expanduser()
                row["src_wav_path"] = str((source if source.is_absolute() else base/source).resolve())
            row["sample_id"] = str(row.get("sample_id", line_number))
            if row["sample_id"] in ids:
                raise ValueError(f"Duplicate sample_id: {row['sample_id']}")
            ids.add(row["sample_id"])
            row["edit_type"] = str(row.get("edit_type", "unspecified"))
            row.setdefault("caption", "")
            if not row["edit_type"] or not isinstance(row["caption"], str):
                raise ValueError(f"Line {line_number}: invalid edit_type or caption")
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows



def candidate_groups(rows, best_of_three):
    """Use explicit pair_id or the renderer's /caption_0..2 sample-ID suffix."""
    if not best_of_three:
        return [(row["sample_id"], [row]) for row in rows]
    grouped = defaultdict(list)
    for row in rows:
        pair_id = row.get("pair_id")
        if pair_id is None:
            match = re.fullmatch(r"(.+)/caption_[012]", row["sample_id"])
            if match is None:
                raise ValueError(
                    f"Sample {row['sample_id']}: supply pair_id or a /caption_0..2 suffix; "
                    "use --no-best-of-three for ordinary per-row evaluation")
            pair_id = match.group(1)
        if not isinstance(pair_id, str) or not pair_id.strip():
            raise ValueError("pair_id must be a nonempty string")
        grouped[pair_id].append(row)
    for pair_id, candidates in grouped.items():
        if len(candidates) != 3:
            raise ValueError(f"Pair {pair_id}: expected exactly 3 candidates, got {len(candidates)}")
        for key in ("target_path", "edit_type", "src_wav_path"):
            if len({row.get(key) for row in candidates}) != 1:
                raise ValueError(f"Pair {pair_id}: candidates must share {key}")
        candidates.sort(key=lambda row: row["sample_id"])
    return list(grouped.items())


def select_candidate(candidates, metrics):
    """Equal-weight 3/2/1 rank points; ties share their occupied rank points."""
    if len(candidates) != 3 or not metrics:
        raise ValueError("Best-of-three requires 3 candidates and a per-sample metric")
    points = np.zeros(3, dtype=np.float64)
    for name in metrics:
        values = np.asarray([row["metrics"][name] for row in candidates], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {name} prevents best-of-three selection")
        losses = -values if name == "clap" else values
        points += 4.0 - rankdata(losses, method="average")
    # Total ties keep the first sample ID.
    winner = int(np.argmax(points))
    selected = candidates[winner]
    selected["rank_points"] = float(points[winner])
    return selected

def read_audio(path, sample_rate):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or audio.shape[1] not in (1, 2, 4) or not np.isfinite(audio).all():
        raise ValueError(f"{path}: expected finite, nonempty mono/stereo/WYZX audio")
    duration = len(audio) / rate
    if rate != sample_rate:
        divisor = math.gcd(int(rate), sample_rate)
        audio = resample_poly(audio, sample_rate // divisor, rate // divisor, axis=0).astype(np.float32)
    return audio, duration


def fit_length(audio, length):
    return audio[:length] if len(audio) >= length else np.pad(audio, ((0, length-len(audio)), (0, 0)))


def semantic_mono(audio):
    return audio.mean(axis=1) if audio.shape[1] == 2 else audio[:, 0]


def aggregate(records, features, metrics):
    scores, unavailable = {}, {}
    enough = (len({row["ref_key"][0] for row in records}) >= 2
              and len({row["pred_key"][0] for row in records}) >= 2)
    for name in METRICS:
        if name not in metrics:
            continue
        if name not in DISTRIBUTIONS:
            scores[name] = float(np.mean([row["metrics"][name] for row in records]))
        elif not enough:
            scores[name] = None
            unavailable[name] = "Requires at least two distinct clips on each side"
        else:
            key, metric = DISTRIBUTIONS[name]
            ref = [features[row["ref_key"]][key] for row in records]
            pred = [features[row["pred_key"]][key] for row in records]
            combine = np.concatenate if name == "fad" else np.stack
            scores[name] = metric.compute(combine(ref), combine(pred))
    return {"count": len(records), "metrics": scores, "unavailable": unavailable}


def evaluate(args):
    metrics = set(METRICS if args.metrics == "all" else args.metrics.split(","))
    metrics.update(name + "_legacy" for name in STEREO_METRICS if name in metrics)
    if not metrics or metrics - set(METRICS):
        raise ValueError("Unknown metrics; choose from " + ",".join(METRICS))
    if args.sample_rate <= 0 or args.batch_size <= 0 or not np.isfinite(args.crw_scale) or args.crw_scale <= 0:
        raise ValueError("sample-rate, batch-size and crw-scale must be positive")
    rows = load_manifest(args.manifest, args.audio_root)
    best_of_three = not getattr(args, "no_best_of_three", False)
    selection_metrics = [name for name in METRICS
                         if name in metrics and name not in DISTRIBUTIONS and name not in LEGACY_METRICS]
    if best_of_three and not selection_metrics:
        raise ValueError(
            "Best-of-three needs KL/LSD/CLAP/GCC/CRW in --metrics; "
            "use --no-best-of-three to evaluate only distribution/legacy metrics")
    candidates_by_pair = candidate_groups(rows, best_of_three)
    if metrics & DISTRIBUTIONS.keys() and len({row["target_path"] for row in rows}) < 2:
        raise ValueError("Distribution metrics require at least two distinct reference clips")
    if "clap" in metrics and any(not row["caption"].strip() for row in rows):
        raise ValueError("CLAP requires a nonempty editing instruction in caption")
    required = {
        "panns_checkpoint": bool(metrics & {"fd", "kl"}),
        "vggish_checkpoint": "fad" in metrics,
        "clap_model": "clap" in metrics,
        "crw_checkpoint": bool(metrics & {"crw", "fsad", "crw_legacy", "fsad_legacy"}),
    }
    for name, needed in required.items():
        value = getattr(args, name)
        if needed and (value is None or not Path(value).expanduser().exists()):
            raise ValueError(f"Supply a local --{name.replace('_', '-')}")

    panns = FDMetric(args.panns_checkpoint, args.device) if required["panns_checkpoint"] else None
    vggish = FADMetric(args.vggish_checkpoint, args.device, args.batch_size) if required["vggish_checkpoint"] else None
    clap = CLAPMetric(args.clap_model, args.device, args.batch_size) if required["clap_model"] else None
    crw = CRWMetric(args.crw_checkpoint, args.device, args.batch_size) if required["crw_checkpoint"] else None
    lsd, gcc, kl = LSDMetric(), GCCMetric(), KLMetric()
    decoder = BinauralDecoder(args.sofa)
    features, records = {}, []

    def extract(key, audio, stereo):
        if key not in features:
            item = {}
            mono = (semantic_mono(audio), args.sample_rate)
            if panns is not None:
                embeddings, probabilities = panns.extract([mono])
                item["panns_embedding"], item["panns_probs"] = embeddings[0], probabilities[0]
            if vggish is not None:
                item["vggish_patches"] = vggish.extract([mono])[0]
            if metrics & {"crw", "fsad"}:
                item.update(crw.extract(stereo, args.sample_rate))
            features[key] = item
        return features[key]

    with tqdm(total=len(rows), desc="Evaluating", unit="candidate", file=sys.stderr) as progress:
        for pair_id, candidates in candidates_by_pair:
            try:
                ref, ref_duration = read_audio(candidates[0]["target_path"], args.sample_rate)
                ref_key = (candidates[0]["target_path"], len(ref))
                ref_stereo = (decoder.decode(ref, args.sample_rate)[:len(ref)]
                              if metrics & STEREO_METRICS else None)
                ref_features = extract(ref_key, ref, ref_stereo)
                candidate_records, mono_predictions = [], []
                candidate_audio = {}
                for row in candidates:
                    pred, pred_duration = read_audio(row["pred_path"], args.sample_rate)
                    pred = fit_length(pred, len(ref))
                    pred_key = (row["pred_path"], len(ref))
                    if metrics & LEGACY_METRICS:
                        candidate_audio[pred_key] = pred
                    pred_stereo = (decoder.decode(pred, args.sample_rate)[:len(ref)]
                                   if metrics & STEREO_METRICS else None)
                    pred_features = extract(pred_key, pred, pred_stereo)
                    scores = {}
                    if "kl" in metrics:
                        scores["kl"] = float(kl.compute(ref_features["panns_probs"][None],
                                                        pred_features["panns_probs"][None])[0])
                    if "lsd" in metrics:
                        scores["lsd"] = lsd.compute(ref_stereo, pred_stereo)
                    if "gcc" in metrics:
                        scores["gcc"] = gcc.compute(ref_stereo, pred_stereo, args.sample_rate)
                    if "crw" in metrics:
                        scores["crw"] = crw.compute(ref_features["itd_ms"], pred_features["itd_ms"]) * args.crw_scale
                    if clap is not None:
                        mono_predictions.append((semantic_mono(pred), args.sample_rate))
                    candidate_records.append({
                        "sample_id": row["sample_id"], "edit_type": row["edit_type"],
                        "ref_key": ref_key, "pred_key": pred_key, "metrics": scores,
                        "duration_difference": pred_duration-ref_duration,
                    })
                if clap is not None:
                    captions = [row["caption"] for row in candidates]
                    clap_values = (clap.compute_group(captions, mono_predictions) if best_of_three
                                   else clap.compute(captions, mono_predictions))
                    for record, value in zip(candidate_records, clap_values):
                        record["metrics"]["clap"] = float(value)
                if not all(np.isfinite(value) for row in candidate_records for value in row["metrics"].values()):
                    raise ValueError("Metric returned NaN or Inf")
                selected = (select_candidate(candidate_records, selection_metrics) if best_of_three
                            else candidate_records[0])
                if metrics & LEGACY_METRICS:
                    ref_legacy = FSADLegacyMetric.decode(ref)
                    pred_legacy = FSADLegacyMetric.decode(candidate_audio[selected["pred_key"]])
                    if metrics & {"crw_legacy", "fsad_legacy"}:
                        for key, stereo in ((ref_key, ref_legacy), (selected["pred_key"], pred_legacy)):
                            if "fsad_legacy_feature" not in features[key]:
                                item = crw.extract(stereo, args.sample_rate)
                                features[key].update(fsad_legacy_feature=item["fsad_feature"],
                                                     legacy_itd_ms=item["itd_ms"])
                    if "lsd_legacy" in metrics:
                        selected["metrics"]["lsd_legacy"] = lsd.compute(ref_legacy, pred_legacy)
                    if "gcc_legacy" in metrics:
                        selected["metrics"]["gcc_legacy"] = gcc.compute(ref_legacy, pred_legacy, args.sample_rate)
                    if "crw_legacy" in metrics:
                        selected["metrics"]["crw_legacy"] = crw.compute(
                            features[ref_key]["legacy_itd_ms"],
                            features[selected["pred_key"]]["legacy_itd_ms"]) * args.crw_scale
                    if not all(np.isfinite(value) for value in selected["metrics"].values()):
                        raise ValueError("Legacy metric returned NaN or Inf")
                records.append(selected)
                progress.update(len(candidates))
            except (OSError, ValueError, RuntimeError) as error:
                raise RuntimeError(f"Pair {pair_id}: {error}") from error

    if metrics & DISTRIBUTIONS.keys():
        if min(len({row["ref_key"][0] for row in records}),
               len({row["pred_key"][0] for row in records})) < 2:
            raise ValueError("Distribution metrics require at least two distinct selected clips on each side")
    grouped = defaultdict(list)
    for row in records:
        grouped[row["edit_type"]].append(row)
    groups = {name: aggregate(group, features, metrics) for name, group in sorted(grouped.items())}
    macro = {}
    for name in METRICS:
        if name in metrics:
            values = [group["metrics"][name] for group in groups.values()]
            macro[name] = float(np.mean(values)) if all(value is not None for value in values) else None
    differences = np.abs([row["duration_difference"] for row in records])
    return {
        "pooled": aggregate(records, features, metrics), "by_edit_type": groups, "macro": macro,
        "selection": {
            "mode": "gt_assisted_best_of_three" if best_of_three else "disabled",
            "metrics": selection_metrics if best_of_three else [],
            "input_candidates": len(rows), "selected_samples": len(records),
            "choices": [{"sample_id": row["sample_id"], "points": row["rank_points"]}
                        for row in records] if best_of_three else [],
        },
        "settings": {
            "sample_rate": args.sample_rate, "sofa": str(decoder.sofa_path) if decoder.sofa_path else None,
            "gcc_scale": 1e4, "lsd_definition": "log10 power ratio, without factor 10",
            "crw_unit": "ms^2", "crw_scale": args.crw_scale,
            "legacy_decoder": ("sqrt(2)*W +/- 0.7*Y; joint peak limit 0.99; native stereo unchanged"
                               if metrics & LEGACY_METRICS else None),
            "clap_text": ("mean of all three group instructions" if best_of_three
                          else "paired instruction") if clap is not None else None,
            "duration": "Reference length; prediction padded/cropped; extra HRIR tail excluded",
            "duration_mismatches": int(np.sum(differences > 1/args.sample_rate)),
            "max_duration_difference_seconds": float(differences.max()),
        },
    }



def print_summary(result, output=None):
    selection = result["selection"]
    pooled = result["pooled"]["metrics"]
    print(f"Samples: {selection['input_candidates']} candidates -> "
          f"{result['pooled']['count']} selected | {len(result['by_edit_type'])} edit types")
    names = ", ".join(name.upper() for name in selection["metrics"])
    print(f"Selection: {selection['mode']}" + (f" ({names})" if names else ""))
    print(f"{'Metric':<20}{'Macro':>14}{'Pooled':>14}")
    for name in METRICS:
        if name not in pooled:
            continue
        label = {"gcc": "GCC (x1e4)", "gcc_legacy": "GCC_LEGACY (x1e4)",
                 "crw": "CRW (ms^2)", "crw_legacy": "CRW_LEGACY (ms^2)"}.get(name, name.upper())
        values = [result["macro"].get(name), pooled[name]]
        values = ["N/A" if value is None else f"{value:.6g}" for value in values]
        print(f"{label:<20}{values[0]:>14}{values[1]:>14}")
    if ("crw" in pooled or "crw_legacy" in pooled) and result["settings"]["crw_scale"] != 1:
        print(f"CRW display scale: {result['settings']['crw_scale']:g}")
    if output:
        print(f"Details: {output}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Paired target_path/pred_path JSONL")
    parser.add_argument("--audio-root", type=Path, help="Root for relative audio paths; default: manifest directory")
    parser.add_argument("--metrics", default="all", help="all or comma-separated names: " + ",".join(METRICS))
    parser.add_argument("--no-best-of-three", action="store_true",
                        help="Disable default 3/2/1 selection and evaluate every manifest row")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sofa", type=Path, help="Local HRTF; default: cached/downloaded MIT KEMAR")
    parser.add_argument("--panns-checkpoint", type=Path)
    parser.add_argument("--vggish-checkpoint", type=Path)
    parser.add_argument("--clap-model", type=Path)
    parser.add_argument("--crw-checkpoint", type=Path, help="FreeMusic-StereoCRW-1024.pth.tar")
    parser.add_argument("--crw-scale", type=float, default=1.0, help="Default raw ms^2; 10000 for old display scale")
    parser.add_argument("--output", type=Path, help="Save detailed JSON; terminal shows a summary")
    args = parser.parse_args()
    if args.output and (args.output.suffix.lower() != ".json"
                        or args.output.expanduser().resolve() == args.manifest.expanduser().resolve()):
        parser.error("--output must be a .json file different from the manifest")
    result = evaluate(args)
    if args.output:
        output = args.output.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")
    print_summary(result, args.output)


if __name__ == "__main__":
    main()
