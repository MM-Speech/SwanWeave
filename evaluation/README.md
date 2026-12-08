# Evaluation

Each metric is a class in its own file under `metric/`: `FDMetric`, `FADMetric`, `KLMetric`,
`LSDMetric`, `CLAPMetric`, `GCCMetric`, `CRWMetric`, `FSADMetric` and `FSADLegacyMetric`.
Dependencies: numpy, scipy, soundfile, h5py, tqdm, torch, torchvision, transformers.

Input JSONL: each edit pair has three predictions, one for each instruction.
Relative paths use the manifest directory, or `--audio-root`.
```json
{"sample_id":"example/caption_0","edit_type":"position_change","caption":"Move the dog left.","target_path":"target.flac","pred_path":"pred_0.flac"}
{"sample_id":"example/caption_1","edit_type":"position_change","caption":"Place the dog on the left.","target_path":"target.flac","pred_path":"pred_1.flac"}
{"sample_id":"example/caption_2","edit_type":"position_change","caption":"Reposition the dog to the left.","target_path":"target.flac","pred_path":"pred_2.flac"}
```

Groups use an explicit `pair_id` or the sample-ID prefix before `/caption_0..2`.
Each group must have exactly three candidates sharing the target and edit type.
`wav_path` may replace `target_path`; CLAP requires the editing instruction in `caption`.

Run all metrics from the project root with local weights:
```bash
CUDA_VISIBLE_DEVICES=0 python -m evaluation.evaluate \
  --manifest /path/to/pairs.jsonl --device cuda:0 \
  --panns-checkpoint /path/to/Cnn14_mAP=0.431.pth \
  --vggish-checkpoint /path/to/vggish-10086976.pth \
  --clap-model /path/to/larger_clap_general \
  --crw-checkpoint /path/to/FreeMusic-StereoCRW-1024.pth.tar \
  --sofa /path/to/mit_kemar_normal_pinna.sofa \
  --output results.json
```

Best-of-three is enabled by default. Among the requested metrics, KL/LSD/GCC/CRW
rank lower as better and CLAP ranks higher as better; each gives 3/2/1 points.
Ties share average rank points; total ties choose the smallest sample ID.
CLAP scores each candidate against all three group instructions and averages.
The same selected audio is used for all final metrics; FD/FAD/FSAD never select.
Selection counts and chosen sample IDs are included in the result JSON.
Use `--no-best-of-three` to evaluate every row with the original paired-CLAP rule.
A distribution-only `--metrics` selection requires that switch.

Use `--metrics lsd,gcc` for a subset without neural weights. The terminal
prints only a summary; `--output` saves the detailed JSON. Neural weights are never downloaded;
omitting `--sofa` uses cached/downloaded MIT KEMAR HRTFs.

FOA is WYZX, front −z, up +y. FD/FAD/KL/CLAP use W; native stereo uses mean L/R.
LSD/GCC/CRW/FSAD use the shared four-channel HRTF decoder in `binaural.py`;
native stereo passes through. Predictions are padded/cropped to reference
duration, and the extra HRIR tail is excluded. No gain or time alignment is applied.

FD uses CNN14 embeddings; FAD uses VGGish patch embeddings without PCA; KL is
KL(reference || prediction); CLAP uses the unfused larger_clap_general model.
CRW is clip-average ITD error in ms²; FSAD compares network-embedding distributions.
**StereoCRW is their shared pretrained network, not an additional metric**;
its implementation is inside `metric/crw.py`. GCC is MSE multiplied by 10,000; LSD uses log10 power ratios without a factor of 10.

Requesting LSD/GCC/FSAD also reports the corresponding `*_LEGACY` scores. CRW uses HRTF only.
All legacy scores use the historical horizontal decoder `L/R = sqrt(2)*W +/- 0.7*Y`,
with a joint peak limit of 0.99; native stereo is unchanged. They share the same selected
clips and reference duration. GCC_LEGACY restores May's additive-epsilon normalization
and lag bounds, still reporting MSE x10000.
LSD and FSAD retain their existing formulas and scales.
Legacy scores are computed only after selection and never enter candidate ranking.
Historical table reproduction also requires the original test set, selection and audio export.
For legacy alone, use e.g. `--metrics lsd_legacy,gcc_legacy --no-best-of-three`; no HRTF is needed.

Output includes pooled scores, scores per edit type and their equal-weight macro.
Distribution metrics require two distinct clips per side; insufficient groups
and incomplete macro values are null. New HRTF/preprocessing scores need
recomputation rather than direct comparison with legacy table numbers.

Weight sources: [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn),
[VGGish](https://github.com/harritaylor/torchvggish),
[CLAP](https://huggingface.co/laion/larger_clap_general),
[StereoCRW](https://github.com/IFICL/stereocrw).
