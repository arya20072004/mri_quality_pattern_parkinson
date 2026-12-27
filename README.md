# MRI Quality and Parkinson's Pattern Analysis

A study project with two parts: it scores the quality of a brain MRI scan, then looks for patterns linked to Parkinson's disease in resting-state fMRI.

**The Parkinson's model doesn't work on new people yet.** On 40 people from a dataset it had never seen, it was right 21 times, about the same as a coin flip.

> For research and learning only. It is not a medical tool and must not be used for diagnosis.

## Results

| Test | People | Accuracy | Always guessing the larger group |
|---|---|---|---|
| Different dataset (TaoWu), never used in training | 40 | **52.5%** (21 of 40) | 50.0% |
| 5-fold cross-validation on NEUROCON | 43 | 64.7% ± 8.9% | 62.8% |
| Same people it was trained on (NEUROCON) | 43 | 100% (43 of 43) | Not a real test |

**Why this README used to say 77.1%:** that figure was 64 right out of 83, but 43 of those 83 were the people the model was trained on. Take them out and 52.5% is left. The apps in this repo still show 77.1%.

What I take from this:

- **It memorised its training data.** It has 135 features and only 43 people to learn from.
- **High confidence means little.** 13 of its 19 mistakes on TaoWu were marked "High" confidence.
- **TaoWu is a hard test, and not quite a fair one.** Its scans took one image every 2.0 seconds and NEUROCON's every 3.48, but the pipeline used 3.48 for both. That affects the filtering, so it needs fixing before testing again.

The saved predictions are in this repo, so you can check the split yourself:

```python
import json

people = json.load(open("demo_data.json"))
for name in ("neurocon", "taowu"):
    group = [p for p in people if p["dataset"] == name]
    right = sum(p["prediction"]["label"] == p["true_label"] for p in group)
    print(name, right, "of", len(group))
```

The 64.7% comes from my original training run, and its log isn't in the repo.

## How it works

**1. Scan quality.** Six measurements from the T1 scan (signal-to-noise, contrast-to-noise, sharpness, brain coverage, uniformity and ghosting) are combined into a score out of 100 and a grade: A, B, C or FAIL. A scan graded FAIL isn't passed on.

All 83 scans got an A, scoring between 81.4 and 85.3. Sharpness and coverage came out the same for every scan. The check also gave a B to pure random noise, so it can't be trusted to catch a bad scan yet.

**2. Parkinson's pattern.** From the fMRI scan:

1. Keep the brain voxels, remove drift, and filter to 0.01 to 0.10 Hz.
2. Group the voxels into 15 regions with k-means.
3. Build 135 features: how strongly each pair of regions moves together, plus two activity measures for each region.
4. Keep the 40 most useful features and classify with gradient boosting.

I also tried models on the T1 images (`train.py`, `train_2d.py`, `train_final.py`). Their results aren't recorded here.

## Data

| Dataset | People | Control | Parkinson's | Used for |
|---|---|---|---|---|
| [NEUROCON](https://fcon_1000.projects.nitrc.org/indi/retro/parkinsons.html) | 43 | 16 | 27 | Training the final model |
| [TaoWu](https://fcon_1000.projects.nitrc.org/indi/retro/parkinsons.html) | 40 | 20 | 20 | Testing the final model |
| [NTUA](https://github.com/ails-lab/ntua-parkinson-dataset) | 71 | 21 | 50 | T1 image experiments only |

The NTUA numbers are the people in `data/labels/ntua_slices.csv`. The scans themselves aren't in this repo. NEUROCON (1.6 GB) and TaoWu (1.4 GB) are free to download under a CC BY-NC-SA licence:

```bash
curl -O https://fcp-indi.s3.amazonaws.com/data/Projects/INDI/umf_pd/neurocon.tar.gz
curl -O https://fcp-indi.s3.amazonaws.com/data/Projects/INDI/umf_pd/taowu.tar.gz
```

## Run the app

Setup tested with Python 3.12 on Windows.

```bash
git clone https://github.com/arya20072004/mri_quality_pattern_parkinson.git
cd mri_quality_pattern_parkinson
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install streamlit==1.28.2 altair==4.2.2 "pyarrow<18" nibabel scipy scikit-learn matplotlib
streamlit run app_cloud.py
```

You can upload your own T1 and fMRI scans, or look through the saved results for the 83 people. Uploaded fMRI is sampled at every second voxel to save memory, so its results can differ from the full pipeline.

`requirements.txt` also covers training, but it doesn't limit `pyarrow`, and newer versions stop the app from starting.

`app.py` is the original local version. It expects the folder path on my computer, so use `app_cloud.py`.

## Retraining

The scripts in `src/` won't run as they are:

- Each one has the project path from my computer in `BASE`. Change it to yours.
- The CSV files in `data/labels/` also contain my paths.
- The script that fixed the format of the TaoWu fMRI files isn't in the repo.

`src/train_production.py` trains the final model and only needs NEUROCON. `src/pipeline.py` runs both parts on everyone.

## What I'd do next

1. Use each scan's own timing instead of 3.48 for all of them.
2. Report accuracy only on people the model hasn't seen, in the README and the apps.
3. Train across both datasets, always testing on the one left out.
4. Rework the quality check and test it on scans known to be bad.

## References

- NEUROCON and TaoWu: [INDI Parkinson's datasets](https://fcon_1000.projects.nitrc.org/indi/retro/parkinsons.html), NITRC
- NTUA Parkinson Dataset: [ails-lab](https://github.com/ails-lab/ntua-parkinson-dataset)
- Esteban et al. (2017), MRIQC: Advancing the automatic prediction of image quality in MRI
- Skidmore et al., Reliability analysis of the resting state can sensitively and specifically identify the presence of Parkinson disease

---

Made by Arya Borhade. More projects on [my portfolio](https://arya-borhade.vercel.app/).
