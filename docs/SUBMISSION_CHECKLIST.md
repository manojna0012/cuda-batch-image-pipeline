# Submission Checklist

## 1. Put the code in the Coursera lab
Upload the project files into the capstone lab's `project/` folder (or
`git clone` your GitHub repo there). Keep the template's existing `LICENSE`.

## 2. Get data
```bash
data/download_data.sh        # SIPI aerials. If blocked, upload images into data/
```
Even with no download, `data/Lena.png` and the synthetic stress test give
valid runs. More real images make a stronger submission ("large data").

## 3. Build, run, package
```bash
make build                   # should finish with no errors
./run.sh                     # look for "all images PASS" in each summary
./package_artifacts.sh       # -> proof_of_execution.tar.gz and results/
```
If the stress test is too slow or runs out of memory, use `./run.sh --quick`
or edit `STRESS_COUNT` / `STRESS_SIZE` in `run.sh`.

## 4. Push to GitHub (public repo)
```bash
git init && git add . && git commit -m "GPU batch image pipeline capstone"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```
`results/` (log, CSVs, sample images) is committed. `output/` and the
downloaded data are git-ignored. If pushing from the lab isn't possible,
download the folder and push from your own machine.

## 5. Fill in the Coursera form
| Field | What to submit |
|-------|----------------|
| Project Title | CUDA Batch Image Enhancement and Edge Detection Pipeline |
| Code repository URL | your public GitHub repo URL |
| Proof of execution | upload `proof_of_execution.tar.gz` (if too large: `./package_artifacts.sh --no-images` plus a few images) |
| Code Project Description | `docs/project_description.md`, with your real numbers filled in |
| Presentation | 5–10 minute video following `docs/presentation_script.md`; add the link to README.md too |

## Rubric mapping
- Repo + README + CLI + Google style + Makefile/run.sh → 40/40
- Before/after images + CSV/log covering many images in one execution → 20/20
- Description with algorithms, results, lessons → 20/20
- Video ≥ 5 min with live demo and next steps → 20/20
