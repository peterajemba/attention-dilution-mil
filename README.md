# Attention dilution in slide-level pathology

Code and result summaries for "Attention Dilution in Slide-Level Pathology: When Few Tiles Hold the Lesion" (P. Ajemba). The paper shows that bounded attention scores set a smallest lesion share that attention multiple instance learning can report, places attention pooling on the sparse-mixture detection boundary, and adds Mondrian conformal sets grouped by estimated lesion size. It checks this on CAMELYON16 (with the original and the Camelyon+ labels) and on CAMELYON17.

## Data
- CAMELYON16 and CAMELYON17: AWS Registry of Open Data, bucket `camelyon-dataset` (us-west-2), CC0. The scripts read tiles by HTTP range requests; no slide is stored whole and no image pixels are kept.
- Camelyon+ labels and outlines (Ling et al., arXiv:2411.10752), CC0, from ScienceDB. `data/camelyon_plus/labels_original_names.csv` maps them to the original slide names.
- Phikon (owkin/phikon, revision 057cc0295895c2df3dd7681a89680da6015cbefe) is downloaded from Hugging Face under Owkin's non-commercial licence. Its weights, the tile embeddings, the per-tile scores and the reference embeddings are not in this repository. The results folders do hold per-slide outputs of the models trained on those embeddings (slide scores, attention shares and summary statistics), which the paper's tables are computed from.

## Layout
- `src/`: all CPU code. `slide_index.py`, `witness_stats.py` (tile grids and lesion sizes); `features.py` (62 hand-made features); `phikon_features.py`, `phikon_features_20x.py` (Phikon at about 9x and 20x); `sim_boundary.py` (simulations); `mil.py`, `analyze_mil.py` (attention MIL in JAX, 5 seeds); `pooling_fixed_scorer.py`, `predict_detectability.py`, `fp_clustering.py`, `conformal_fixed_scorer.py` (fixed tile scorer, pooling rules, predicted detectability, clustering of false-positive tiles, conformal sets); `mil_resplit.py`, `analyze_resplit.py` (20 random re-splits, resumable); `c17_index.py`, `mil_c17.py`, `analyze_c17.py`, `h4_training_check.py` (CAMELYON17); `make_cplus_reference.py`, `cplus_outlines.py`, `run_cplus_pipeline.sh` (Camelyon+); `make_tmi_figures.py` (Figs. 1 and 2).
- `c17_20x_kit/`: the CAMELYON17 run at 20x, written for an Apple GPU (`./run.sh setup|check|embed|experiments|pack`). Its `data/` folder (CAMELYON17 tile index, CAMELYON16-trained MIL parameters from `src/train_c16_params.py`, reference embeddings for the device check) is not included and must be rebuilt.
- `results*/`: the summaries behind every table and figure. `results/` hand-made features; `results_phikon/` Phikon at about 9x; `results_phikon20x/` at 20x; `results_phikon20x_cplus/` 20x with Camelyon+ labels; `results_phikon_c17/`, `results_phikon20x_c17/`, `results_phikon20x_c17_cplus/` CAMELYON17.
- `data/`: slide lists with labels and hospitals.

## Run order (hand-made features; the Phikon runs swap the feature folder and results folder)
    pip install -r requirements.txt
    python3 -I src/slide_index.py IDX1024 1024
    python3 -I src/slide_index.py IDX512 512
    python3 -I src/witness_stats.py IDX512 data/reference.csv results/witness_stats_tile512.csv
    python3 -I src/features.py IDX1024 FEAT
    python3 -I src/sim_boundary.py results/sim_N1e3.csv 1000 2000 3
    python3 -I src/sim_boundary.py results/sim_N1e4.csv 10000 1000 1
    python3 -I src/sim_boundary.py results/sim_N1e5.csv 100000 400 2
    for s in 0 1 2 3 4; do python3 -I src/mil.py FEAT data/reference.csv results $s; done
    python3 -I src/analyze_mil.py results results/mil_summary.json
    python3 -I src/pooling_fixed_scorer.py FEAT data/reference.csv results
    python3 -I src/predict_detectability.py results FEAT data/reference.csv
    python3 -I src/conformal_fixed_scorer.py results
    python3 -I src/make_tmi_figures.py results figures

Software: Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.10, scikit-image 0.26, JAX 0.12 with Optax 0.2.9, tifffile, imagecodecs; PyTorch 2.16 and Transformers 5.27 for Phikon.

## Licence
MIT for the code. The result summaries are derived from CC0 data.
