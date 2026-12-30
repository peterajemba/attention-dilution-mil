#!/bin/bash
# Waits for the 20x extraction, checks it, then runs the CAMELYON16 experiments on it.
cd "$(dirname "$0")/.."
F=data/features_phikon20x_tile1024; R=results_phikon20x
while pgrep -f "src/phikon_features_20x.py" >/dev/null; do sleep 60; done
n=$(ls $F | grep -c '\.npz$'); [ "$n" -eq 399 ] || { echo "only $n files"; exit 1; }
python3 -I -c "
import numpy as np,glob,sys
bad=[f for f in glob.glob('$F/*.npz') if not np.load(f)['embedded'].all()]
print('not fully embedded:',len(bad)); sys.exit(1 if bad else 0)" || exit 1
mkdir -p $R
for s in 0 1 2 3 4; do [ -f $R/mil_seed$s.csv ] || python3 -I src/mil.py $F data/reference.csv $R $s >> logs/mil_phikon20x.log 2>&1; done
python3 -I src/analyze_mil.py $R $R/mil_summary.json > logs/analyze_phikon20x.log 2>&1
python3 -I src/pooling_fixed_scorer.py $F data/reference.csv $R > logs/pool_phikon20x.log 2>&1
python3 -I src/predict_detectability.py $R $F data/reference.csv > logs/detect_phikon20x.log 2>&1
python3 -I src/conformal_fixed_scorer.py $R > logs/conformal_phikon20x.log 2>&1
echo PIPELINE DONE
