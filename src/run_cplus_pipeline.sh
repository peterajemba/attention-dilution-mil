#!/bin/bash
# CAMELYON16 experiments at 20x with the Camelyon+ slide labels (make_cplus_reference.py first).
cd "$(dirname "$0")/.."
F=${1:-data/features_phikon20x_cplus}; REF=data/reference_cplus.csv; R=results_phikon20x_cplus; L=logs/cplus
mkdir -p $R $L
for s in 0 1 2 3 4; do [ -f $R/mil_seed$s.csv ] || python3 -I src/mil.py $F $REF $R $s >> $L/mil.log 2>&1; done
python3 -I src/analyze_mil.py $R $R/mil_summary.json > $L/analyze.log 2>&1
python3 -I src/pooling_fixed_scorer.py $F $REF $R > $L/pool.log 2>&1
python3 -I src/predict_detectability.py $R $F $REF > $L/detect.log 2>&1
python3 -I src/conformal_fixed_scorer.py $R > $L/conformal.log 2>&1
echo OFFICIAL DONE
[ -f $R/mil_resplit.csv ] || python3 -I src/mil_resplit.py $F $REF $R/mil_resplit.csv 20 > $L/resplit.log 2>&1
python3 -I src/analyze_resplit.py $R/mil_resplit.csv > $R/resplit_summary.txt 2>&1
echo PIPELINE DONE
