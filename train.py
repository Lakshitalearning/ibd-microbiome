"""Train once on your computer: python train.py PROFILES METADATA"""
import sys

import microbiome as mb

if len(sys.argv) != 3:
    sys.exit("Usage: python train.py data/taxonomic_profiles.tsv.gz data/hmp2_metadata.csv")
result = mb.run(*mb.load(sys.argv[1], sys.argv[2]))
mb.save_results(result)
print(result["scores"].round(3))
print(result["log"]["status"].value_counts())
print("Saved to results/. Commit that folder, not data/.")
