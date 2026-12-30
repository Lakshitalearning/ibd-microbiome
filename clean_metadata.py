"""Keep only the columns and rows the model uses. The original file is not changed."""
import pandas as pd
COLUMNS = ["External ID", "Participant ID", "data_type", "diagnosis"]
meta=pd.read_csv("data/hmp2_metadata_2018-08-20.csv",usecols=COLUMNS, low_memory=False)
meta = meta[meta["data_type"] == "metagenomics"].drop_duplicates()
meta.to_csv("data/metadata_clean.csv", index=False)
print(f"{len(meta)} rows, {meta['Participant ID'].nunique()} patients")
print(meta["diagnosis"].value_counts(dropna=False))
