import pandas as pd

# 1. Load your dataset
# If your input file is already a TSV, use sep='\t'. If it's a CSV, leave it as is.
df = pd.read_csv('dataset/TimeSeriesRegression/nf_combined.csv')


# 2. Define the columns: Move F1Dynflow to index 0, drop Time and Temp Water
cols_to_keep = ['F1Dynflow', 'Freq', 'Power', 'Pressure OUT', 'Pressure IN']
df_transformed = df[cols_to_keep]

# 3. Split the dataset in two
midpoint = len(df_transformed) // 2
part1 = df_transformed.iloc[:midpoint]
part2 = df_transformed.iloc[midpoint:]

# 4. Save to .tsv format
# sep='\t' creates the tab separation
# header=False removes the labels
# index=False removes the row numbers
part1.to_csv('dataset/TimeSeriesRegression/NF/NF_TRAIN.tsv', sep='\t', header=False, index=False)
part2.to_csv('dataset/TimeSeriesRegression/NF/NF_TEST.tsv', sep='\t', header=False, index=False)

print("Files saved as .tsv without headers.")