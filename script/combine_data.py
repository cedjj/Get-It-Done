
import pandas as pd
import os

PART1 = "data/gid_cases_part1.csv.gz"
PART2 = "data/gid_cases_part2.csv.gz"

OUTPUT = "data/gid_cases.csv.gz"

# Read both files
df1 = pd.read_csv(PART1)
df2 = pd.read_csv(PART2)

# Combine while preserving row order
df = pd.concat([df1, df2], ignore_index=True)

# Save as the original filtered filename
df.to_csv(
    OUTPUT,
    index=False,
    compression="gzip"
)

print("Dataset successfully reconstructed!")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("File:", OUTPUT)
