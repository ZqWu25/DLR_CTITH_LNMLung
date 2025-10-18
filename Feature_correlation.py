import pandas as pd
import os

# Please set your input and output paths here
INPUT_CSV_PATH = "PATH_TO_YOUR_INPUT_CSV"
OUTPUT_CSV_PATH = "PATH_TO_SAVE_CORRELATION_MATRIX"

# Read CSV file
df = pd.read_csv(INPUT_CSV_PATH)

# Calculate correlation matrix
corr_matrix = df.corr()

# Export correlation matrix to CSV file
# Create directory if it doesn't exist
os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)
corr_matrix.to_csv(OUTPUT_CSV_PATH)
print(f"Correlation matrix saved to {OUTPUT_CSV_PATH}")