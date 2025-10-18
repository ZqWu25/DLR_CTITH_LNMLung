import os
os.environ["OMP_NUM_THREADS"] = '1'
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
import re
from tqdm import tqdm

# USER CONFIGURABLE PATHS - PLEASE MODIFY BEFORE RUNNING
INPUT_CSV_PATH = r'PATH_TO_INPUT_CSV_FILE'  # Example: r'D:\path\to\your\features.csv'
OUTPUT_CSV_PATH = r'PATH_TO_OUTPUT_CSV_FILE'  # Example: r'D:\path\to\save\ITH_features.csv'

# Read data
data = pd.read_csv(INPUT_CSV_PATH)
pattern = r'(.*?)_'
data['ID'] = data['filename'].apply(lambda x: re.match(pattern, x).group(1))
# Move ID column to the first position
data.insert(0, 'ID', data.pop('ID'))

# Initialize an empty dictionary to store cluster counts
cluster_counts_df = {}

# Get all feature columns (excluding filename and ID)
features = data.drop(['filename', 'ID',], axis=1).columns

for feature_column in tqdm(features):
    # Standardize current feature data
    scaler = StandardScaler()
    group_data_scaled = scaler.fit_transform(data[[feature_column]])
    
    best_bic = float('inf')
    best_num_clusters = None
    
    # Try different cluster numbers and select the best one
    for num_clusters in range(1, 6):  # Try up to 5 clusters
        # Initialize GMM model
        gmm = GaussianMixture(n_components=num_clusters, covariance_type='full', n_init=3, max_iter=100, tol=1e-3, random_state=42)
    
        # Fit model and calculate BIC value
        gmm.fit(group_data_scaled)
        bic = gmm.bic(group_data_scaled)
        
        # Update best cluster number and corresponding cluster labels
        if bic < best_bic:
            best_bic = bic
            best_num_clusters = num_clusters
            cluster_labels = gmm.fit_predict(group_data_scaled)
    # print(best_num_clusters)
    
    # Count clusters for each ID
    cluster_counts = {}
    for ID, cluster_label in zip(data['ID'], cluster_labels):
        if ID not in cluster_counts:
            cluster_counts[ID] = set()
        cluster_counts[ID].add(cluster_label)

    # Add cluster counts to the dictionary
    cluster_counts_df[feature_column] = [len(counts) for counts in cluster_counts.values()]

# Convert results to DataFrame
cluster_counts_df = pd.DataFrame(cluster_counts_df)
# Add ID column in original order
ID_order = data['ID'].unique()
cluster_counts_df.insert(0, 'ID', ID_order)


# Save results to CSV file
cluster_counts_df.to_csv(OUTPUT_CSV_PATH, index=False)
