import numpy as np
import pandas as pd
from sklearn import preprocessing
from scipy.stats import levene, ttest_ind
from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import RFE
from sklearn import tree
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Path configuration - Please modify these paths according to your actual file locations
TRAIN_CSV_PATH = "YOUR_TRAIN_CSV_PATH"  
VALIDATION_CSV_PATH = "YOUR_VALIDATION_CSV_PATH" 
EXTERNAL_CSV_PATH = "YOUR_EXTERNAL_CSV_PATH" 
TCIA_CSV_PATH = "YOUR_TCIA_CSV_PATH"
OUTPUT_TRAIN_PATH = "YOUR_OUTPUT_TRAIN_PATH"
OUTPUT_VALIDATION_PATH = "YOUR_OUTPUT_VALIDATION_PATH" 
OUTPUT_EXTERNAL_PATH = "YOUR_OUTPUT_EXTERNAL_PATH" 
OUTPUT_TCIA_PATH = "YOUR_OUTPUT_TCIA_PATH"  

random_state = 2024  # Set random seed

def apply_variance_threshold(data, quantile_threshold=0.75):
    """
    Apply variance threshold feature selection.
    
    Args:
        data (pd.DataFrame): Input dataframe with 'label' column
        quantile_threshold (float): Quantile value for variance threshold calculation
        
    Returns:
        pd.DataFrame: Dataframe with selected features based on variance threshold
    """
    # Separate features and labels
    var_X = data.drop(columns=['label'])
    var_y = data['label']
    
    # Calculate variance threshold
    threshold = var_X.var().quantile(quantile_threshold)
    
    # Initialize variance selector
    variance_selector = VarianceThreshold(threshold=threshold)
    
    # Fit and transform data using variance selector
    X_selected = variance_selector.fit_transform(var_X)
    
    # Get indices of retained features
    selected_indices = variance_selector.get_support(indices=True)
    
    # Extract names of retained features based on indices
    selected_features = var_X.columns[selected_indices]
    print(f"Number of features after variance selection: {len(selected_features)}")
    
    # Extract selected feature columns based on retained feature indices
    X_selected_df = var_X[selected_features]
    
    # Combine selected feature columns with label column
    result_data = pd.concat([X_selected_df, var_y], axis=1)
    return result_data

def apply_t_test(data, alpha=0.05):
    """
    Apply t-test feature selection.
    
    Args:
        data (pd.DataFrame): Input dataframe with 'label' column
        alpha (float): Significance level for t-test
        
    Returns:
        pd.DataFrame: Dataframe with selected features based on t-test
    """
    # Get data where label is 0
    class0_data = data[data['label'] == 0]
    # Get data where label is 1
    class1_data = data[data['label'] == 1]
    
    # Initialize variable
    selected_columns = []
    
    # Iterate through columns of the dataset
    for column_name in class1_data.drop(columns=['label']):
        # Levene's test for equality of variances
        if levene(class1_data[column_name], class0_data[column_name])[1] > alpha:
            # t-test (assuming equal variances)
            if ttest_ind(class1_data[column_name], class0_data[column_name], equal_var=True)[1] < alpha:
                selected_columns.append(column_name)
            else:
                print(f'Removed feature: {column_name}')
        else:
            # t-test (assuming unequal variances)
            if ttest_ind(class1_data[column_name], class0_data[column_name], equal_var=False)[1] < alpha:
                selected_columns.append(column_name)
            else:
                print(f'Removed feature: {column_name}')
 
    print(f"Number of features remaining after t-test selection: {len(selected_columns)}")
    
    # Ensure 'label' is included
    if 'label' not in selected_columns:
        selected_columns = ['label'] + selected_columns
    
    # Filter dataframes
    class1_data = class1_data[selected_columns]
    class0_data = class0_data[selected_columns]
    
    # Combine and shuffle
    result_data = pd.concat([class1_data, class0_data])
    result_data = result_data.sample(frac=1.0, random_state=random_state)
    
    return result_data

def apply_rfe(data, n_features_to_select=10, estimator=None):
    """
    Apply Recursive Feature Elimination (RFE).
    
    Args:
        data (pd.DataFrame): Input dataframe with 'label' column
        n_features_to_select (int): Number of features to select
        estimator: Estimator to use for feature ranking
        
    Returns:
        pd.DataFrame: Dataframe with selected features based on RFE
    """
    X = data.drop(columns=['label'])
    y = data['label'] 
    
    # Initialize model if not provided
    if estimator is None:
        estimator = tree.DecisionTreeClassifier(max_depth=3, random_state=random_state)
    
    # Initialize RFE object
    selector = RFE(estimator=estimator, n_features_to_select=n_features_to_select, step=1)
    
    # Run RFE algorithm
    selector = selector.fit(X, y)
    
    # Get names of selected features
    selected_features = [name for i, name in enumerate(X.columns) if selector.support_[i]]
    
    # Filter features
    X_selected = X[selected_features]
    result_data = pd.concat([X_selected, y], axis=1)
    print(f"Selected features: {selected_features}")
    
    return result_data

def apply_vif_selection(data, max_vif=5):
    """
    Apply VIF (Variance Inflation Factor) for collinearity check.
    Removes features with high VIF values until all VIFs are below the threshold.
    
    Args:
        data (pd.DataFrame): Input dataframe with 'label' column
        max_vif (float): Maximum allowed VIF value
        
    Returns:
        pd.DataFrame: Dataframe with features selected based on VIF
    """
    # Function to calculate VIF
    def calculate_vif(df):
        vif_df = pd.DataFrame()
        vif_df["variables"] = df.columns
        vif_df["VIF"] = [variance_inflation_factor(df.values, i) for i in range(df.shape[1])]
        return vif_df
    
    X = data.drop(columns=['label'])
    y = data['label']
    column_names = X.columns
    
    # Standardize features
    X_SS = X.astype(np.float32)
    scaler = preprocessing.StandardScaler()
    X_SS = scaler.fit_transform(X_SS)
    X_SS = pd.DataFrame(X_SS, columns=column_names)
    
    # Calculate correlation
    correlation_matrix = X_SS.corr()
    
    # Calculate initial VIF
    vif_result = calculate_vif(X_SS)
    
    # Iteratively remove features with highest VIF until all are below max_vif
    while vif_result['VIF'].max() > max_vif:
        # Find feature with highest VIF
        max_vif_feature = vif_result.loc[vif_result['VIF'].idxmax(), 'variables']
        print(f"Removing feature '{max_vif_feature}' with VIF: {vif_result['VIF'].max():.2f}")
        
        # Remove the feature
        X_SS = X_SS.drop(max_vif_feature, axis=1)
        vif_result = calculate_vif(X_SS)
    
    print("Final VIF values:")
    print(vif_result)
    
    # Create result dataframe with selected features
    X_original = X[X_SS.columns]
    result_data = pd.concat([X_original, y], axis=1)
    
    return result_data

def main():
    # Load training data
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    
    # Extract ID column
    patient_ids = train_df['ID']
    feature_df = train_df.drop(columns=['ID'])
    
    # Shuffle data
    feature_df = feature_df.sample(frac=1.0, random_state=random_state)
    
    # Display data information
    print(f"Total number of feature rows: {len(feature_df)}")
    print(f"Total number of different features: {feature_df.shape[1]}")
    
    # Step 1: Apply variance threshold selection
    feature_df1 = apply_variance_threshold(feature_df)
    
    # Step 2: Apply t-test selection
    feature_df2 = apply_t_test(feature_df1)
    
    # Step 3: Apply RFE selection
    feature_df3 = apply_rfe(feature_df2, n_features_to_select=10)
    
    # Step 4: Apply VIF selection
    feature_df4 = apply_vif_selection(feature_df3)
    
    # Combine ID column with selected features
    selected_feature_df = pd.concat([patient_ids, feature_df4], axis=1)
    
    # Get final column index
    selected_columns = selected_feature_df.columns
    
    # Process and save all datasets using a list of tuples for better maintainability
    datasets = [
        (TRAIN_CSV_PATH, OUTPUT_TRAIN_PATH, "Training"),
        (VALIDATION_CSV_PATH, OUTPUT_VALIDATION_PATH, "Validation"),
        (EXTERNAL_CSV_PATH, OUTPUT_EXTERNAL_PATH, "External"),
        (TCIA_CSV_PATH, OUTPUT_TCIA_PATH, "TCIA")
    ]
    
    for input_path, output_path, dataset_name in datasets:
        # Load dataset
        df = pd.read_csv(input_path)
        # Filter columns
        df_selected = df[selected_columns]
        # Save filtered dataset
        df_selected.to_csv(output_path, index=False)
        print(f"{dataset_name} dataset saved to: {output_path}")

if __name__ == "__main__":
    main()

