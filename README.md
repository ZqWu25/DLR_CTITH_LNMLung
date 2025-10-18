# DLR CTITH LNMLung

This repository contains the code for machine learning, radiomics, and R statistical analysis used in the paper titled "CT-based intratumoral heterogeneity quantification fusing deep learning radiomics for predicting lymph node metastasis in early-stage lung adenocarcinoma: a multicenter study".

## Project Overview
This project aims to develop a predictive model for lymph node metastasis in early-stage lung adenocarcinoma using CT-based intratumoral heterogeneity quantification, fusing deep learning and radiomics approaches. The repository includes tools for feature generation, selection, model building, and statistical analysis.

## Repository Structure
```
├── Delong_test.R             
├── Feature_correlation.ipynb  
├── Feature_generation/        
│   ├── DL_feature.py          
│   ├── ITH_feature/           
│   │   ├── Subregional_clustering.py       
│   │   ├── Subregional_feature_extraction.py  
│   │   └── Subregional_segmentation.py     
│   └── Radiomics_feature.py   
├── Feature_selection.ipynb    
├── GSEA.R                     
├── Model_xgb.ipynb            
└── README.md                  
```

## Key Components

### Feature Generation
1. **Deep Learning Features**: Extracts features using pre-trained ResNet18 model
2. **Radiomics Features**: Uses pyradiomics to extract quantitative imaging features
3. **Intratumoral Heterogeneity (ITH) Analysis**:
   - Subregional Segmentation: Divides tumor into subregions using SLIC superpixel algorithm
   - Subregional Feature Extraction: Extracts radiomics features from each subregion
   - Subregional Clustering: Applies Gaussian Mixture Models to identify heterogeneity patterns

### Analysis Pipeline
1. **Feature Selection**: Methods to identify most discriminative features
2. **Model Building**: XGBoost-based predictive modeling
3. **Statistical Analysis**: Delong test, correlation analysis, and GSEA

## Usage

### Data Preparation
1. **For DL Feature Extraction**:
   - Images should be in '.jpg', '.png', '.jpeg' format
   - Each image should include the region of interest

2. **For ITH Feature Extraction**:
   - Images should be in '.jpg', '.png', '.jpeg' format
   - Each image should include the region of interest, 64x64 pixels in size

3. **For Radiomics Feature Extraction**:
   - Images and masks should be in NIfTI format (.nii.gz)

### Feature Extraction
1. **DL Features**:
   ```bash
   python Feature_generation/DL_feature.py
   ```

2. **Radiomics Features**:
   ```bash
   python Feature_generation/Radiomics_feature.py
   ```

3. **ITH Features**:
   - First perform subregional segmentation:
     ```bash
     python Feature_generation/ITH_feature/Subregional_segmentation.py
     ```
   - Then extract features from subregions:
     ```bash
     python Feature_generation/ITH_feature/Subregional_feature_extraction.py
     ```
   - Finally perform clustering analysis:
     ```bash
     python Feature_generation/ITH_feature/Subregional_clustering.py
     ```

### Analysis
- Follow the Python scripts for feature selection and correlation analysis:
  - `Feature_selection.py`
  - `Feature_correlation.py`
- Follow the Jupyter notebook for model building:
  - `Model_xgb.ipynb`

- Run R scripts for statistical analysis:
  ```bash
  Rscript Delong_test.R
  Rscript GSEA.R
  ```

## Requirements
- Python 3.10
- Required Python packages: torch, torchvision, pandas, numpy, scikit-learn, SimpleITK, pyradiomics, opencv-python
- R and required packages for statistical analysis

## Citation
If you find this code useful for your research, please cite our paper.
