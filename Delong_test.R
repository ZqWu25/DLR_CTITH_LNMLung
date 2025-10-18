library(pROC)
library(ggplot2)

# Read CSV files
data1 <- read.csv("/prob1.csv")
data2 <- read.csv("/prob2.csv")

# Extract predicted probabilities and true labels
model_a_probs <- data1$probs
model_b_probs <- data2$probs
true_labels1 <- data1$label  # Ensure the column name matches the one in your CSV file
true_labels2 <- data2$label
# Calculate ROC curve objects
roc_a <- roc(response = true_labels1, predictor = model_a_probs)
roc_b <- roc(response = true_labels2, predictor = model_b_probs)

# Calculate AUC values
auc_a <- auc(roc_a)
auc_b <- auc(roc_b)

# Perform DeLong test
delong_test <- roc.test(roc_a, roc_b, method = "delong")
print(delong_test)  # Print DeLong test results