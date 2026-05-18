# ===================== Environment Setup =======================
rm(list = ls())
# Load required packages (unique list)
required_packages <- unique(c(
  "caret", "e1071", "xgboost", "randomForest", "pROC", "naivebayes",
  "glmnet", "ggplot2", "shapviz", "kernelshap", "kernlab",
  "brnn", "lme4", "RSNNS", "Cubist", "deepnet", "caretEnsemble",
  "mgcv", "dplyr", "magrittr", "ggbeeswarm"
))
# Install missing packages if needed (comment out if not required)
install.packages(setdiff(required_packages, rownames(installed.packages())))
invisible(lapply(required_packages, library, character.only = TRUE))

# ========= Define a consistent ggplot theme for SHAP plots ==========================
theme_shap <- function() {
  theme_bw() +
    theme(
      panel.grid = element_blank(),
      axis.text.x = element_text(family = "serif", colour = "black", size = 14),
      axis.text.y = element_text(family = "serif", colour = "black", size = 14),
      axis.title.x = element_text(size = 16, color = "black", family = "serif"),
      axis.title.y = element_text(size = 16, color = "black", family = "serif"),
      legend.position = c(0.8, 0.2),
      legend.title = element_blank(),
      legend.text = element_text(family = "serif", colour = "black", size = 14)
    )
}

# ======= Part 1: Train multiple base models and perform SHAP analysis ==========
cat("\n========== Part 1: Base Model Training and SHAP Analysis ==========\n")
# Read data from CSV file (first column = target variable "NNI", rest = features)
newdata <- read.csv("data.csv",header = TRUE,sep = ",")
nc <- ncol(newdata)
set.seed(10)
# Preprocess: center and scale features based on the whole dataset
preProcValues <- preProcess(newdata[, -1], method = c("center", "scale"))
trainsetTransformed <- predict(preProcValues, newdata)
# Training control: 5x5 repeated cross-validation
cv_control <- trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = 5,
  savePredictions = "final"
)
# Formula using target variable "NNI"
formula <- as.formula(paste("NNI", "~ ."))
# -------- Helper function to compute and save SHAP importance ------------------
compute_shap_importance <- function(model, data, output_file) {
  shap_values <- kernelshap(model, data)
  shap_vis <- shapviz(shap_values, data)
  
  # Bee swarm plot
  print(sv_importance(shap_vis, kind = "bee", show_numbers = TRUE, max_display = 10) +
          theme_shap() +
          labs(x = "SHAP value (Impact on model output)", y = NULL))
  
  # Bar plot (for some models we also generate a bar plot; keep as needed)
  if (exists("do_bar") && do_bar) {
    print(sv_importance(shap_vis, kind = "bar", show_numbers = TRUE, max_display = 10) +
            scale_fill_gradient2(low = 'blue', high = 'red') +
            theme_shap() +
            labs(x = "Feature Importance (Mean absolute SHAP)", y = NULL))
  }
  
  # Save importance values
  shap_mat <- as.matrix(shap_vis$S)
  mean_abs_shap <- colMeans(abs(shap_mat))
  importance_df <- tibble(
    feature = names(mean_abs_shap),
    importance = as.numeric(mean_abs_shap)
  ) %>%
    arrange(desc(importance))
  write.table(importance_df, output_file)
  return(importance_df)
}
# ---------------- Model 1: SVM with Radial Kernel ------------------------
cat("\nTraining SVM (Radial)...\n")
trainedModel_svmRadial <- caret::train(
  formula, data = trainsetTransformed, method = "svmRadial",
  prob.model = FALSE, trControl = cv_control
)
importance_svmRadial <- compute_shap_importance(
  trainedModel_svmRadial,
  trainsetTransformed[, -1],
  "E:\\SHAP_svmRadial.txt"
)
# -------------- Model 2: Neural Network (nnet)-----------------
cat("\nTraining Neural Network (nnet)...\n")
trainedModel_nnet <- caret::train(
  formula, data = trainsetTransformed, method = "nnet",
  trControl = cv_control,
  tuneGrid = expand.grid(
    size = seq(from = 2, to = 10, by = 1),
    decay = c(0, 0.1, 0.01, 0.001, 0.0001, 5e-4)
  )
)
importance_nnet <- compute_shap_importance(
  trainedModel_nnet,
  trainsetTransformed[, -1],
  "E:\\SHAP_nnet.txt"
)
# ----------------- Model 3: XGBoost -------------------
cat("\nTraining XGBoost...\n")
trainedModel_xgbTree <- caret::train(
  formula, data = trainsetTransformed, method = "xgbTree",
  trControl = cv_control,
  tuneGrid = expand.grid(
    nrounds = 100, max_depth = 3, eta = 0.1,
    gamma = 0, colsample_bytree = 0.7,
    min_child_weight = 1, subsample = 0.7
  )
)
# For XGBoost we also want a combined plot (kind = "both")
shap_values_xgbTree <- kernelshap(trainedModel_xgbTree, trainsetTransformed[, -1])
shap_vis_xgbTree <- shapviz(shap_values_xgbTree, trainsetTransformed[, -1])
sv_importance(shap_vis_xgbTree, kind = "both", show_numbers = TRUE, max_display = 10) +
  theme_shap() +
  labs(x = "SHAP value (Impact on model output)", y = NULL)
shap_mat <- as.matrix(shap_vis_xgbTree$S)
mean_abs_shap <- colMeans(abs(shap_mat))
importance_xgbTree <- tibble(
  feature = names(mean_abs_shap),
  importance = as.numeric(mean_abs_shap)
) %>%
  arrange(desc(importance))
write.table(importance_xgbTree, "E:\\SHAP_xgbTree_chengsu.txt")
# -------------- Model 4: Random Forest --------------------------------
cat("\nTraining Random Forest...\n")
trainedModel_rf <- caret::train(
  formula, data = trainsetTransformed, method = "rf",
  trControl = cv_control
)
importance_rf <- compute_shap_importance(
  trainedModel_rf,
  trainsetTransformed[, -1],
  "E:\\SHAP_RF.txt"
)
# --------------------- Model 6: Cubist --------------------------
cat("\nTraining Cubist...\n")
trainedModel_cubist <- caret::train(
  formula, data = trainsetTransformed, method = "cubist",
  trControl = cv_control
)
importance_cubist <- compute_shap_importance(
  trainedModel_cubist,
  trainsetTransformed[, -1],
  "E:\\SHAP_chengsu_cubist.txt"
)
# -------------------- Model 7: Multi-Layer Perceptron (mlp)--------------------
cat("\nTraining MLP...\n")
trainedModel_mlp <- caret::train(
  formula, data = trainsetTransformed, method = "mlp",
  trControl = cv_control
)
importance_mlp <- compute_shap_importance(
  trainedModel_mlp,
  trainsetTransformed[, -1],
  "E:\\SHAP_guanjiang_mlp.txt"
)
# ------------------ Model 9: GLM with Elastic Net (glmnet)-----------
cat("\nTraining GLMNET...\n")
trainedModel_glmnet <- caret::train(
  formula, data = trainsetTransformed, method = "glmnet",
  trControl = cv_control
)
importance_glmnet <- compute_shap_importance(
  trainedModel_glmnet,
  trainsetTransformed[, -1],
  "E:\\SHAP_glmnet.txt"
)
# ------------------- Model 10: Gaussian Process (gaussprRadial)-------------
cat("\nTraining Gaussian Process...\n")
trainedModel_gauss <- caret::train(
  formula, data = trainsetTransformed, method = "gaussprRadial",
  trControl = cv_control
)
importance_gauss <- compute_shap_importance(
  trainedModel_gauss,
  trainsetTransformed[, -1],
  "E:\\SHAP_gauss.txt"
)
# ------------------- Model 11: Bayesian Regularized Neural Network (brnn)---------
cat("\nTraining BRNN...\n")
trainedModel_brnn <- caret::train(
  formula, data = trainsetTransformed, method = "brnn",
  trControl = cv_control
)
importance_brnn <- compute_shap_importance(
  trainedModel_brnn,
  trainsetTransformed[, -1],
  "E:\\SHAP_yanghua_brnn.txt"
)
# --------------------- Model 12: SVM with Polynomial Kernel ----------------------
cat("\nTraining SVM (Polynomial)...\n")
trainedModel_svmPoly <- caret::train(
  formula, data = trainsetTransformed, method = "svmPoly",
  trControl = cv_control
)
importance_svmPoly <- compute_shap_importance(
  trainedModel_svmPoly,
  trainsetTransformed[, -1],
  "E:\\SHAP_all_svmPoly.txt"
)

# ======= Part 2: Ensemble Learning (Random Forest on base model predictions)=====
cat("\n========== Part 2: Ensemble Learning (Random Forest) ==========\n")
cat("Please ensure the clipboard now contains the base model predictions dataset.\n")
cat("Expected columns: measured_LCC, RF, XGBoost, Cubist, SVMPoly, GPR, SVMRadial,\n")
cat("BPNN, BRNN, MLP, PLSR, GLMnet, KNN\n")

# Read ensemble data from csv file
newdata <- read.csv("data.csv",header = TRUE,sep = ",")
# Verify required columns exist
required_cols <- c("NNI", "RF", "XGBoost", "Cubist", "SVMPoly", "GPR",
                   "SVMRadial", "BPNN", "BRNN", "MLP", "GLMnet")
if (!all(required_cols %in% names(newdata))) {
  stop("The dataset does not contain the required columns. Please check.")
}
set.seed(10)
# Train Random Forest meta-model
cat("\nTraining Random Forest meta-model...\n")
rf_meta <- randomForest(
  NNI ~ .,
  data = newdata,
  importance = TRUE,
  ntree = 500  # default, can be adjusted
)

# SHAP analysis for the Random Forest model
cat("\nComputing SHAP values for Random Forest...\n")
shap_values_rf_meta <- kernelshap(rf_meta, newdata[, -1])
shap_vis_rf_meta <- shapviz(shap_values_rf_meta, newdata[, -1])

# Bee swarm plot
sv_importance(shap_vis_rf_meta, kind = "bee", show_numbers = TRUE, max_display = 10) +
  theme_shap() +
  labs(x = "SHAP value (Impact on model output)", y = NULL)

# Bar plot
sv_importance(shap_vis_rf_meta, kind = "bar", show_numbers = TRUE, max_display = 10) +
  scale_fill_gradient2(low = 'blue', high = 'red') +
  theme_shap() +
  labs(x = "Feature Importance (Mean absolute SHAP)", y = NULL)

# Save importance values
shap_mat <- as.matrix(shap_vis_rf_meta$S)
mean_abs_shap <- colMeans(abs(shap_mat))
importance_rf_meta <- tibble(
  feature = names(mean_abs_shap),
  importance = as.numeric(mean_abs_shap)
) %>%
  arrange(desc(importance))
write.table(importance_rf_meta, "E:\\SHAP_RF_ENSEMBLE.txt")
cat("\nEnsemble analysis completed.\n"
    