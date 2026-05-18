# ==================== Environment Setup ====================
rm(list = ls())
required_packages <- unique(c(
  "caret", "e1071", "randomForest", "xgboost", "kernlab", "nnet",
  "klaR", "MASS", "pROC", "naivebayes",
  "glmnet", "ggplot2", "shapviz", "kernelshap", "brnn", "lme4",
  "RSNNS", "Cubist", "deepnet", "caretEnsemble", "mgcv"
))
install.packages(setdiff(required_packages, rownames(installed.packages())))
lapply(required_packages, library, character.only = TRUE)
library(caret)
library(e1071)
library(xgboost)
library(randomForest)
library(pROC)
library(naivebayes)
library(glmnet)
library(ggplot2)
library(shapviz)
library(kernelshap)
library(kernlab)
library(brnn)
library(lme4)
library(RSNNS)
library(Cubist)
library(deepnet)
library(caretEnsemble)
library(mgcv)

# ==================== Data Loading ====================
# Read data from csv file (assuming first column is the target variable NNI, rest are features)
newdata <- read.csv("data.csv",header = TRUE,sep = ",")
target_name <- names(newdata)[1]  
n <- nrow(newdata)
nc <- ncol(newdata)

# Generate 5-fold cross-validation indices
set.seed(10)
samp <- sample(1:n, n)
div <- round(n / 5)
folds <- list()
for (j in 1:5) {
  if (j < 5) {
    folds[[j]] <- samp[(1 + div * (j - 1)):(div * j)]
  } else {
    folds[[j]] <- samp[(1 + div * (j - 1)):n]
  }
}

# ==================== Outer Cross-Validation ====================
# Data frame to store predictions from all models
all_predictions <- data.frame(Observed = numeric())

for (fold in 1:5) {
  cat("\n========== Starting Outer Fold", fold, "==========\n")
  
  # Split training and test sets
  test_idx <- folds[[fold]]
  train_idx <- setdiff(1:n, test_idx)
  
  trainset <- newdata[train_idx, ]
  testset <- newdata[test_idx, ]
  
  # Preprocessing: center and scale based on training set
  preProc <- preProcess(trainset[, -1], method = c("center", "scale"))
  train_x <- predict(preProc, trainset[, -1])  
  train_y <- trainset[, 1]                       
  test_x <- predict(preProc, testset[, -1])      
  test_y <- testset[, 1]
  
  # Control parameters for base models (5x10-fold CV)
  ctrl_base <- trainControl(
    method = "repeatedcv",
    number = 5,
    repeats = 10,
    savePredictions = "final",
    search = "grid"
  )
  
  # ==================== Define Tuning Grids for Base Models ====================
  # Random Forest
  rf_grid <- expand.grid(mtry = 1:(ncol(train_x)-1))
  
  # nnet
  nnet_grid <- expand.grid(
    size = 1:10,
    decay = c(0, 0.1, 0.01, 0.001, 0.0001, 5e-4)
  )
  
  # cubist
  cubist_grid <- expand.grid(
    committees = c(1, 10, 50, 100),
    neighbors = c(0, 1, 5, 9)
  )
  
  # mlp
  mlp_grid <- expand.grid(size = 1:10)
  
  
  # Build tuneList
  tune_lists <- list(
    rf        = caretModelSpec(method = "rf",        tuneGrid = rf_grid),
    xgbTree   = caretModelSpec(method = "xgbTree",   tuneLength = 100),
    svmRadial = caretModelSpec(method = "svmRadial", tuneLength = 10, prob.model = FALSE),
    nnet      = caretModelSpec(method = "nnet",      tuneGrid = nnet_grid),
    cubist    = caretModelSpec(method = "cubist",    tuneGrid = cubist_grid),
    mlp       = caretModelSpec(method = "mlp",       tuneGrid = mlp_grid),
    glmnet    = caretModelSpec(method = "glmnet",    tuneLength = 10),
    gaussprRadial = caretModelSpec(method = "gaussprRadial", tuneLength = 10),
    brnn      = caretModelSpec(method = "brnn",      tuneLength = 10),
    svmPoly   = caretModelSpec(method = "svmPoly",   tuneLength = 10)
  )
  
  # ==================== Train Base Models ====================
  cat("Training base models...\n")
  model_list <- caretList(
    x = train_x,
    y = train_y,
    trControl = ctrl_base,
    tuneList = tune_lists
  )
  
  # ==================== Train Meta-Model (Random Forest) ====================
  cat("Training meta-model (Random Forest)...\n")
  ctrl_meta <- trainControl(method = "cv", number = 5, savePredictions = "final")
  stack_model <- caretStack(
    model_list,
    method = "rf",
    metric = "RMSE",  
    trControl = ctrl_meta,
    tuneLength = 5 
  )
  
  # ==================== Predict on Test Set ====================
  cat("Predicting on test set for fold", fold, "...\n")
  
  # Predictions from each base model
  base_preds <- data.frame(Observed = test_y)
  for (model_name in names(model_list)) {
    base_preds[[model_name]] <- predict(model_list[[model_name]], newdata = test_x)
  }
  
  # Ensemble prediction
  ensemble_pred <- predict(stack_model, newdata = test_x)
  base_preds$Ensemble <- ensemble_pred$pred
  
  # Append to the overall predictions data frame
  all_predictions <- rbind(all_predictions, base_preds)
  
  cat("Fold", fold, "completed.\n")
}

# Remove the initial empty row (if any)
# all_predictions <- all_predictions[!is.na(all_predictions$Observed), ]

# ==================== Output Results ====================
write.table(all_predictions, "E:\\NNI_predictions_all_models.txt", row.names = FALSE)
