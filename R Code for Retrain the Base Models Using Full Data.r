# ==================== Model Training (Using Full Data) ====================
newdata <- read.csv("data.csv",header = TRUE,sep = ",")
target_name <- names(newdata)[1]  
n <- nrow(newdata)
nc <- ncol(newdata)

cat("\n========== Training Model with Full Data ==========\n")

# Standardize all data (based on the entire training set)
preProc_full <- preProcess(newdata[, -1], method = c("center", "scale"))
full_x <- predict(preProc_full, newdata[, -1])
full_y <- newdata[, 1]

# Set the same tuning parameters for base models as before
ctrl_full <- trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = 10,
  savePredictions = "final",
  search = "grid"
)

# Define the same tuning grids (ensure consistency with previous)
rf_grid <- expand.grid(mtry = 1:ncol(full_x))
nnet_grid <- expand.grid(size = 1:10, decay = c(0, 0.1, 0.01, 0.001, 0.0001, 5e-4))
cubist_grid <- expand.grid(committees = c(1, 10, 50, 100), neighbors = c(0, 1, 5, 9))
mlp_grid <- expand.grid(size = 1:10)

tune_lists_full <- list(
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

# Train final base models
final_model_list <- caretList(
  x = full_x,
  y = full_y,
  trControl = ctrl_full,
  tuneList = tune_lists_full
)

# Output optimal parameters for each base model
cat("\nOptimal parameters for each base model in the final model:\n")
for (model_name in names(final_model_list)) {
  best <- final_model_list[[model_name]]$bestTune
  if (!is.null(best)) {
    cat(model_name, ":\n")
    print(best)
  } else {
    cat(model_name, ": No explicit optimal parameters\n")
  }
}
