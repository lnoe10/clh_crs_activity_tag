library(tidyverse)
setwd("C:/Users/loren/Documents/R work")

# Clean CSA structure (CSA 2.0 from here https://unstats.un.org/unsd/classifications/CSA2)
csa_structure <- readxl::read_excel("Input Data/CSA2_Structure.xlsx") |>
  janitor::clean_names() |>
  mutate(csa_domain_title = case_when(
    str_detect(code, "Domain") ~ title,
    TRUE ~ NA_character_
  ),
  csa_domain = as.numeric(str_extract(code, "^[0-9]")),
  code = as.numeric(code)) |>
  fill(csa_domain_title) |>
  filter(!is.na(csa_domain)) |>
  select(csa_domain, csa_domain_title, csa_code = code, csa_code_title = title)

csa_collapse <- csa_structure |>
  distinct(csa_domain, csa_domain_title)

# Import final file of activity tags 
# This reflects an exercise from summer 2023 which maps project titles and other descriptors to CSA 2.0
csa_tags <- readxl::read_excel("Input Data/PRESS_final_classifications_activity tag.xlsx") |>
  janitor::clean_names() |>
  select(gender_final, collaborators, reportedyear, usd_disbursement_defl, program_name, 
         objectives, recipient_code, reporter_name, reporter_type, crsvar_shortdescription, 
         crsvar_purposecode, crsvar_purposename, crsvar_sectorname, crsvar_channelname, 
         crsvar_keywords, gender_primary_final, final_classification)

#Domain count
csa_tag_separate <- csa_tags |> 
  mutate(final_classification = str_squish(final_classification),
         final_classification = str_replace_all(final_classification, " ", "")) |>
  separate_longer_delim(final_classification, delim = ",") |>
  mutate(csa_domain = as.numeric(str_extract(final_classification, "^[0-9]")),
         final_classification = as.numeric(final_classification)) 
csa_tag_separate |>
  count(csa_domain)
csa_tag_separate |>
  count(csa_domain, final_classification) |> 
  print(n = Inf)

# Multi-label CSPA 2.0 Classification for Gender Statistics Projects
# Using tidymodels framework

library(tidymodels)
library(tidytext)
library(textrecipes)
library(themis)
library(xgboost)
library(foreach)
library(stopwords)
library(doParallel)

# =====================================
# 1. DATA PREPARATION
# =====================================

# Get list (vector) of all unique categories
all_categories <- csa_tags |> 
  mutate(final_classification = str_squish(final_classification),
         final_classification = str_replace_all(final_classification, " ", "")) |>
  separate_longer_delim(final_classification, delim = ",") |>
  distinct(final_classification) |>
  pull(final_classification) |>
  sort()

# Create binary columns for each category
for (cat in all_categories) {
  col_name <- paste0("cat_", cat)
  csa_tags[[col_name]] <- as.integer(str_detect(csa_tags$final_classification, 
                                          fixed(as.character(cat))))
}

# Filter to well-represented categories (>= 20 examples)
cat_counts <- csa_tags |>
  select(starts_with("cat_")) |>
  summarize(across(everything(), ~sum(.x, na.rm = TRUE))) |>
  pivot_longer(everything(), names_to = "category", values_to = "count")

viable_categories <- cat_counts |>
  filter(count >= 20) |>
  pull(category)

# =====================================
# 2. TRAIN-TEST SPLIT
# =====================================

set.seed(123)

# Create a combined label for stratification
# Use the most common categories for stratification
df_temp <- csa_tags |>
  rowwise() |>
  mutate(stratify_label = paste(
    c_across(all_of(viable_categories[1:min(3, length(viable_categories))])),
    collapse = "_"
  )) |>
  filter(stratify_label != "NA_NA_NA")

# Create split
split <- initial_split(df_temp, prop = 0.8, strata = stratify_label)

splits <- list(
  train = training(split),
  test = testing(split),
  split = split
)

# Compare category distributions between train and test
train_dist <- colSums(splits$train[viable_categories]) / nrow(splits$train)
test_dist <- colSums(splits$test[viable_categories]) / nrow(splits$test)

# Should be very similar
cbind(train = train_dist, test = test_dist) |>
  as_tibble(rownames = "cat_name") |> 
  mutate(diff_pct = (train - test)/train) |> 
  print(n = Inf)

# =====================================
# 3. FEATURE ENGINEERING RECIPE
# =====================================

text_cols <- c("program_name", "objectives", "crsvar_shortdescription", "crsvar_purposename")

train_data <- splits$train |>
  mutate(combined_text = paste(!!!syms(text_cols), sep = ""))

# Create recipe
rec <- recipe(train_data) |>
  update_role(everything(), new_role = "predictor") |>
  update_role(all_of(viable_categories), new_role = "outcome") |>
  update_role(combined_text, new_role = "predictor") |>
  
  # Text processing
  step_tokenize(combined_text) |>
  step_stopwords(combined_text) |>
  step_tokenfilter(combined_text, max_tokens = 2000) |>
  step_tfidf(combined_text) |>
  
  # Remove zero variance
  step_zv(all_predictors())



# =====================================
#### 4. BINARY RELEVANCE APPROACH ####
# =====================================

# Train individual model for each category
train_binary_model <- function(train_data, target_col, recipe_obj) {
  
  # Calculate class weight
  pos_count <- sum(train_data[[target_col]])
  neg_count <- nrow(train_data) - pos_count
  scale_pos_weight <- neg_count / max(pos_count, 1)
  
  cat(paste("\nTraining model for", target_col, "\n"))
  cat(paste("Positive examples:", pos_count, "\n"))
  cat(paste("Scale pos weight:", round(scale_pos_weight, 2), "\n"))
  
  # XGBoost model specification with class weights
  xgb_spec <- boost_tree(
    trees = 100,
    tree_depth = 6,
    min_n = 5,
    loss_reduction = 0,
    sample_size = 0.8,
    mtry = 0.8,
    learn_rate = 0.1
  ) %>%
    set_engine("xgboost", 
               scale_pos_weight = scale_pos_weight,
               objective = "binary:logistic") %>%
    set_mode("classification")
  
  # Create workflow
  wf <- workflow() %>%
    add_recipe(recipe_obj) %>%
    add_model(xgb_spec) # %>%
#    add_formula(as.formula(paste(target_col, "~ .")))
  
  # Train model
  model_fit <- fit(wf, data = train_data)
  
  return(model_fit)
}

# Train all binary models
train_all_models <- function(train_data, target_cols, recipe_obj, parallel = TRUE) {
  
  if (parallel) {
    # Setup parallel processing
    n_cores <- detectCores() - 1
    cl <- makeCluster(n_cores)
    registerDoParallel(cl)
    
    models <- foreach(target = target_cols, 
                      .packages = c("tidymodels", "xgboost")) %dopar% {
                        train_binary_model(train_data, target, recipe_obj)
                      }
    
    stopCluster(cl)
  } else {
    models <- map(target_cols, ~train_binary_model(train_data, .x, recipe_obj))
  }
  
  names(models) <- target_cols
  return(models)
}

models <- train_all_models(
  train_data, 
  target_cols = viable_categories, 
  recipe_obj = rec, 
  parallel = FALSE
)

# =====================================
# 5. PREDICTION
# =====================================

predict_multilabel <- function(models, new_data, target_cols, 
                               thresholds = NULL) {
  
  # If no thresholds provided, use 0.5 for all
  if (is.null(thresholds)) {
    thresholds <- rep(0.5, length(target_cols))
    names(thresholds) <- target_cols
  }
  
  predictions <- map2_dfc(models, target_cols, function(model, target) {
    pred_probs <- predict(model, new_data, type = "prob")$.pred_1
    pred_binary <- as.integer(pred_probs >= thresholds[target])
    tibble(!!target := pred_binary)
  })
  
  # Also return probabilities
  probabilities <- map2_dfc(models, target_cols, function(model, target) {
    pred_probs <- predict(model, new_data, type = "prob")$.pred_1
    tibble(!!paste0(target, "_prob") := pred_probs)
  })
  
  return(list(
    predictions = predictions,
    probabilities = probabilities
  ))
}

# =====================================
# 6. EVALUATION METRICS
# =====================================

evaluate_multilabel <- function(true_labels, predictions, target_cols) {
  
  results <- map_dfr(target_cols, function(col) {
    true <- true_labels[[col]]
    pred <- predictions[[col]]
    
    # Confusion matrix elements
    tp <- sum(true == 1 & pred == 1)
    fp <- sum(true == 0 & pred == 1)
    fn <- sum(true == 1 & pred == 0)
    tn <- sum(true == 0 & pred == 0)
    
    # Calculate metrics
    precision <- ifelse(tp + fp > 0, tp / (tp + fp), 0)
    recall <- ifelse(tp + fn > 0, tp / (tp + fn), 0)
    f1 <- ifelse(precision + recall > 0, 
                 2 * (precision * recall) / (precision + recall), 0)
    
    tibble(
      category = col,
      n_positive = sum(true == 1),
      true_positives = tp,
      false_positives = fp,
      false_negatives = fn,
      precision = precision,
      recall = recall,
      f1_score = f1
    )
  })
  
  # Calculate macro and micro averages
  macro_precision <- mean(results$precision)
  macro_recall <- mean(results$recall)
  macro_f1 <- mean(results$f1_score)
  
  micro_precision <- sum(results$true_positives) / 
    sum(results$true_positives + results$false_positives)
  micro_recall <- sum(results$true_positives) / 
    sum(results$true_positives + results$false_negatives)
  micro_f1 <- 2 * (micro_precision * micro_recall) / 
    (micro_precision + micro_recall)
  
  # Hamming loss
  hamming <- sum(true_labels[target_cols] != predictions[target_cols]) / 
    (nrow(true_labels) * length(target_cols))
  
  list(
    per_category = results,
    macro = tibble(precision = macro_precision, 
                   recall = macro_recall, 
                   f1 = macro_f1),
    micro = tibble(precision = micro_precision, 
                   recall = micro_recall, 
                   f1 = micro_f1),
    hamming_loss = hamming
  )
}

# =====================================
# 7. THRESHOLD TUNING
# =====================================

tune_thresholds <- function(models, validation_data, target_cols, 
                            thresholds_to_try = seq(0.1, 0.9, 0.1)) {
  
  best_thresholds <- map_dbl(target_cols, function(col) {
    model <- models[[col]]
    true_labels <- validation_data[[col]]
    pred_probs <- predict(model, validation_data, type = "prob")$.pred_1
    
    # Try different thresholds
    threshold_results <- map_dfr(thresholds_to_try, function(thresh) {
      pred_binary <- as.integer(pred_probs >= thresh)
      
      tp <- sum(true_labels == 1 & pred_binary == 1)
      fp <- sum(true_labels == 0 & pred_binary == 1)
      fn <- sum(true_labels == 1 & pred_binary == 0)
      
      precision <- ifelse(tp + fp > 0, tp / (tp + fp), 0)
      recall <- ifelse(tp + fn > 0, tp / (tp + fn), 0)
      f1 <- ifelse(precision + recall > 0, 
                   2 * (precision * recall) / (precision + recall), 0)
      
      tibble(threshold = thresh, f1 = f1)
    })
    
    # Return threshold with best F1
    threshold_results %>%
      slice_max(f1, n = 1) %>%
      pull(threshold) %>%
      first()
  })
  
  names(best_thresholds) <- target_cols
  return(best_thresholds)
}

# =====================================
# 8. COMPLETE PIPELINE
# =====================================

run_multilabel_pipeline <- function(df, 
                                    text_cols = c("project_name", "project_description"),
                                    categorical_cols = c("sector_id"),
                                    category_col = "category_labels",
                                    min_examples = 20,
                                    test_prop = 0.2,
                                    tune_thresholds_flag = TRUE) {
  
  cat("=== MULTI-LABEL CSPA CLASSIFICATION PIPELINE ===\n\n")
  
  # 1. Prepare data
  cat("Step 1: Preparing multi-label data...\n")
  prepared <- prepare_multilabel_data(df, category_col)
  df_prepared <- prepared$data
  
  # 2. Filter to viable categories
  cat("\nStep 2: Filtering to well-represented categories...\n")
  viable_cats <- filter_categories(df_prepared, min_examples = min_examples)
  
  # 3. Split data
  cat("\nStep 3: Creating train-test split...\n")
  splits <- create_multilabel_split(df_prepared, viable_cats, 
                                    prop = 1 - test_prop)
  
  cat(paste("Training samples:", nrow(splits$train), "\n"))
  cat(paste("Testing samples:", nrow(splits$test), "\n"))
  
  # 4. Create recipe
  cat("\nStep 4: Creating feature engineering recipe...\n")
  recipe_obj <- create_feature_recipe(splits$train, text_cols, 
                                      categorical_cols, viable_cats)
  
  # 5. Train models
  cat("\nStep 5: Training binary relevance models...\n")
  cat("This may take a while...\n")
  models <- train_all_models(splits$train, viable_cats, recipe_obj, 
                             parallel = TRUE)
  
  # 6. Tune thresholds (optional)
  thresholds <- NULL
  if (tune_thresholds_flag) {
    cat("\nStep 6: Tuning prediction thresholds...\n")
    # Use a validation split from training data
    val_split <- initial_split(splits$train, prop = 0.8)
    val_data <- testing(val_split)
    thresholds <- tune_thresholds(models, val_data, viable_cats)
    cat("Optimized thresholds:\n")
    print(thresholds)
  }
  
  # 7. Make predictions on test set
  cat("\nStep 7: Making predictions on test set...\n")
  predictions <- predict_multilabel(models, splits$test, viable_cats, 
                                    thresholds)
  
  # 8. Evaluate
  cat("\nStep 8: Evaluating performance...\n")
  evaluation <- evaluate_multilabel(
    splits$test[viable_cats], 
    predictions$predictions, 
    viable_cats
  )
  
  cat("\n=== RESULTS ===\n")
  cat("\nMacro-averaged metrics (equal weight per category):\n")
  print(evaluation$macro)
  cat("\nMicro-averaged metrics (weighted by frequency):\n")
  print(evaluation$micro)
  cat(paste("\nHamming Loss:", round(evaluation$hamming_loss, 4), "\n"))
  
  cat("\nPer-category performance:\n")
  print(evaluation$per_category %>% arrange(desc(f1_score)))
  
  # Return everything
  return(list(
    models = models,
    recipe = recipe_obj,
    target_cols = viable_cats,
    thresholds = thresholds,
    splits = splits,
    predictions = predictions,
    evaluation = evaluation
  ))
}

# =====================================
# 9. APPLY TO NEW DATA
# =====================================

apply_to_new_data <- function(pipeline_results, new_data) {
  
  cat("Applying trained models to new data...\n")
  cat(paste("Number of new projects:", nrow(new_data), "\n"))
  
  predictions <- predict_multilabel(
    pipeline_results$models,
    new_data,
    pipeline_results$target_cols,
    pipeline_results$thresholds
  )
  
  # Combine predictions with original data
  results <- bind_cols(
    new_data,
    predictions$predictions,
    predictions$probabilities
  )
  
  cat("Predictions complete!\n")
  return(results)
}

# =====================================
# 10. USAGE EXAMPLE
# =====================================

# Load your data
# df <- read_csv("gender_statistics_projects.csv")

# Ensure you have columns:
# - project_name (text)
# - project_description (text)
# - sector_id (categorical)
# - category_labels (semicolon-separated string like "105;60403")

# Run the complete pipeline
# results <- run_multilabel_pipeline(
#   df,
#   text_cols = c("project_name", "project_description"),
#   categorical_cols = c("sector_id"),
#   category_col = "category_labels",
#   min_examples = 20,
#   test_prop = 0.2,
#   tune_thresholds_flag = TRUE
# )

# Apply to new data
# new_projects <- read_csv("new_gender_projects.csv")
# predictions <- apply_to_new_data(results, new_projects)

# Save models for later use
# saveRDS(results, "cspa_multilabel_model.rds")

# Load models later
# results <- readRDS("cspa_multilabel_model.rds")

