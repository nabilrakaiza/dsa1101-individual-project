##### DSA1101 Statistical Report - R Code Script #####
### Nabil Rakaiza Abror - A0305715J
# ----------------------------------------------------- #
set.seed(1101) # Set seed for reproducibility

#### 1. Import and clean data + library -----------
### Import important libraries
library(class)
library(rpart)
library(rpart.plot)
library(ROCR)

### Reading data
heart.data = read.csv("dataset/heart-disease-dsa.csv")
heart.data$blood.disorder[heart.data$blood.disorder == 0] = 2

### Changing data values
heart.data$sex = as.factor(ifelse(heart.data$sex == 1, "Male", "Female"))
heart.data$chest.pain = as.factor(ifelse(heart.data$chest.pain == 0, "Typical angina", 
                                   ifelse(heart.data$chest.pain == 1, "Atypical angina",
                                          ifelse(heart.data$chest.pain == 2, "Non-anginal pain", "Asymptomatic"))))
heart.data$fbs = as.factor(ifelse(heart.data$fbs == 1, TRUE, FALSE))
heart.data$rest.ecg = as.factor(ifelse(heart.data$rest.ecg == 0, "Normal", 
                                 ifelse(heart.data$rest.ecg == 1, "ST-T wave abnormality", 
                                        "Possible/definite LVH")))
heart.data$angina = as.factor(ifelse(heart.data$angina == 1, "Yes", "No"))
heart.data$blood.disorder = as.factor(ifelse(heart.data$blood.disorder == 1, "Normal", 
                                       ifelse(heart.data$blood.disorder == 2, "Fixed defect", "Reversible defect")))

### Declaring categorical and numerical variables
cat = c("sex", "chest.pain", "rest.ecg", "fbs", "angina", "blood.disorder", "disease")
num = c("age", "bp", "chol", "heart.rate", "st.depression", "vessels")
heart.data[, cat] = lapply(heart.data[, cat], as.factor)

### Finding proportion of categorical features
par(mfrow = c(2, 3))
for (var in cat[1:6]){ # Loop for each categorical features, except disease
  freq_table = table(heart.data[, var])
  pie(freq_table, main = paste("Proportion of", var), 
      col = c("blue", "orange", "pink", "darkgreen"), 
      labels = paste(names(freq_table), 
                     round(100 * freq_table / sum(freq_table), 1), "%"))
}
par(mfrow = c(1, 1))

### Finding distribution of numerical features
par(mfrow = c(2, 3))
for (var in num) { # Loop for each numerical feature 
  hist(heart.data[, var],
       main = paste("Distribution of", var),
       xlab = var,
       ylab = "Frequency", 
       col = "skyblue")
}
par(mfrow = c(1, 1))

#### 2. Explotarory Data Analysis -----------
### Response variable analysis
freq_table = table(heart.data$disease)
pie(freq_table, main = paste("Proportion of Heart Disease"), 
    col = c("blue", "orange", "pink", "darkgreen"), 
    labels = paste(names(freq_table), "-",
                   round(100 * freq_table / sum(freq_table), 1), "%"))

### Boxplots for numerical features
par(mfrow = c(2, 3)) # Set plot area
for (var in num) { # Loop for each numerical feature 
  boxplot(heart.data[[var]] ~ heart.data$disease, 
          main = paste(var, "vs Disease Status"), 
          xlab = "Disease Status", 
          ylab = var, 
          col = c("lightblue", "lightgreen"), 
          border = "black")
}
par(mfrow = c(1, 1)) # reset plot area

### Barplots for categorical features
par(mfrow = c(2, 3)) # Set plot area
for (var in cat[-length(cat)]) { # Loop for each categorical features
  # Create contingency table for marginal probability of disease status
  cont.table = prop.table(table(heart.data[[var]], heart.data$disease), margin = 1)
  prop = cont.table[, "yes"]
  # Plot bar chart of proportion of disease for each category
  colors = c("blue", "green", "red", "salmon")
  barplot(prop,
          main = paste("Prop of Disease by", var),
          xlab = var, ylab = "Proportion with Disease",
          ylim = c(0, 1), col = colors[1:length(prop)]
  )
}
par(mfrow = c(1, 1)) # reset plot area

### Dropping some input features
heart.data = heart.data[, -which(names(heart.data) == "fbs")]
cat = c("sex", "chest.pain", "rest.ecg", "angina", "blood.disorder", "disease")

#### 3. Modelling (finding best parameter for KNN (k) and DT (minsplit)) -----------
### 5 fold cross validation
n_folds = 5
fold_id = sample(rep(1:n_folds, length.out = nrow(heart.data)))

### Finding the best KNN model by searching best k
knn.data = heart.data[, c(num, "angina", "sex", "disease")]

## Dealing with binary cat features
knn.data$angina = ifelse(heart.data$angina == "Yes", 1, 0)
knn.data$sex = ifelse(heart.data$sex == "Male", 1, 0)

## Scaling input features
knn.data[, c(num, "angina", "sex")] = as.data.frame(lapply(knn.data[, c(num, "angina", "sex")], scale))

## initialize k values and tpr accumulation
k_values = c(1:20)
knn.tpr_sum = numeric(length(k_values))

## Loop through each fold and evaluate all K values within each fold
for (i in 1:n_folds) {
  # Get the test indices for the current fold and split data
  test.index = which(fold_id == i) 
  train.data = knn.data[-test.index, ]
  test.data = knn.data[test.index, ]
  
  # Loop through each K value for KNN
  for (j in seq_along(k_values)) {
    # Make predictions using KNN
    pred.y = knn(train.data[, num],
                 test.data[, num],
                 train.data$disease,
                 k = k_values[j])
    
    # Evaluate predictions & accumulate TPR
    test.y = test.data$disease
    matrix = table(test.y, pred.y)
    tpr = matrix[2, 2] / (matrix[2, 2] + matrix[2, 1])
    knn.tpr_sum[j] = knn.tpr_sum[j] + tpr
  }
}

## Calculate mean TPR for each K value and compile into dataframe
knn.tpr_mean = knn.tpr_sum / n_folds  
knn.metrics = data.frame(K = k_values, TPR = knn.tpr_mean)

## Get the optimal K value with maximum TPR
knn.metrics[order(knn.metrics$TPR, decreasing = TRUE), ]
topk.index = which.max(knn.metrics$TPR)
topk_value = knn.metrics$K[topk.index]
topk_tpr = knn.metrics$TPR[topk.index]

## Plot TPR against K value
plot(knn.metrics$K, knn.metrics$TPR, type = "l", col = "blue",
     main = "KNN Hyperparameter Tuning",
     xlab = "Number of Neighbors (K)", 
     ylab = "True Positive Rate (TPR)")
abline(v = topk_value, col = "red", lty = 2)
points(topk_value, topk_tpr, col = "red", pch = 19)
text(topk_value, topk_tpr, labels = paste("K =", topk_value), pos = 4, col = "red")

### Finding the best Decision Tree model by searching best minsplit
minsplit_values = 2:30
dt.tpr_sum = numeric(length(minsplit_values))

## Loop through each fold and evaluate all minsplit values within each fold
for (i in 1:n_folds) {
  # Get the test indices for the current fold and split data
  test.index = which(fold_id == i) 
  train.data = heart.data[-test.index, ]
  test.data = heart.data[test.index, ]
  
  # Loop through each minsplit value
  for (j in seq_along(minsplit_values)) {
    
    # Form Decision Tree for the current minsplit value
    dt = rpart(disease ~ ., data = train.data,
               method = "class",
               control = rpart.control(minsplit = minsplit_values[j]),
               parms = list(split = 'information'))
    
    # Make predictions using DT
    pred = predict(dt, newdata = test.data, type = "class")
    
    # Evaluate predictions & accumulate TPR
    matrix = table(test.data$disease, pred)
    tpr = matrix[2, 2] / (matrix[2, 2] + matrix[2, 1])
    dt.tpr_sum[j] = dt.tpr_sum[j] + tpr
  }
}

## Calculate mean TPR for each minsplit value and compile into dataframe
dt.tpr_mean = dt.tpr_sum / n_folds
dt.metrics = data.frame(minsplit = minsplit_values, TPR = dt.tpr_mean)

## Get the optimal minsplit value with maximum TPR
dt.metrics[order(dt.metrics$TPR, decreasing = TRUE), ]
topminsplit.index = which.max(dt.metrics$TPR)
topminsplit_value = dt.metrics$minsplit[topminsplit.index]
topminsplit_tpr = dt.metrics$TPR[topminsplit.index]

## Plot TPR against minsplit value
plot(dt.metrics$minsplit, dt.metrics$TPR, type = "l", col = "blue",
     main = "Decision Tree Hyperparameter Tuning",
     xlab = "Minsplit", 
     ylab = "True Positive Rate (TPR)")
abline(v = topminsplit_value, col = "red", lty = 2)
points(topminsplit_value, topminsplit_tpr, col = "red", pch = 19)  
text(topminsplit_value, topminsplit_tpr, labels = paste("minsplit =", topminsplit_value), pos = 2, col = "red")

#### 4. Model evaluation ----------- 
### Fitting best KNN model (k = 8)
knn.pred = knn(knn.data[, c(num, "angina", "sex")], 
               knn.data[, c(num, "angina", "sex")], 
               knn.data$disease, 
               k = 8, prob = TRUE)

### Evaluating TPR, FPR & Precision
knn.matrix = table(knn.data$disease, knn.pred)
knn.acc = (knn.matrix[1, 1] + knn.matrix[2, 2]) / sum(knn.matrix)
knn.tpr = knn.matrix[2, 2] / (knn.matrix[2, 2] + knn.matrix[2, 1])
knn.fpr = knn.matrix[1, 2] / (knn.matrix[1, 2] + knn.matrix[1, 1])
knn.fnr = knn.matrix[2, 1] / (knn.matrix[2, 2] + knn.matrix[2, 1])
knn.prec = knn.matrix[2, 2] / (knn.matrix[2, 2] + knn.matrix[1, 2])


### Evaluating Area Under Receiver Operating Curve
knn.prob_major = attr(knn.pred, "prob")
knn.prob = ifelse(knn.pred == "yes", knn.prob_major, 1 - knn.prob_major) 
knn.rocr = prediction(knn.prob, knn.data$disease)
knn.perf = performance(knn.rocr, "tpr", "fpr")
knn.auc = performance(knn.rocr, "auc")@y.values[[1]]

### Fitting best DT model (minsplit = 20)
dt = rpart(disease ~ ., data = heart.data,
           method = "class",
           control = rpart.control(minsplit = 20),
           parms = list(split = 'information'))

### Visualizing DT model
rpart.plot(dt, type = 4, extra = 2)

### Evaluating Accuracy, TPR, FPR, FNR & Precision
dt.class = predict(dt, newdata = heart.data, type = "class")
dt.matrix = table(heart.data$disease, dt.class)
dt.acc = (dt.matrix[1, 1] + dt.matrix[2, 2]) / sum(dt.matrix)
dt.tpr = dt.matrix[2, 2] / (dt.matrix[2, 2] + dt.matrix[2, 1])
dt.fpr = dt.matrix[1, 2] / (dt.matrix[1, 2] + dt.matrix[1, 1])
dt.fnr = dt.matrix[2, 1] / (dt.matrix[2, 2] + dt.matrix[2, 1])
dt.prec = dt.matrix[2, 2] / (dt.matrix[2, 2] + dt.matrix[1, 2])

### Evaluating Area Under Receiver Operating Curve
dt.pred = predict(dt, newdata = heart.data, type = "prob")
dt.prob = dt.pred[, "yes"]
dt.rocr = prediction(dt.prob, heart.data$disease)
dt.perf = performance(dt.rocr, "tpr", "fpr")
dt.auc = performance(dt.rocr, "auc")@y.values[[1]]

### Fitting Logistic Regression model
lr = glm(disease ~ sex + chest.pain + rest.ecg + heart.rate + angina + st.depression + vessels + blood.disorder, data = heart.data, family = binomial)

### Summary of Logistic Regression model
summary(lr)

### Evaluating TPR, FPR & Precision
lr.prob = predict(lr, newdata = heart.data, type = "response")
lr.class = ifelse(lr.prob >= 0.5, "yes", "no")
lr.matrix = table(heart.data$disease, lr.class)
lr.acc = (lr.matrix[1, 1] + lr.matrix[2, 2]) / sum(lr.matrix)
lr.tpr = lr.matrix[2, 2] / (lr.matrix[2, 2] + lr.matrix[2, 1])
lr.fpr = lr.matrix[1, 2] / (lr.matrix[1, 2] + lr.matrix[1, 1])
lr.fnr = lr.matrix[2, 1] / (lr.matrix[2, 2] + lr.matrix[2, 1])
lr.prec = lr.matrix[2, 2] / (lr.matrix[2, 2] + lr.matrix[1, 2])

### Evaluating Area Under Receiver Operating Curve
lr.rocr = prediction(lr.prob, heart.data$disease)
lr.perf = performance(lr.rocr, "tpr", "fpr")
lr.auc = performance(lr.rocr, "auc")@y.values[[1]]

#### 5. Results -----------
### Plotting ROC Curves
plot(knn.perf, col = "red",
     main = "ROC Curves for Models",
     xlab = "False Positive Rate (FPR)",
     ylab = "True Positive Rate (TPR)")
plot(dt.perf, col = "green", add = TRUE)
plot(lr.perf, col = "blue", add = TRUE)
abline(0, 1, lty = 2, col = "black")

### Adding legend with AUC values
legend("bottomright", 
       legend = c(paste0("KNN (AUC = ", round(knn.auc, 3), ")"),
                  paste0("Decision Tree (AUC = ", round(dt.auc, 3), ")"),
                  paste0("Logistic Regression (AUC = ", round(lr.auc, 3), ")")),
       col = c("red", "green", "blue"), lwd = 1)

### Create a data frame to display results
results = data.frame(
  Model = c("K Nearest Neighbours", "Decision Tree", "Logistic Regression"),
  Accuracy = c(knn.acc, dt.acc, lr.acc),
  TPR = c(knn.tpr, dt.tpr, lr.tpr),
  FPR = c(knn.fpr, dt.fpr, lr.fpr),
  FNR = c(knn.fnr, dt.fnr, lr.fnr),
  Precision = c(knn.prec, dt.prec, lr.prec),
  AUC = c(knn.auc, dt.auc, lr.auc)
)
print(results)


