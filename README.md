# 🎬 Movie Review Sentiment Analysis Using Bag of Words

## 📌 Project Overview

This project implements a **Movie Review Sentiment Analysis System** using Natural Language Processing (NLP).

The system analyzes movie reviews and classifies them into:

- **Positive**
- **Negative**

The project uses the **Bag of Words (BoW)** technique for converting text into numerical features and **Multinomial Naive Bayes** for sentiment classification.

The complete NLP pipeline followed in this project is:

```text
Raw Movie Reviews
        ↓
Text Preprocessing
        ↓
Bag of Words (BoW)
        ↓
Numerical Feature Vectors
        ↓
Train/Test Split
        ↓
Multinomial Naive Bayes
        ↓
Sentiment Prediction
        ↓
Model Evaluation
```

---

## 🎯 Objective

The main objective of this project is to build an NLP-based sentiment classification system capable of identifying whether a movie review expresses a **Positive** or **Negative** sentiment.

The project demonstrates:

- Text preprocessing
- Tokenization
- Stopword removal
- Stemming
- Text exploration
- Word frequency analysis
- Word clouds
- Bag of Words
- CountVectorizer
- Multinomial Naive Bayes
- Model evaluation
- Prediction on new movie reviews
- Comparison of different BoW configurations

---

## 📂 Dataset

The project uses the **IMDB Movie Review Dataset**.

### Dataset Information

| Property | Value |
|---|---|
| Total Reviews | 50,000 |
| Positive Reviews | 25,000 |
| Negative Reviews | 25,000 |
| Number of Classes | 2 |
| Missing Values | 0 |
| Duplicate Records | 418 |

### Dataset Columns

| Column | Description |
|---|---|
| `review` | Movie review text |
| `sentiment` | Positive or Negative sentiment |

The dataset is balanced, with **50% positive reviews and 50% negative reviews**.

---

## 🛠️ Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- NLTK
- Scikit-learn
- WordCloud
- CountVectorizer
- Multinomial Naive Bayes

---

# 🔄 Project Tasks

## Task 1 – Load and Understand the Dataset

The IMDB movie review dataset was loaded and explored.

The following operations were performed:

- Imported required libraries
- Loaded the dataset
- Displayed the first 10 records
- Checked dataset dimensions
- Checked column names
- Checked missing values
- Checked duplicate records
- Analyzed sentiment distribution
- Identified unique sentiment classes

### Dataset Shape

```text
Rows    : 50,000
Columns : 2
```

### Sentiment Distribution

```text
Positive : 25,000
Negative : 25,000
```

---

## Task 2 – Text Preprocessing

The movie reviews were cleaned using an NLP preprocessing pipeline.

The following preprocessing operations were performed:

1. Converted text to lowercase
2. Removed HTML tags
3. Removed punctuation
4. Removed special characters
5. Removed numbers
6. Tokenized the text
7. Removed English stopwords
8. Applied Porter Stemming
9. Created the final `cleaned_review` column

### Example

**Original Review**

```text
The movie was AMAZING!!! I really loved it. <br /> It was 100% fantastic.
```

**After Preprocessing**

```text
movi amaz realli love fantast
```

### Text Reduction

```text
Words Before Preprocessing : 11,557,847
Words After Preprocessing  : 5,950,273
Text Size Reduction        : 48.52%
```

---

## Task 3 – Explore the Text Data

Word frequency analysis was performed on the cleaned movie reviews.

### Top Frequent Words

Some of the most frequently occurring words were:

| Word | Frequency |
|---|---:|
| movi | 100,972 |
| film | 93,958 |
| one | 53,821 |
| like | 44,081 |
| time | 30,706 |
| good | 29,342 |
| make | 28,672 |
| charact | 27,988 |
| see | 27,839 |
| get | 27,816 |

Positive and negative reviews were also analyzed separately.

Frequently occurring words in positive reviews included:

```text
film
movi
good
great
love
well
stori
```

Frequently occurring words in negative reviews included:

```text
movi
film
bad
dont
even
look
scene
```

Word clouds were generated separately for:

- Positive movie reviews
- Negative movie reviews

---

## Task 4 – Create Bag of Words

The **Bag of Words model** was created using Scikit-learn's `CountVectorizer`.

The dataset was divided using an **80/20 train-test split**.

```text
Training Reviews : 40,000
Testing Reviews  : 10,000
```

For the main model:

```python
CountVectorizer(max_features=5000)
```

was used.

### BoW Matrix Shapes

```text
Training BoW Matrix : (40000, 5000)
Testing BoW Matrix  : (10000, 5000)

Vocabulary Size     : 5000
```

The vectorizer was fitted only on the training reviews and then used to transform the testing reviews.

---

## Task 5 – Understanding Bag of Words Vectors

Three training reviews were selected to understand how Bag of Words represents text numerically.

For each review, the project identified:

- Words present in the review
- Frequency of each vocabulary word
- Vocabulary positions
- Non-zero features
- Corresponding BoW vector

Non-zero positions were identified using:

```python
np.where(X_train_np[0] != 0)
```

### Example

If a vocabulary contains:

```text
bad
boring
film
good
great
```

and the review contains:

```text
great film great
```

then its Bag of Words representation records:

```text
bad     → 0
boring  → 0
film    → 1
good    → 0
great   → 2
```

This demonstrates that Bag of Words represents a document using the frequency of vocabulary words.

---

## Task 6 – Train Multinomial Naive Bayes

A **Multinomial Naive Bayes** classifier was trained using the Bag of Words features.

The classification pipeline was:

```text
Cleaned Movie Reviews
        ↓
CountVectorizer
        ↓
Bag of Words Matrix
        ↓
Multinomial Naive Bayes
        ↓
Model Training
        ↓
Prediction
        ↓
Positive / Negative
```

### Training Information

```text
Training Samples : 40,000
Testing Samples  : 10,000
Vocabulary Size  : 5,000
```

The model successfully generated predictions for all 10,000 test reviews.

---

## Task 7 – Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

### Model Performance

| Metric | Score |
|---|---:|
| Accuracy | **84.38%** |
| Precision | **85.11%** |
| Recall | **83.34%** |
| F1-Score | **84.22%** |

### Prediction Summary

```text
Total Test Reviews    : 10,000
Correct Predictions   : 8,438
Incorrect Predictions : 1,562
```

### Confusion Matrix

```text
                  Predicted
                Negative  Positive

Actual Negative    4271      729
Actual Positive     833     4167
```

Therefore:

```text
True Negative  (TN) : 4271
False Positive (FP) : 729
False Negative (FN) : 833
True Positive  (TP) : 4167
```

### Interpretation

**True Positive (TP):**  
A positive movie review was correctly predicted as positive.

**True Negative (TN):**  
A negative movie review was correctly predicted as negative.

**False Positive (FP):**  
A negative movie review was incorrectly predicted as positive.

**False Negative (FN):**  
A positive movie review was incorrectly predicted as negative.

---

## Task 8 – Test With New Movie Reviews

The trained model was tested using **10 manually created movie reviews**.

Example positive review:

```text
This movie was fantastic and I loved every scene.
```

Prediction:

```text
Positive
```

Example negative review:

```text
The movie was extremely boring and disappointing.
```

Prediction:

```text
Negative
```

All new reviews were passed through the same pipeline:

```text
New Movie Review
        ↓
Text Preprocessing
        ↓
Same Trained CountVectorizer
        ↓
Bag of Words Vector
        ↓
Trained Multinomial Naive Bayes
        ↓
Sentiment Prediction
```

### Results

```text
Total New Reviews     : 10
Correct Predictions   : 10
Incorrect Predictions : 0
Accuracy              : 100%
```

> Note: The 100% result is only for the small set of 10 manually created example reviews and should not be interpreted as the general model accuracy.

---

# Task 9 – Comparison of Different BoW Configurations

Three different Bag of Words configurations were evaluated.

### Model 1 – Default CountVectorizer

```python
CountVectorizer()
```

### Model 2 – Limited Vocabulary

```python
CountVectorizer(max_features=5000)
```

### Model 3 – Remove Rare Words

```python
CountVectorizer(min_df=5)
```

### Comparison

| BoW Configuration | Vocabulary Size | Accuracy |
|---|---:|---:|
| **Default BoW** | **107,312** | **85.08%** |
| max_features=5000 | 5,000 | 84.38% |
| min_df=5 | 23,719 | 84.92% |

### Best Configuration

```text
Best Configuration : Default BoW
Vocabulary Size    : 107,312
Best Accuracy       : 85.08%
```

The **Default Bag of Words configuration performed best**.

This suggests that retaining the larger vocabulary preserved some useful sentiment-related words that were removed when vocabulary restrictions were applied.

However, the `min_df=5` model achieved a very similar accuracy of **84.92%** while using a much smaller vocabulary of **23,719 features**, demonstrating a useful trade-off between model size and predictive performance.

---

# 📊 Final Results

| Component | Result |
|---|---|
| Dataset | IMDB Movie Reviews |
| Total Reviews | 50,000 |
| Training Reviews | 40,000 |
| Testing Reviews | 10,000 |
| Main BoW Vocabulary | 5,000 |
| Classifier | Multinomial Naive Bayes |
| Main Model Accuracy | 84.38% |
| Main Model Precision | 85.11% |
| Main Model Recall | 83.34% |
| Main Model F1-Score | 84.22% |
| Best BoW Configuration | Default BoW |
| Best BoW Accuracy | **85.08%** |
| New Manual Reviews Correct | 10/10 |

---

# 🧠 Key Learnings

This project demonstrates how raw textual data can be converted into numerical features and used for machine learning classification.

Important concepts learned include:

- Natural Language Processing
- Text preprocessing
- Tokenization
- Stopword removal
- Stemming
- Word frequency analysis
- Bag of Words
- CountVectorizer
- Sparse matrices
- Naive Bayes classification
- Sentiment analysis
- Model evaluation
- Confusion matrix
- Vocabulary optimization

---

# ⚠️ Limitations

Bag of Words is simple and effective, but it has several limitations:

- It does not understand word order.
- It does not understand the context of sentences.
- It may struggle with sarcasm.
- It may struggle with negation.
- Large vocabularies can increase memory requirements.
- Rare words may introduce unnecessary features.

More advanced techniques such as **TF-IDF, Word2Vec, LSTM, BERT, and transformer-based models** can be explored in future work.

---

# 🚀 Future Improvements

The project can be extended by:

- Using TF-IDF instead of basic word counts
- Using bigrams and trigrams
- Performing hyperparameter tuning
- Comparing Naive Bayes with Logistic Regression and SVM
- Using Word2Vec or GloVe embeddings
- Using LSTM/BiLSTM networks
- Using transformer models such as BERT
- Deploying the model using Streamlit

---

# 📁 Project Structure

```text
Movie-Review-Sentiment-Analysis-using-Bag-of-Words/
│
├── Movie_Review_Sentiment_Analysis_BoW.ipynb
└── README.md
```

The IMDB dataset is downloaded automatically by the notebook, so a large dataset file does not need to be stored in the repository.

---

# ▶️ How to Run

1. Open the notebook in **Google Colab**.
2. Run the cells sequentially from Task 1 to Task 9.
3. The IMDB movie review dataset will be downloaded automatically.
4. Run the preprocessing steps.
5. Generate Bag of Words features.
6. Train the Multinomial Naive Bayes classifier.
7. Evaluate the model.
8. Test new movie reviews.
9. Compare different BoW configurations.

---

# 📌 Conclusion

The Movie Review Sentiment Analysis project successfully demonstrates a complete NLP and machine learning pipeline using **Bag of Words and Multinomial Naive Bayes**.

The main 5,000-feature BoW model achieved an accuracy of **84.38%**, while comparison of different Bag of Words configurations showed that the **Default CountVectorizer achieved the highest accuracy of 85.08%**.

The results demonstrate that Bag of Words combined with Multinomial Naive Bayes provides a simple, fast, and effective baseline approach for movie review sentiment classification.

