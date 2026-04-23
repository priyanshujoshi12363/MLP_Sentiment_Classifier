# 🧠 MLP Sentiment Classifier

A simple yet powerful **Sentiment Analysis model** built using a **Multi-Layer Perceptron (MLP)**.
This project demonstrates how neural networks learn text patterns and highlights the **limitations of basic architectures in natural language understanding**.

---

## 🚀 Project Overview

This model classifies text into:

* ✅ **Positive**
* ❌ **Negative**

It uses a **Bag-of-Words / TF-IDF approach** to convert text into numerical vectors, followed by an **MLP neural network** for classification.

---

## 📂 Project Structure

MLP_Sentiment_Classifier/
│
├── data/
│   └── data.csv
│
├── main/
│   ├── continue.py
│   ├── model.py
│   ├── test.py
│   └── train.py
│
├── model.pth
├── vectorizer.pkl
├── .gitignore
└── README.md

---

## 🧠 Model Architecture

```
Input (Vocabulary Size)
        ↓
Linear Layer (128 neurons)
        ↓
ReLU
        ↓
Linear Layer (64 neurons)
        ↓
ReLU
        ↓
Output Layer (2 classes)
```

---

## ⚙️ Technologies Used

* Python 🐍
* PyTorch 🔥
* Scikit-learn
* Pandas

---

## 🔄 Workflow

```
Text → Cleaning → Vectorization → Neural Network → Prediction
```

---

## 📊 Example Predictions

| Input               | Output                  |
| ------------------- | ----------------------- |
| "I love this movie" | Positive ✅              |
| "Worst movie ever"  | Negative ❌              |
| "not good movie"    | Negative ✅              |
| "not bad movie"     | Negative ❌ (limitation) |

---

## 🧠 Key Learnings

* Neural networks **learn patterns, not meaning**
* Text must be converted into **numerical representation**
* Preprocessing is **critical**
* Vocabulary consistency is required (hence `.pkl` file)

---

## ⚠️ Limitations

### 1. ❌ No understanding of word order

The model uses Bag-of-Words, so:

```
"good not movie" = "not good movie"
```

---

### 2. ❌ Cannot understand context

```
"not bad" → predicted Negative (wrong)
```

---

### 3. ❌ Out-of-Vocabulary (OOV) problem

```
"worst" → known  
"wrost" → unknown → ignored
```

---

### 4. ❌ Sensitive to spelling errors

The model fails if words are misspelled.

---

### 5. ❌ No semantic understanding

The model does not understand:

* sarcasm
* tone
* grammar

---

## 🔬 Why This Happens

MLP performs:

```
Prediction = sum(word_weights)
```

Instead of:

```
Understanding sentence meaning
```

---

## 🔥 Future Improvements

* ✅ Use **TF-IDF instead of CountVectorizer**
* ✅ Add **text preprocessing (cleaning, normalization)**
* 🚀 Upgrade to **RNN (Recurrent Neural Network)**
* 🚀 Use **Word Embeddings (Word2Vec / GloVe)**
* 🚀 Move to **Transformers (BERT)**

---

## 🎯 Conclusion

This project successfully demonstrates:

✔ How neural networks learn text patterns
✔ The importance of preprocessing
✔ The limitations of simple models

👉 It serves as a **foundation for advanced NLP models like RNNs and Transformers**

---

## 💡 One-Line Insight

> "MLP learns word patterns, not language meaning."

---

## 🧑‍💻 Author

Built as part of deep learning exploration 🚀
Moving from **MLP → RNN → Transformers**

---

## ⭐ If you found this useful

Give this repo a ⭐ and keep building 🔥