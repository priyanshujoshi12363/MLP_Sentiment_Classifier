import torch
import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from torch.utils.data import DataLoader, TensorDataset
from model import SentimentMLP

df = pd.read_csv("data/data.csv")
df["sentiment"] = df["sentiment"].map({"positive": 1, "negative": 0})

vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

X = vectorizer.transform(df["review"]).toarray()
y = df["sentiment"].values

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)

loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

# Load model
model = SentimentMLP(input_size=X.shape[1])
model.load_state_dict(torch.load("model.pth"))

loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


for epoch in range(5):
    total_loss = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        output = model(xb)
        loss = loss_fn(output, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "model.pth")
print("Model updated ")