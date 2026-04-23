import torch
import pickle
from model import SentimentMLP

vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
model = SentimentMLP(input_size=len(vectorizer.get_feature_names_out()))
model.load_state_dict(torch.load("model.pth"))
model.eval()

def predict(text):
    vec = vectorizer.transform([text]).toarray()
    vec = torch.tensor(vec, dtype=torch.float32)

    with torch.no_grad():
        output = model(vec)
        _, pred = torch.max(output, 1)

    return "Positive" if pred.item() == 1 else "Negative"

while True:
    text = input("Enter text: ")
    print("Prediction:", predict(text))