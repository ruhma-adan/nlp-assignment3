import sys
import os
import joblib
import torch
import pandas as pd

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QPushButton,
    QLabel,
    QListWidget,
    QTextEdit,
    QVBoxLayout,
    QHBoxLayout,
    QFileDialog,
    QMessageBox,
)

# ======================================================
# Global Variables
# ======================================================

model = None
tokenizer = None
label_encoder = None
df = None

# ======================================================
# Create Application
# ======================================================

app = QApplication(sys.argv)

window = QWidget()
window.setWindowTitle("Twitter Sentiment Analysis using BERT")
window.resize(900, 650)

# ======================================================
# Buttons
# ======================================================

loadModelBtn = QPushButton("Load Model")
loadDatasetBtn = QPushButton("Load Dataset")
predictBtn = QPushButton("Predict")

# ======================================================
# Widgets
# ======================================================

tweetList = QListWidget()

manualInput = QTextEdit()
manualInput.setPlaceholderText("Type your sentence here...")

predictionLabel = QLabel("Prediction: ")

statusLabel = QLabel("Status: Waiting...")

# ======================================================
# Prediction Function
# ======================================================

def predict_sentiment(text):

    global model
    global tokenizer
    global label_encoder

    if model is None:
        QMessageBox.warning(window, "Error", "Please load the model first.")
        return

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )

    with torch.no_grad():

        outputs = model(**inputs)

        prediction = torch.argmax(outputs.logits, dim=1).item()

    sentiment = label_encoder.inverse_transform([prediction])[0]

    predictionLabel.setText(f"Prediction: {sentiment}")

# ======================================================
# Load Model
# ======================================================

def load_model():

    global model
    global tokenizer
    global label_encoder

    folder = QFileDialog.getExistingDirectory(
        window,
        "Select saved_bert_model Folder"
    )

    if folder:

        tokenizer = AutoTokenizer.from_pretrained(folder)

        model = AutoModelForSequenceClassification.from_pretrained(folder)

        label_encoder = joblib.load(
            os.path.join(folder, "label_encoder.pkl")
        )

        model.eval()

        statusLabel.setText("Status: Model Loaded Successfully")

# ======================================================
# Load Dataset
# ======================================================

def load_dataset():

    global df

    file_name, _ = QFileDialog.getOpenFileName(
        window,
        "Open Dataset",
        "",
        "CSV Files (*.csv)"
    )

    if file_name:

        df = pd.read_csv(
            file_name,
            header=None,
            names=["id", "topic", "sentiment", "text"],
        )

        df = df.dropna()

        tweetList.clear()

        for tweet in df["text"]:
            tweetList.addItem(str(tweet))

        statusLabel.setText("Status: Dataset Loaded Successfully")

# ======================================================
# Tweet Click Prediction
# ======================================================

def tweet_clicked(item):

    text = item.text()

    predict_sentiment(text)

# ======================================================
# Manual Prediction
# ======================================================

def manual_prediction():

    text = manualInput.toPlainText().strip()

    if text == "":
        QMessageBox.warning(
            window,
            "Warning",
            "Please type a sentence."
        )
        return

    predict_sentiment(text)

# ======================================================
# Button Connections
# ======================================================

loadModelBtn.clicked.connect(load_model)

loadDatasetBtn.clicked.connect(load_dataset)

tweetList.itemClicked.connect(tweet_clicked)

predictBtn.clicked.connect(manual_prediction)

# ======================================================
# Layout
# ======================================================

buttonLayout = QHBoxLayout()

buttonLayout.addWidget(loadModelBtn)
buttonLayout.addWidget(loadDatasetBtn)

layout = QVBoxLayout()

layout.addLayout(buttonLayout)

layout.addWidget(QLabel("Tweets"))

layout.addWidget(tweetList)

layout.addWidget(QLabel("Manual Input"))

layout.addWidget(manualInput)

layout.addWidget(predictBtn)

layout.addWidget(predictionLabel)

layout.addWidget(statusLabel)

window.setLayout(layout)

# ======================================================
# Run Application
# ======================================================

window.show()

sys.exit(app.exec_())