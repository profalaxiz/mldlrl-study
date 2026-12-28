import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device: {device}")


"""
CNN for handwritten digit classification

use sklearn digits (8x8 grayscale images, no dataset download)

NCHW -> (batch_size, channels, height, width)
PyTorch conv2d expects this shape
"""

digits = load_digits()

X = digits.images / 16.0    # pixel values originally between 0 and 16
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
X_test = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

print(f"training shape: {X_train.shape}")
print(f"target shape: {y_train.shape}")

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)


# conv -> relu -> pool -> conv -> relu -> pool -> flatten -> dense
model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),    # (N, 8, 8, 8)
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),                 # (N, 8, 4, 4)
    nn.Conv2d(8, 16, kernel_size=3, padding=1),   # (N, 16, 4, 4)
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),                 # (N, 16, 2, 2)
    nn.Flatten(),                                # (N, 64)
    nn.Linear(16*2*2, 10)                         # (N, 10)
).to(device)

print(model)
print(f"number of trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

# check output shape after each layer
with torch.no_grad():
    a = X_train[:1].to(device)

    for layer in model:
        a = layer(a)
        print(f"{layer.__class__.__name__}: {a.shape}")


# integer class labels, raw logits (no softmax in the output layer)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

epochs = 15

for epoch in range(epochs):
    model.train()
    total_loss = 0
    correct = 0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()*len(X_batch)
        correct += (logits.argmax(dim=1) == y_batch).sum().item()

    if epoch % 3 == 0 or epoch == epochs - 1:
        print(f"epoch {epoch}, loss = {total_loss/len(train_dataset):.4f}, accuracy = {correct/len(train_dataset):.3f}")


# final test evaluation
model.eval()
correct = 0
total_loss = 0

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)

        total_loss += loss.item()*len(X_batch)
        correct += (logits.argmax(dim=1) == y_batch).sum().item()

    probabilities = torch.softmax(model(X_test[:5].to(device)), dim=1)

print(f"test loss: {total_loss/len(test_dataset):.4f}")
print(f"test accuracy: {correct/len(test_dataset):.3f}")
print(f"predictions: {probabilities.argmax(dim=1).cpu().numpy()}")
print(f"targets: {y_test[:5].numpy()}")

# for 1D signals use nn.Conv1d and nn.MaxPool1d
# input shape for Conv1d: (batch_size, channels, time_steps)
