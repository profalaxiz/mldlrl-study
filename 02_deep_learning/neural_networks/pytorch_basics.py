import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)


# tensors (similar to numpy arrays)
x = torch.tensor([[1.0, 2.0],
                  [3.0, 4.0]])

print(x)
print(f"shape: {x.shape}")
print(f"dtype: {x.dtype}")
print(f"device: {x.device}")

print(x[:, 0])
print(x.reshape(-1, 1))
print(x.T)

# element-wise vs matrix multiplication
print(x * x)
print(x @ x)

# torch -> numpy
print(x.numpy())

# cpu by default, move both model and data to the same device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device: {device}")


# automatic differentiation
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-3.0, requires_grad=True)

c = a*b + a**2
c.backward()

# dc/da = b + 2*a = 1
# dc/db = a = 2
print(f"da: {a.grad}")
print(f"db: {b.grad}")

# gradients accumulate by default, use zero_() to clear them
a.grad.zero_()
b.grad.zero_()

# build a new computation graph for another backward pass
c = a*b + a**2
c.backward()

print(f"da after clearing: {a.grad}")


# linear layer
# input: (batch_size, n_features)
# output: (batch_size, n_units)
layer = nn.Linear(2, 3)
out = layer(x)

print(f"output:\n{out}")
print(f"weight shape: {layer.weight.shape}")
print(f"bias shape: {layer.bias.shape}")

# pytorch stores W as (n_units, n_features), unlike the numpy examples
print(f"same output: {torch.allclose(out, x @ layer.weight.T + layer.bias)}")


"""
simple neural network for binary classification

dataset: random points in 2D
class 1: points outside the unit circle
class 0: points inside the unit circle
"""

X = torch.randn(1000, 2)
Y = (X.square().sum(dim=1) > 1).float().reshape(-1, 1)

# split into training and test data
indices = torch.randperm(len(X))
train_idx = indices[:800]
test_idx = indices[800:]

X_train = X[train_idx]
Y_train = Y[train_idx]

X_test = X[test_idx].to(device)
Y_test = Y[test_idx].to(device)

dataset = TensorDataset(X_train, Y_train)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 1)
).to(device)

# no sigmoid in the output layer, loss expects logits
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

print(model)

"""
training loop:
    1. forward propagation
    2. calculate loss
    3. clear old gradients
    4. backpropagation
    5. update parameters
"""

epochs = 30

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for X_batch, Y_batch in loader:
        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)

        logits = model(X_batch)
        loss = loss_fn(logits, Y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # multiply by batch size because loss is averaged over the batch
        total_loss += loss.item() * len(X_batch)

    if epoch % 5 == 0:
        print(f"epoch {epoch}, training loss = {total_loss / len(dataset):.4f}")


# evaluate after training
model.eval()

# no need to store gradients when evaluating
with torch.no_grad():
    logits = model(X_test)
    test_loss = loss_fn(logits, Y_test)

    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= 0.5).float()

    accuracy = (predictions == Y_test).float().mean()

print(f"test loss: {test_loss.item():.4f}")
print(f"test accuracy: {accuracy.item():.3f}")
print(f"first 5 predictions: {predictions[:5].flatten().cpu().numpy()}")
print(f"first 5 targets: {Y_test[:5].flatten().cpu().numpy()}")


"""
short summary:

regression:
    linear output + nn.MSELoss()

binary classification:
    linear output + nn.BCEWithLogitsLoss()
    use sigmoid only when probabilities are needed

multiclass classification:
    K logits + nn.CrossEntropyLoss()
    targets should be integer class indices (dtype=torch.long)
    use softmax(logits, dim=1) only when probabilities are needed

model.train() -> training mode (e.g. dropout active)
model.eval() -> evaluation mode
torch.no_grad() -> disables gradient tracking, separate from eval()
"""
