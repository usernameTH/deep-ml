# --- cell 1 ---
import torch
import torch.nn as nn
import torch.optim as optim


def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    history = []
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    num_train = X_train.shape[0]

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        indices = torch.randperm(num_train, device=X_train.device)

        for start in range(0, num_train, batch_size):
            batch_indices = indices[start:start + batch_size]
            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * X_batch.shape[0]

        train_loss = total_train_loss / num_train

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_loss = criterion(val_logits, y_val).item()
            predictions = val_logits.argmax(dim=1)
            val_accuracy = (predictions == y_val).float().mean().item()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })

    return history