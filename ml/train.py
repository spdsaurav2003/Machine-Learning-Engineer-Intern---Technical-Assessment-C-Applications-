import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from model import IKNetwork

# Physical constants for robotic arm FK evaluation
L1 = 0.3
L2 = 0.25
L3 = 0.15

def evaluate_position_error(pred_joints, target_positions):
    """
    Computes Cartesian position error using PyTorch Forward Kinematics.
    """
    t1 = pred_joints[:, 0]
    t2 = pred_joints[:, 1]
    t3 = pred_joints[:, 2]
    
    r = L2 * torch.cos(t2) + L3 * torch.cos(t2 + t3)
    x = r * torch.cos(t1)
    y = r * torch.sin(t1)
    z = L1 + L2 * torch.sin(t2) + L3 * torch.sin(t2 + t3)
    
    pred_positions = torch.stack([x, y, z], dim=1)
    errors = torch.norm(target_positions - pred_positions, dim=1)
    return errors.mean().item(), errors.max().item()

def train():
    print("==================================================")
    print("  3-DOF Robotic Arm: Neural Network Training")
    print("==================================================\n")

    # 1. Load dataset
    dataset_path = "ml/dataset/training_data.csv"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}. Please run generate_dataset first.")
        return

    df = pd.read_csv(dataset_path)
    X = df[['x', 'y', 'z']].values.astype(np.float32)
    y = df[['theta1', 'theta2', 'theta3']].values.astype(np.float32)

    # Convert to PyTorch Tensors
    X_tensor = torch.tensor(X)
    y_tensor = torch.tensor(y)

    # 2. Train/Validation Split (80% / 20%)
    dataset_size = len(df)
    train_size = int(0.8 * dataset_size)
    val_size = dataset_size - train_size

    # Fix seed for reproducibility
    torch.manual_seed(42)
    indices = torch.randperm(dataset_size)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    X_train, y_train = X_tensor[train_indices], y_tensor[train_indices]
    X_val, y_val = X_tensor[val_indices], y_tensor[val_indices]

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

    # 3. Model, Loss, Optimizer
    model = IKNetwork()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    # Training loop
    epochs = 25
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    model.to(device)

    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            pred_y = model(batch_x)
            loss = criterion(pred_y, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * len(batch_x)
            
        train_loss /= train_size

        # Validation
        model.eval()
        val_loss = 0.0
        val_preds = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                pred_y = model(batch_x)
                loss = criterion(pred_y, batch_y)
                val_loss += loss.item() * len(batch_x)
                val_preds.append(pred_y.cpu())

        val_loss /= val_size
        val_preds = torch.cat(val_preds, dim=0)
        
        # Calculate Position Error in millimeters on validation set
        avg_pos_err, max_pos_err = evaluate_position_error(val_preds, X_val)
        
        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}/{epochs} | "
              f"Train MSE: {train_loss:.6f} | "
              f"Val MSE: {val_loss:.6f} | "
              f"Val Pos Err: Avg {avg_pos_err*1000.0:.2f}mm, Max {max_pos_err*1000.0:.2f}mm")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "ml/best_model.pth")

    print("\nTraining complete!")
    print(f"Best Validation MSE Loss: {best_val_loss:.6f}")

    # Load best model for ONNX export
    model.load_state_dict(torch.load("ml/best_model.pth"))
    model.eval()
    model.to("cpu")

    # 4. Export to ONNX format
    onnx_path = "ml/ik_model.onnx"
    dummy_input = torch.randn(1, 3, dtype=torch.float32)
    
    print(f"Exporting model to ONNX format at {onnx_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        dynamo=False,
        export_params=True,
        opset_version=15,  # opset 15 is supported by ONNX Runtime 1.16.3
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output']
    )
    print("ONNX model exported successfully!")

if __name__ == "__main__":
    train()
