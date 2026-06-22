import torch
import numpy as np
from Make_Dataset import Poses3d_Dataset
import PreProcessing_ncrc
from Model.model_skeleton_only import ActRecogTransformer  # Import skeleton-only model
from Tools.visualize import get_plot
import pickle
from asam import ASAM, SAM
from timm.loss import LabelSmoothingCrossEntropy
import os

# Define experiment path
exp = 'skeleton_exp' 
PATH = f'exps/{exp}/'
os.makedirs(PATH, exist_ok=True)

# Set up CUDA
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

# Parameters
params = {'batch_size': 8, 'shuffle': True, 'num_workers': 3}
max_epochs = 250

# Data Processing
pose2id, labels, partition = PreProcessing_ncrc.preprocess()

# Define Data Generators
training_set = Poses3d_Dataset(data='ncrc', list_IDs=partition['train'], labels=labels, pose2id=pose2id, mocap_frames=600, normalize=False)
training_generator = torch.utils.data.DataLoader(training_set, **params)

validation_set = Poses3d_Dataset(data='ncrc', list_IDs=partition['test'], labels=labels, pose2id=pose2id, mocap_frames=600, normalize=False)
validation_generator = torch.utils.data.DataLoader(validation_set, **params)

# Define model
model = ActRecogTransformer(device=device, mocap_frames=600, num_joints=29, in_chans=3)
model = model.to(device)

# Training Parameters
lr = 0.0025
wt_decay = 5e-4
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wt_decay)
rho, eta = 0.5, 0.01
minimizer = ASAM(optimizer, model, rho=rho, eta=eta)

# Training Loop
best_accuracy = 0.
for epoch in range(max_epochs):
    model.train()
    train_loss, train_accuracy, cnt = 0., 0., 0.
    
    for inputs, targets in training_generator:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        
        # Ascent Step
        predictions = model(inputs.float())
        batch_loss = criterion(predictions, targets)
        batch_loss.mean().backward()
        minimizer.ascent_step()
        
        # Descent Step
        criterion(model(inputs.float()), targets).mean().backward()
        minimizer.descent_step()

        # Update Loss and Accuracy
        with torch.no_grad():
            train_loss += batch_loss.sum().item()
            train_accuracy += (torch.argmax(predictions, 1) == targets).sum().item()
            cnt += len(targets)
    
    # Calculate Epoch Loss and Accuracy
    train_loss /= cnt
    train_accuracy = 100. * train_accuracy / cnt
    print(f"Epoch {epoch}, Train accuracy: {train_accuracy:.2f}%, Train loss: {train_loss:.5f}")
    
    # Validation
    model.eval()
    val_loss, val_accuracy, cnt = 0., 0., 0.
    with torch.no_grad():
        for inputs, targets in validation_generator:
            inputs, targets = inputs.to(device), targets.to(device)
            predictions = model(inputs.float())
            batch_loss = criterion(predictions, targets)
            
            val_loss += batch_loss.sum().item()
            val_accuracy += (torch.argmax(predictions, 1) == targets).sum().item()
            cnt += len(targets)
    
    val_loss /= cnt
    val_accuracy = 100. * val_accuracy / cnt

    # Save Best Model
    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        torch.save(model.state_dict(), f"{PATH}{exp}_best_ckpt.pt")
        print(f"Best model saved at epoch {epoch} with accuracy: {best_accuracy:.2f}%")

print(f"Final best validation accuracy: {best_accuracy:.2f}%")
