meditag_weights="/home/mereddd/MMT/MMT_for_NCRC/RUNS/R2.2/exps/meditag-exp-1/meditag-exp-1_best_ckpt.pt"
skeleton_pretrained_weights="/home/mereddd/MMT/MMT_for_NCRC/exps/R2/myexp-1-skeleton_best_ckpt.pt",
acc_pretrained_weights="/home/mereddd/MMT/MMT_for_NCRC/RUNS/R2.1/acc_exp_best_ckpt.pt",
    
if isinstance(acc_pretrained_weights, tuple):
    acc_pretrained_weights = acc_pretrained_weights[0]

import torch
import numpy as np
from Make_Dataset import Poses3d_Dataset
import PreProcessing_ncrc
from Tools.visualize import get_plot
from asam import ASAM, SAM
import os
from Model.model_3_modalities_simple_fusion import MultiModalFusionModel
from Model.model_meditag_only import ActRecogTransformer as MeditagModel
from Model.model_skeleton_only import ActRecogTransformer as SkeletonModel
from Model.model_acc_only import ActRecogTransformer as AccModel

# Experiment ID
exp = 'multimodal-fusion-exp'
if not os.path.exists('exps/' + exp + '/'):
    os.makedirs('exps/' + exp + '/')
PATH = 'exps/' + exp + '/'

# CUDA Setup
print("Using CUDA....")
use_cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")
torch.backends.cudnn.benchmark = True

# Parameters
print("Creating params....")
params = {'batch_size': 8, 'shuffle': True, 'num_workers': 3}
max_epochs = 250

# Data Preparation
pose2id, labels, partition = PreProcessing_ncrc.preprocess()

print("Creating Data Generators...")
mocap_frames = 600
acc_frames = 150
meditag_frames = 150

training_set = Poses3d_Dataset(data='ncrc', list_IDs=partition['train'], labels=labels, pose2id=pose2id, 
                               mocap_frames=mocap_frames, acc_frames=acc_frames, meditag_frames=meditag_frames, normalize=False)
training_generator = torch.utils.data.DataLoader(training_set, **params)

validation_set = Poses3d_Dataset(data='ncrc', list_IDs=partition['test'], labels=labels, pose2id=pose2id, 
                                 mocap_frames=mocap_frames, acc_frames=acc_frames, meditag_frames=meditag_frames, normalize=False)
validation_generator = torch.utils.data.DataLoader(validation_set, **params)

# Model Initialization
print("Initiating Model...")
meditag_model = MeditagModel(device=device, meditag_frames=150, meditag_coords=3, meditag_embed=32, num_classes=6)
skeleton_model = SkeletonModel(device=device, mocap_frames=600, num_joints=29, in_chans=3, spatial_embed=32, num_classes=6)
acc_model = AccModel(device=device, acc_frames=150, acc_coords=3, acc_embed=32, num_classes=6)

# Load pretrained weights (update paths accordingly)
# meditag_model.load_state_dict(torch.load(meditag_weights),strict=False)

if isinstance(skeleton_pretrained_weights, tuple):
    skeleton_pretrained_weights = skeleton_pretrained_weights[0]

# skeleton_model.load_state_dict(torch.load(skeleton_pretrained_weights),strict=False)

if isinstance(acc_pretrained_weights, tuple):
     acc_pretrained_weights = acc_pretrained_weights[0]

# acc_model.load_state_dict(torch.load(acc_pretrained_weights),strict=False)

# Fusion Model
model = MultiModalFusionModel(
    meditag_model=meditag_model,
    skeleton_model=skeleton_model,
    acc_model=acc_model,
    meditag_out_dim=64,
    skeleton_out_dim=32,
    acc_out_dim=32,
    num_classes=6,
    device=device
).to(device)

# Training Parameters
print("-----------TRAINING PARAMS----------")
lr = 0.0025
wt_decay = 5e-4
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wt_decay)
rho = 0.5
eta = 0.01
minimizer = ASAM(optimizer, model, rho=rho, eta=eta)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(minimizer.optimizer, max_epochs)

# Training and Validation
epoch_loss_train, epoch_loss_val = [], []
epoch_acc_train, epoch_acc_val = [], []
best_accuracy = 0.0

print("Begin Training....")
for epoch in range(max_epochs):
    # Training Loop
    model.train()
    loss, accuracy, cnt = 0.0, 0.0, 0.0
    for inputs, targets in training_generator:
        # Split input into modalities
        meditag_input = inputs[:, :, :, :3].to(device)
        skeleton_input = inputs[:, :, :29, :3].to(device)
        acc_input = inputs[:, :, 29:, :3].to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        # Ascent Step
        predictions = model(meditag_input, skeleton_input, acc_input)
        batch_loss = criterion(predictions, targets)
        batch_loss.mean().backward()
        minimizer.ascent_step()

        # Descent Step
        criterion(model(meditag_input, skeleton_input, acc_input), targets).mean().backward()
        minimizer.descent_step()

        with torch.no_grad():
            loss += batch_loss.sum().item()
            accuracy += (torch.argmax(predictions, 1) == targets).sum().item()
        cnt += len(targets)

    loss /= cnt
    accuracy *= 100.0 / cnt
    print(f"Epoch: {epoch}, Train accuracy: {accuracy:6.2f} %, Train loss: {loss:8.5f}")
    epoch_loss_train.append(loss)
    epoch_acc_train.append(accuracy)
    scheduler.step()

    # Validation Loop
    model.eval()
    loss, accuracy, cnt = 0.0, 0.0, 0.0
    with torch.no_grad():
        for inputs, targets in validation_generator:
            meditag_input = inputs[:, :, :, :3].to(device)
            skeleton_input = inputs[:, :, :29, :3].to(device)
            acc_input = inputs[:, :, 29:, :3].to(device)
            targets = targets.to(device)

            predictions = model(meditag_input, skeleton_input, acc_input)
            batch_loss = criterion(predictions, targets)

            loss += batch_loss.sum().item()
            accuracy += (torch.argmax(predictions, 1) == targets).sum().item()
            cnt += len(targets)

        loss /= cnt
        accuracy *= 100.0 / cnt

        if best_accuracy < accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), PATH + exp + '_best_ckpt.pt')
            print("Check point " + PATH + exp + '_best_ckpt.pt Saved!')

    print(f"Epoch: {epoch}, Test accuracy:  {accuracy:6.2f} %, Test loss:  {loss:8.5f}")
    epoch_loss_val.append(loss)
    epoch_acc_val.append(accuracy)

print(f"Best test accuracy: {best_accuracy}")
print("TRAINING COMPLETED :)")

# Save visualization
get_plot(PATH, epoch_acc_train, epoch_acc_val, 'Accuracy-' + exp, 'Train Accuracy', 'Val Accuracy', 'Epochs', 'Acc')
get_plot(PATH, epoch_loss_train, epoch_loss_val, 'Loss-' + exp, 'Train Loss', 'Val Loss', 'Epochs', 'Loss')