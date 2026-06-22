import torch
import numpy as np
from Make_Dataset import Poses3d_Dataset
import PreProcessing_ncrc
from Model.model_acc_only import ActRecogTransformer  # Import skeleton-only model
from Tools.visualize import get_plot
import pickle
from asam import ASAM, SAM
from timm.loss import LabelSmoothingCrossEntropy
import os

# Define experiment path
exp = 'acc_exp' 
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

print("Creating Data Generators...")
mocap_frames = 600
acc_frames = 150

training_set = Poses3d_Dataset( data='ncrc',list_IDs=partition['train'], labels=labels, pose2id=pose2id, mocap_frames=mocap_frames, acc_frames=acc_frames, normalize=False)
training_generator = torch.utils.data.DataLoader(training_set, **params) #Each produced sample is  200 x 59 x 3

validation_set = Poses3d_Dataset(data='ncrc',list_IDs=partition['test'], labels=labels, pose2id=pose2id, mocap_frames=mocap_frames, acc_frames=acc_frames ,normalize=False)
validation_generator = torch.utils.data.DataLoader(validation_set, **params) #Each produced sample is 6000 x 229 x 3

# Define model
model = ActRecogTransformer(device=device, num_joints=29, in_chans=3)
model = model.to(device)

# Training Parameters
lr = 0.0025
wt_decay = 5e-4
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wt_decay)
rho, eta = 0.5, 0.01
minimizer = ASAM(optimizer, model, rho=rho, eta=eta)

# Learning Rate Scheduler
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(minimizer.optimizer, max_epochs)
print("Using cosine")


#TRAINING AND VALIDATING
epoch_loss_train=[]
epoch_loss_val=[]
epoch_acc_train=[]
epoch_acc_val=[]

#Label smoothing
#smoothing=0.1
#criterion = LabelSmoothingCrossEntropy(smoothing=smoothing)
#print("Loss: LSC ",smoothing)

best_accuracy = 0.


print("Begin Training....")
for epoch in range(max_epochs):
    # Train
    model.train()
    loss = 0.
    accuracy = 0.
    cnt = 0.
    for inputs, targets in training_generator:
        inputs = inputs.to(device); #print("Input batch: ",inputs)
        targets = targets.to(device)

        optimizer.zero_grad()

        # Ascent Step
        #print("labels: ",targets)
        predictions = model(inputs.float())
        #print("predictions: ",torch.argmax(predictions, 1) )
        batch_loss = criterion(predictions, targets)
        batch_loss.mean().backward()
        minimizer.ascent_step()

        # Descent Step
        criterion(model(inputs.float()), targets).mean().backward()
        minimizer.descent_step()

        with torch.no_grad():
            loss += batch_loss.sum().item()
            accuracy += (torch.argmax(predictions, 1) == targets).sum().item()
        cnt += len(targets)
    loss /= cnt
    accuracy *= 100. / cnt
    print(f"Epoch: {epoch}, Train accuracy: {accuracy:6.2f} %, Train loss: {loss:8.5f}")
    epoch_loss_train.append(loss)
    epoch_acc_train.append(accuracy)
    #scheduler.step()

    #accuracy,loss = validation(model,validation_generator)
    #Test
    model.eval()
    loss = 0.
    accuracy = 0.
    cnt = 0.
    model=model.to(device)
    with torch.no_grad():
        for inputs, targets in validation_generator:

            b = inputs.shape[0]
            inputs = inputs.to(device); #print("Validation input: ",inputs)
            targets = targets.to(device)
            
            predictions = model(inputs.float())
            
            with torch.no_grad():
                loss += batch_loss.sum().item()
                accuracy += (torch.argmax(predictions, 1) == targets).sum().item()
            cnt += len(targets)
        loss /= cnt
        accuracy *= 100. / cnt
        
    
        if best_accuracy < accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(),PATH+exp+'_best_ckpt.pt'); print("Check point "+PATH+exp+'_best_ckpt.pt'+ ' Saved!')

    print(f"Epoch: {epoch},Test accuracy:  {accuracy:6.2f} %, Test loss:  {loss:8.5f}")


    epoch_loss_val.append(loss)
    epoch_acc_val.append(accuracy)


print(f"Best test accuracy: {best_accuracy}")
print("TRAINING COMPLETED :)")

#Save visualization
get_plot(PATH,epoch_acc_train,epoch_acc_val,'Accuracy-'+exp,'Train Accuracy','Val Accuracy','Epochs','Acc')
get_plot(PATH,epoch_loss_train,epoch_loss_val,'Loss-'+exp,'Train Loss','Val Loss','Epochs','Loss')




'''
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
'''