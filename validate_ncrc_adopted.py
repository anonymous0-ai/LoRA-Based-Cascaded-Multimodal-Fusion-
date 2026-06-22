import numpy as np
from Make_Dataset import Poses3d_Dataset
import PreProcessing_ncrc
import torch
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import argparse
import config as cfg
import sys
import os

def parse_args():
    parser = argparse.ArgumentParser(description='Validate a recognizer')
    parser.add_argument('--ckpt_path', help='Path to checkpoint', required=True)
    parser.add_argument('--model', help='Model FileName', required=True, choices=['model_acc_only', 'model_crossview_fusion', 'model_skeleton_only', 'model_simple_fusion'])
    return parser.parse_args()

def main():
    args = parse_args()
    
    # CUDA for PyTorch
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    torch.backends.cudnn.benchmark = True
    
    # Parameters
    print("Creating parameters....")
    params = {'batch_size': 8, 'shuffle': False, 'num_workers': 3}
    
    # Data Processing
    print("Loading data...")
    pose2id, labels, partition = PreProcessing_ncrc.preprocess()
    
    # Validation Data Generator
    print("Creating Data Generator...")
    mocap_frames = 600
    acc_frames = 150  # Adjust based on requirements
    
    validation_set = Poses3d_Dataset(
        data='ncrc',
        list_IDs=partition['test'],
        labels=labels,
        pose2id=pose2id,
        mocap_frames=mocap_frames,
        acc_frames=acc_frames,
        normalize=False
    )

    validation_set = Poses3d_Dataset(
    data='ncrc',
    list_IDs=partition['test'],
    labels=labels,
    pose2id=pose2id,
    mocap_frames=mocap_frames,
    normalize=False
    )


    validation_generator = torch.utils.data.DataLoader(validation_set, **params)
    
    # Model Loading
    print("Loading model...")
    model_module = __import__('Model.' + args.model, fromlist=['ActRecogTransformer'])
    ActRecogTransformer = getattr(model_module, 'ActRecogTransformer')
    
    # Load checkpoint
    if not os.path.exists(args.ckpt_path):
        print(f"Checkpoint path {args.ckpt_path} does not exist.")
        sys.exit(-1)
    
    model = ActRecogTransformer(device=device, mocap_frames=mocap_frames, num_joints=29, in_chans=3)  # Adjust if necessary
    model.load_state_dict(torch.load(args.ckpt_path, map_location=device))
    model = model.to(device)
    
    # Validation Loop
    model.eval()
    cnt = 0
    accuracy = 0
    all_targets = []
    all_predictions = []
    
    print("Starting validation...")
    with torch.no_grad():
        for inputs, targets in validation_generator:
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Predict
            predict_probs = model(inputs.float())
            predict_labels = torch.argmax(predict_probs, 1)
            
            # Convert to numpy array
            predict_labels = predict_labels.cpu().numpy()
            targets = targets.cpu().numpy()
            
            # Compute accuracy
            cnt += len(targets)
            accuracy += (predict_labels == targets).sum().item()
            
            all_targets.extend(targets)
            all_predictions.extend(predict_labels)
    
    # Metrics Calculation
    prec, rec, f1, _ = precision_recall_fscore_support(all_targets, all_predictions, average=None)
    overall_prec, overall_rec, overall_f1 = np.mean(prec), np.mean(rec), np.mean(f1)
    conf_matrix = confusion_matrix(all_targets, all_predictions)
    class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)
    
    # Display Results
    print("------- CLASS-WISE METRICS -------")
    print(f"Class-wise Precision: {np.round(prec, 4)}")
    print(f"Class-wise Recall: {np.round(rec, 4)}")
    print(f"Class-wise F1-score: {np.round(f1, 4)}")
    print(f"Class-wise Accuracy: {np.round(class_accuracy, 4)}")
    print("Confusion Matrix:\n", conf_matrix)
    
    print("------- OVERALL METRICS -------")
    print(f"Overall Precision: {overall_prec:.4f}")
    print(f"Overall Recall: {overall_rec:.4f}")
    print(f"Overall F1-score: {overall_f1:.4f}")
    overall_accuracy = (accuracy / cnt) * 100
    print(f"Overall Accuracy: {overall_accuracy:.2f}%")
    
if __name__ == '__main__':
    main()
