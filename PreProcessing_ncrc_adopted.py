import json
import os
import config as cfg

def preprocess():
    """
    Preprocesses the JSON skeleton data and returns pose2id, labels, and partition dictionaries.
    """
    # Load JSON skeleton data
    data_dir = cfg.data_params['DATA_PATH']
    json_file_path = os.path.join(data_dir, 'body_skeleton_data.json')

    with open(json_file_path, 'r') as file:
        skeleton_data = json.load(file)

    pose2id = {}  # Dictionary to hold flattened skeleton data for each frame
    labels = {}   # Dictionary to hold labels for each frame
    partition = {'train': [], 'test': []}  # Train-test split based on frame_id

    # Iterate over each entry (frame) in the JSON data
    for entry in skeleton_data:
        frame_id = entry["frame"]
        for person in entry["persons"]:
            skeleton = person["skeleton"]
            
            # Flatten skeleton coordinates into a list [x1, y1, z1, x2, y2, z2, ...]
            flat_skeleton = []
            for joint in skeleton:
                flat_skeleton.extend([joint["x"], joint["y"], joint["z"]])

            pose2id[frame_id] = flat_skeleton
            labels[frame_id] = entry.get("label", 0)  # Assuming "label" is provided for each frame

            # Example split criterion: every 5th frame goes to test, others to train
            if frame_id % 5 == 0:
                partition['test'].append(frame_id)
            else:
                partition['train'].append(frame_id)

    return pose2id, labels, partition
