import numpy as np
import pandas as pd
import torch
import os


def read_rec_data(data_path, build_dataset=False):
    """
    read local recommendation dataset
    Args:
        data_path: str, path to the dataset file
        build_dataset: bool, whether to build dataset instance
    Data format: user_id item_id_1 item_id_2 ...  (separated by space)
    Returns:
        user_set: set, set of user ids
        item_set: set, set of item ids
        user_hist: dict, {user_id: [item_id_1, item_id_2, ...]}
        item_freq: dict, {item_id: frequency}
        data_size: int, total number of interactions
        user_list: list, list of user ids (only if build_dataset is True)
    """
    user_hist = {}
    if build_dataset:
        user_list = []
    user_set = set()
    item_set = set()
    item_freq = {}
    data_size = 0
    with open(data_path, "r") as f:
        lines = f.readlines()
        for line in lines:
            if line.strip() == "":
                continue
            record = line.strip().split(" ")
            user_id = int(record[0])
            pos_items = record[1:]
            user_set.add(user_id)
            if build_dataset:
                user_list.append(user_id)

            if user_id not in user_hist:
                user_hist[user_id] = []
            for item_id in pos_items:
                item_id = int(item_id)
                user_hist[user_id].append(item_id)
                item_set.add(item_id)
                if item_id not in item_freq:
                    item_freq[item_id] = 0
                item_freq[item_id] += 1
            data_size += len(pos_items)
                
    if build_dataset:
        return user_set, item_set, user_hist, item_freq, data_size, user_list
    else:
        return user_set, item_set, user_hist, item_freq, data_size


def check_rec_dataset(train_path, valid_path, test_path, task='cf'):
    """
    dataset format: user_id item_id_1 item_id_2 ...  (separated by space)
    """
    train_user_set, train_item_set, train_user_hist, _, train_data_size = read_rec_data(data_path=train_path)
    if valid_path:
        valid_user_set, valid_item_set, valid_user_hist, _, valid_data_size = read_rec_data(data_path=valid_path)
    else:
        valid_user_set, valid_item_set, valid_user_hist = set(), set(), {}
    test_user_set, test_item_set, test_user_hist, _, test_data_size = read_rec_data(data_path=test_path)
    
    assert len(train_user_hist) == len(train_user_set), "There are repeated user ids in train dataset"
    assert len(valid_user_hist) == len(valid_user_set), "There are repeated user ids in valid dataset"
    assert len(test_user_hist) == len(test_user_set), "There are repeated user ids in test dataset"
    
    for user_id in train_user_hist:
        assert len(train_user_hist[user_id]) > 0, f"The number of the items the train user {user_id} interacted is zero"
    
    for user_id in valid_user_hist:
        assert len(valid_user_hist[user_id]) > 0, f"The number of the items the valid user {user_id} interacted is zero"
    
    for user_id in test_user_hist:
        assert len(test_user_hist[user_id]) > 0, f"The number of the items the test user {user_id} interacted is zero"  
    
    assert len(valid_user_set - train_user_set) == 0, "Some user ids appear only in valid set, not in train set"
    assert len(test_user_set - train_user_set) == 0, "Some user ids appear only in test set, not in train set"    
    if task == 'cold-item-start':
        assert len(valid_item_set) == len(valid_item_set - train_item_set), "Cold item ids appear not only in valid set, but in train set"
        assert len(test_item_set) == len(test_item_set - train_item_set), "Cold item ids appear not only in test set, but in train set"

    all_user_set = train_user_set.union(valid_user_set).union(test_user_set)
    num_users = len(all_user_set)
    for user_id in all_user_set:
        assert user_id >= 0 and user_id < num_users, f"User id {user_id} is out of range [0, {num_users})"
    
    all_item_set = train_item_set.union(valid_item_set).union(test_item_set)
    num_items = len(all_item_set)
    for item_id in all_item_set:
        assert item_id >= 0 and item_id < num_items, f"Item id {item_id} is out of range [0, {num_items})"
    
    if num_users != len(train_user_set):
        print(f"Warning: the number of users in train set ({len(train_user_set)}) is different from the total number of users ({num_users})")
    
    return {
        "num_users": num_users,
        "num_items": num_items,
        "train_num_users": len(train_user_set),
        "valid_num_users": len(valid_user_set),
        "test_num_users": len(test_user_set),
        "train_num_items": len(train_item_set),
        "valid_num_items": len(valid_item_set),
        "test_num_items": len(test_item_set),
        "train_num_interactions": train_data_size,
        "valid_num_interactions": valid_data_size,
        "test_num_interactions": test_data_size
    }


def rebuild_cold_item_start_dataset(train_path, valid_path, test_path, dataset_name='baby', item_freq_scale_method="normalize", save=False, plot=False, suffix='2'):
    """
    dataset format: user_id item_id_1 item_id_2 ...  (separated by space)
    """
    train_user_set, train_item_set, train_user_hist, train_item_freq, _ = read_rec_data(data_path=train_path)
    valid_user_set, valid_item_set, valid_user_hist, valid_item_freq, _ = read_rec_data(data_path=valid_path)
    test_user_set, test_item_set, test_user_hist, test_item_freq, _ = read_rec_data(data_path=test_path)
    
    all_item_freq = {}
    for item_id in train_item_set:
        if item_id not in all_item_freq:
            all_item_freq[item_id] = 0
        all_item_freq[item_id] += train_item_freq[item_id]
    
    for item_id in valid_item_set:
        if item_id not in all_item_freq:
            all_item_freq[item_id] = 0
        all_item_freq[item_id] += valid_item_freq[item_id]
    
    for item_id in test_item_set:
        if item_id not in all_item_freq:
            all_item_freq[item_id] = 0
        all_item_freq[item_id] += test_item_freq[item_id]
        
    # split dataset by item frequency, not shuffle randomly
    sorted_item_freq = dict(sorted(all_item_freq.items(), key=lambda x: x[1]))
    cold_item_ids = list(sorted_item_freq.keys())[:int(len(sorted_item_freq) * 0.2)]
    val_item_ids = cold_item_ids[:len(cold_item_ids) // 2]
    test_item_ids = cold_item_ids[len(cold_item_ids) // 2:]
    
    new_train_user_hist = {}
    new_valid_user_hist = {}
    new_test_user_hist = {}
    for user_id in train_user_hist:
        for item_id in train_user_hist[user_id]:
            if item_id in val_item_ids:
                if user_id not in new_valid_user_hist:
                    new_valid_user_hist[user_id] = []
                new_valid_user_hist[user_id].append(item_id)
            elif item_id in test_item_ids:
                if user_id not in new_test_user_hist:
                    new_test_user_hist[user_id] = []
                new_test_user_hist[user_id].append(item_id)
            else:
                if user_id not in new_train_user_hist:
                    new_train_user_hist[user_id] = []
                new_train_user_hist[user_id].append(item_id)

    for user_id in valid_user_hist:
        for item_id in valid_user_hist[user_id]:
            if item_id in val_item_ids:
                if user_id not in new_valid_user_hist:
                    new_valid_user_hist[user_id] = []
                new_valid_user_hist[user_id].append(item_id)
            elif item_id in test_item_ids:
                if user_id not in new_test_user_hist:
                    new_test_user_hist[user_id] = []
                new_test_user_hist[user_id].append(item_id)
            else:
                if user_id not in new_train_user_hist:
                    new_train_user_hist[user_id] = []
                new_train_user_hist[user_id].append(item_id)
                
    for user_id in test_user_hist:
        for item_id in test_user_hist[user_id]:
            if item_id in val_item_ids:
                if user_id not in new_valid_user_hist:
                    new_valid_user_hist[user_id] = []
                new_valid_user_hist[user_id].append(item_id)
            elif item_id in test_item_ids:
                if user_id not in new_test_user_hist:
                    new_test_user_hist[user_id] = []
                new_test_user_hist[user_id].append(item_id)
            else:
                if user_id not in new_train_user_hist:
                    new_train_user_hist[user_id] = []
                new_train_user_hist[user_id].append(item_id)
    
    if save:
        save_rec_dataset(
            train_user_hist=new_train_user_hist, 
            valid_user_hist=new_valid_user_hist, 
            test_user_hist=new_test_user_hist, 
            cold_item_ids=cold_item_ids,
            all_item_freq=all_item_freq,
            item_freq_scale_method=item_freq_scale_method,
            dataset_name=dataset_name,
            suffix=suffix
        )
        print(f"Rebuilt dataset saved to {dataset_name} with suffix {suffix}")
        
    # plot item frequency distribution
    if plot:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        if os.path.exists(f'../results/figures/{dataset_name}') is False:
            os.makedirs(f'../results/figures/{dataset_name}')
        
        sns.set_theme(style="darkgrid")
        item_freq_values = list(all_item_freq.values())
        plt.figure(figsize=(8, 6))
        plt.hist(item_freq_values, bins=50, color='blue', alpha=0.7)
        plt.title('Item Frequency Distribution')
        plt.xlabel('Frequency')
        plt.ylabel('Number of Items')
        plt.yscale('log')
        plt.savefig(f'../results/figures/{dataset_name}/item_frequency_distribution_{suffix}.png', dpi=300)
        plt.close()

        print(f"Item frequency distribution plot saved to ./results/figures/{dataset_name}/item_frequency_distribution_{suffix}.png")
    
    return new_train_user_hist, new_valid_user_hist, new_test_user_hist


def save_rec_dataset(train_user_hist, valid_user_hist, test_user_hist, cold_item_ids, all_item_freq, item_freq_scale_method="normalize", dataset_name='baby', suffix='1'):
    with open(f'{dataset_name}/train_{suffix}.txt', 'w') as f:
        for user_id in train_user_hist:
            line_text = str(user_id) + ' '
            for item_id in train_user_hist[user_id]:
                line_text += str(item_id) + ' '
                
            f.write(line_text.strip() + '\n')
            
    with open(f'{dataset_name}/valid_{suffix}.txt', 'w') as f:
        for user_id in valid_user_hist:
            line_text = str(user_id) + ' '
            for item_id in valid_user_hist[user_id]:
                line_text += str(item_id) + ' '
                
            f.write(line_text.strip() + '\n')
            
    with open(f'{dataset_name}/test_{suffix}.txt', 'w') as f:
        for user_id in test_user_hist:
            line_text = str(user_id) + ' '
            for item_id in test_user_hist[user_id]:
                line_text += str(item_id) + ' '
                
            f.write(line_text.strip() + '\n')
    
    # sort by item id
    sorted_item_freq = dict(sorted(all_item_freq.items(), key=lambda x: x[0]))
    if item_freq_scale_method == "log_normalize":
        # log scale
        max_freq = max(np.log1p(list(sorted_item_freq.values())))
        min_freq = min(np.log1p(list(sorted_item_freq.values())))
        # save item frequency
        np.save(f'{dataset_name}/item_freq_{suffix}.npy', np.array([
            (np.log1p(sorted_item_freq[item_id]) - min_freq) / (max_freq - min_freq) 
            for item_id in sorted_item_freq
        ]))
    elif item_freq_scale_method == "normalize":
        # normalize frequency
        max_freq = max(sorted_item_freq.values())
        min_freq = min(sorted_item_freq.values())
    else:
        raise ValueError(f"Unsupported item_freq_scale_method: {item_freq_scale_method}, please choose from ['log_normalize', 'normalize']")
    
    # save item frequency
    np.save(f'{dataset_name}/item_freq_{suffix}.npy', np.array([
        (sorted_item_freq[item_id] - min_freq) / (max_freq - min_freq) 
        for item_id in sorted_item_freq
    ]))
    
    # save cold item index
    np.save(f'{dataset_name}/cold_item_idx_{suffix}.npy',np.array(cold_item_ids))


def density(user_hist):
    item_set = set()
    hist_items = 0
    for user_id in user_hist:
        item_list = user_hist[user_id]
        for item in item_list:
            item_set.add(item)
        hist_items += len(item_list)
    return hist_items / (len(user_hist) * len(item_set))


def build_feature_map(dataset_config, dtype='float32'):
    feature_map = {}
    feature_cols = []
    all_feature = torch.tensor([])
    preprocessed_data_path = dataset_config.get("processed_data_path", "./data/baby")
    for feature in dataset_config.get("side_info", {}):
        if feature['use']:
            item_feature = np.load(f"{preprocessed_data_path}/{feature['file']}", allow_pickle=True).astype(dtype)
            if len(item_feature.shape) == 1:
                item_feature = np.expand_dims(item_feature, axis=1)  # [num_items, 1]
            feature_map[feature['name']] = {
                "feature": torch.from_numpy(item_feature),
                "type": feature['type'],
                "samples": item_feature.shape[0],
                "dim": item_feature.shape[1]
            }
            all_feature = torch.cat((all_feature, feature_map[feature['name']]['feature']), dim=1) if all_feature.numel() > 0 else feature_map[feature['name']]['feature']
            feature_cols.append(feature['name'])      
    return feature_map, feature_cols, all_feature