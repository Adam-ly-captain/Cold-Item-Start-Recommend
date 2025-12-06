import numpy as np
import pandas as pd


def read_rec_data(data_path):
    user_hist = {}
    user_set = set()
    item_set = set()
    item_freq = {}
    with open(data_path, "r") as f:
        lines = f.readlines()
        for line in lines:
            record = line.strip().split(" ")
            user_id = int(record[0])
            pos_items = record[1:]
            user_set.add(user_id)

            if user_id not in user_hist:
                user_hist[user_id] = []
            for item_id in pos_items:
                item_id = int(item_id)
                user_hist[user_id].append(item_id)
                item_set.add(item_id)
                if item_id not in item_freq:
                    item_freq[item_id] = 0
                item_freq[item_id] += 1
                
    return user_set, item_set, user_hist, item_freq


def check_rec_dataset(train_path, valid_path, test_path, task='cf'):
    """
    dataset format: user_id item_id_1 item_id_2 ...  (separated by space)
    """
    train_user_set, train_item_set, train_user_hist, _ = read_rec_data(data_path=train_path)
    valid_user_set, valid_item_set, valid_user_hist, _ = read_rec_data(data_path=valid_path)
    test_user_set, test_item_set, test_user_hist, _ = read_rec_data(data_path=test_path)
    
    assert len(train_user_hist) == len(train_user_set), "There are repeated user ids in train dataset"
    assert len(valid_user_hist) == len(valid_user_set), "There are repeated user ids in valid dataset"
    assert len(test_user_hist) == len(test_user_set), "There are repeated user ids in test dataset"
    
    for user_id in train_user_hist:
        assert len(train_user_hist[user_id]) > 0, f"The number of the items the train user {user_id} interacted is zero"
    
    for user_id in valid_user_hist:
        assert len(valid_user_hist[user_id]) > 0, f"The number of the items the valid user {user_id} interacted is zero"
    
    for user_id in test_user_hist:
        assert len(test_user_hist[user_id]) > 0, f"The number of the items the test user {user_id} interacted is zero"  
    
    if task == 'cf':
        assert len(valid_user_set - train_user_set) == 0, "Some user ids appear in valid set, but not train set"
        assert len(test_user_set - train_user_set) == 0, "Some user ids appear in test set, but not train set"
    elif task == 'cold-item-start':
        assert len(valid_item_set) == len(valid_item_set - train_item_set), "Some item ids appear not only in valid set, but in train set"
        assert len(test_item_set) == len(test_item_set - train_item_set), "Some item ids appear not only in test set, but in train set"


def rebuild_cold_item_start_dataset(train_path, valid_path, test_path, dataset_name='baby', save=False, suffix='2'):
    """
    dataset format: user_id item_id_1 item_id_2 ...  (separated by space)
    """
    train_user_set, train_item_set, train_user_hist, train_item_freq = read_rec_data(data_path=train_path)
    valid_user_set, valid_item_set, valid_user_hist, valid_item_freq = read_rec_data(data_path=valid_path)
    test_user_set, test_item_set, test_user_hist, test_item_freq = read_rec_data(data_path=test_path)
    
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
    
    save_rec_dataset(
        train_user_hist=new_train_user_hist, 
        valid_user_hist=new_valid_user_hist, 
        test_user_hist=new_test_user_hist, 
        cold_item_ids=cold_item_ids,
        dataset_name=dataset_name,
        suffix=suffix
    )
    
    return new_train_user_hist, new_valid_user_hist, new_test_user_hist


def save_rec_dataset(train_user_hist, valid_user_hist, test_user_hist, cold_item_ids, dataset_name='baby', suffix='1'):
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
