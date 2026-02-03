from multiprocessing import Process
import numpy as np
import pandas as pd
import torch
import pickle
import random
import tqdm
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
    item_hist = {}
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
                if item_id not in item_hist:
                    item_hist[item_id] = []
                item_freq[item_id] += 1
                item_hist[item_id].append(user_id)
            data_size += len(pos_items)
                
    if build_dataset:
        return user_set, item_set, user_hist, item_freq, data_size, user_list, item_hist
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

    all_user_set = set(train_user_set.union(valid_user_set).union(test_user_set))
    assert min(all_user_set) == 0, "User ids should start from 0"
    num_users = len(all_user_set)
    for user_id in all_user_set:
        assert user_id >= 0 and user_id < num_users, f"User id {user_id} is out of range [0, {num_users})"
    
    all_item_set = train_item_set.union(valid_item_set).union(test_item_set)
    assert min(all_item_set) == 0, "Item ids should start from 0"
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
    source dataset format: user_id item_id_1 item_id_2 ...  (separated by space)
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


def save_items_freq(all_item_freq, item_freq_scale_method, dataset_name, suffix):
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
    if suffix:
        np.save(f'{dataset_name}/item_freq_{suffix}.npy', np.array([
            (sorted_item_freq[item_id] - min_freq) / (max_freq - min_freq) 
            for item_id in sorted_item_freq
        ]))
    else:
        np.save(f'{dataset_name}/item_freq.npy', np.array([
            (sorted_item_freq[item_id] - min_freq) / (max_freq - min_freq) 
            for item_id in sorted_item_freq
        ]))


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
    
    # save freq of all items
    save_items_freq(
        all_item_freq=all_item_freq, 
        item_freq_scale_method=item_freq_scale_method,
        dataset_name=dataset_name,
        suffix=suffix
    )
    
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
    preprocessed_data_path = dataset_config.get("preprocessed_data_path", "./data/baby")
    for feature in dataset_config.get("side_info", {}):
        if feature["use"]:
            item_feature = np.load(f"{preprocessed_data_path}/{feature['file']}", allow_pickle=True).astype(dtype)
            if len(item_feature.shape) == 1:
                item_feature = np.expand_dims(item_feature, axis=1)  # [num_items, 1]
            _feature = torch.from_numpy(item_feature)
            if feature['type'] == 'categorical':
                _feature = _feature.to(dtype=torch.long)
            else:
                _feature = _feature.to(dtype=getattr(torch, dtype))
            if feature["normalize"]:
                _feature = torch.nn.functional.normalize(_feature, p=2, dim=-1)
            feature_map[feature['name']] = {
                "feature": _feature,
                "type": feature['type'],
                "samples": item_feature.shape[0],
                "dim": item_feature.shape[1],
                "num_attrs": feature.get("num_attrs", None),
                "emb_dim": feature.get("emb_dim", 64),
                "padding_idx": feature.get("padding_idx", -1)
            }
            all_feature = torch.cat((all_feature, feature_map[feature['name']]['feature']), dim=1) if all_feature.numel() > 0 else feature_map[feature['name']]['feature']
            feature_cols.append(feature['name'])      
    return feature_map, feature_cols, all_feature


# from https://github.com/Ruochen1003/USIM/blob/main/data/split.py
def split_dataset_to_warm_and_cold_task(
        datadir="./data/CiteULike", 
        dataset="CiteULike", 
        cold_object="item",
        user_col="user",
        item_col="item", 
        warm_ratio=0.8, 
        warm_split=[0.8, 0.1, 0.1], 
        cold_split=[0.5, 0.5]
    ):
    """"
    split original dataset into warm and cold subsets for warm recommend and cold item start task at the same time
    """
    # store path
    store_path = os.path.join(datadir)

    """read the data"""
    # drop duplicates
    #timer = Timer("Split")
    df = pd.read_csv(os.path.join(store_path, dataset + '.csv'),
                    header=0,
                    usecols=[user_col, item_col],
                    index_col=False,
                    dtype={user_col: np.int64, item_col: np.int64})
    origin_len = df.shape[0]
    df = df.drop_duplicates([user_col, item_col]).reset_index(drop=True) #删除重复交互
    new_len = df.shape[0]
    print('Duplicated :%d -> %d' % (origin_len, new_len))

    # statistics
    user_num = len(df[user_col].unique())
    item_num = len(df[item_col].unique())
    info_dict = {'user': user_num, 'item': item_num}
    info_dict_path = os.path.join(store_path, 'n_user_item.pkl')
    pickle.dump(info_dict, open(info_dict_path, 'wb'))
    print('User: %d\tItem: %d' % (user_num, item_num))
    print(f'Global sparse rate: %.4f' % ((user_num * item_num - new_len) / (user_num * item_num) * 100.0))
    #timer.logging("Data reading finished.")

    """warm/cold splitting"""
    # (object_id, record_ids) for every group(user).  _[1].index is [record_ids]
    # a group is a cold user/item
    cold_object_col = item_col if cold_object == 'item' else user_col
    group = df.groupby(by=cold_object_col)
    group = [g[1].index for g in group]
    random.shuffle(group)
    n_warm_group = int(warm_ratio * len(group))
    n_cold_group = len(group) - n_warm_group
    warm_idx = np.concatenate(group[:n_warm_group], axis=0)
    cold_idx = np.concatenate(group[n_warm_group:], axis=0)
    #timer.logging("User/Item grouping finished.")

    df_warm = df.loc[warm_idx]
    df_cold = df.loc[cold_idx]

    # some users are only in df_cold, not in df_warm, need to be moved from cold to warm
    cold_only_users = set(df[user_col]) - set(df_warm[user_col])
    df_warm = pd.concat([df_warm, df_cold[df_cold[user_col].isin(cold_only_users)]])
    df_cold = df_cold[~df_cold[user_col].isin(cold_only_users)]
    
    # some items are not only in df_cold, not in df_warm
    cold_only_items = set(df_cold[item_col]) & set(df_warm[item_col])
    
    # moved from warm to cold
    # df_cold = pd.concat([df_cold, df_warm[df_warm[item_col].isin(cold_only_items)]])
    # df_warm = df_warm[~df_warm[item_col].isin(cold_only_items)]
    
    # moved from cold to warm
    df_warm = pd.concat([df_warm, df_cold[df_cold[item_col].isin(cold_only_items)]])
    df_cold = df_cold[~df_cold[item_col].isin(cold_only_items)]

    # update idx
    warm_idx = np.array(df_warm.index)
    cold_idx = np.array(df_cold.index)

    print("[Split]\tuser\titem\trecord")
    print("warm\t{}\t{}\t{}".format(len(set(df_warm[user_col])), len(set(df_warm[item_col])), df_warm.shape[0]))
    print("cold\t{}\t{}\t{}".format(len(set(df_cold[user_col])), len(set(df_cold[item_col])), df_cold.shape[0]))

    """warm subset splitting"""
    # warm(interaction) -> emb/val/test
    n_warm_val = int(warm_split[1] * len(warm_idx))
    n_warm_test = int(warm_split[2] * len(warm_idx))
    n_warm_emb = len(warm_idx) - n_warm_val - n_warm_test

    np.random.shuffle(warm_idx)
    warm_emb_idx = warm_idx[:n_warm_emb]
    warm_val_idx = warm_idx[n_warm_emb:n_warm_emb + n_warm_val]
    warm_test_idx = warm_idx[-n_warm_test:]
    org_warm_emb_len = len(warm_emb_idx)


    # Move the val records whose user/item don't emerge in emb set into emb set.
    org_len = len(warm_val_idx)
    warm_emb_user_set = set(df.loc[warm_emb_idx, user_col])
    df_warm_val = df.loc[warm_val_idx]
    idx_to_move = df_warm_val[True ^ df_warm_val[user_col].isin(warm_emb_user_set)].index
    warm_val_idx = np.array(list(set(warm_val_idx.tolist()) - set(idx_to_move.tolist())), dtype=np.int64)
    warm_emb_idx = np.concatenate([warm_emb_idx, idx_to_move], axis=0)

    warm_emb_item_set = set(df.loc[warm_emb_idx, item_col])
    df_warm_val = df.loc[warm_val_idx]
    idx_to_move = df_warm_val[True ^ df_warm_val[item_col].isin(warm_emb_item_set)].index
    warm_val_idx = np.array(list(set(warm_val_idx.tolist()) - set(idx_to_move.tolist())), dtype=np.int64)
    warm_emb_idx = np.concatenate([warm_emb_idx, idx_to_move], axis=0)
    #timer.logging("Warm val splitting finished: {} -> {}".format(org_len, len(warm_val_idx)))

    # Move the test records whose user/item don't emerge in emb set into emb set.
    org_len = len(warm_test_idx)
    warm_emb_user_set = set(df.loc[warm_emb_idx, user_col])
    df_warm_test = df.loc[warm_test_idx]
    idx_to_move = df_warm_test[True ^ df_warm_test[user_col].isin(warm_emb_user_set)].index
    warm_test_idx = np.array(list(set(warm_test_idx.tolist()) - set(idx_to_move.tolist())), dtype=np.int64)
    warm_emb_idx = np.concatenate([warm_emb_idx, idx_to_move], axis=0)

    warm_emb_item_set = set(df.loc[warm_emb_idx, item_col])
    df_warm_test = df.loc[warm_test_idx]
    idx_to_move = df_warm_test[True ^ df_warm_test[item_col].isin(warm_emb_item_set)].index
    warm_test_idx = np.array(list(set(warm_test_idx.tolist()) - set(idx_to_move.tolist())))
    warm_emb_idx = np.concatenate([warm_emb_idx, idx_to_move], axis=0)
    #timer.logging("Warm test splitting finished: {} -> {}".format(org_len, len(warm_test_idx)))
    #timer.logging("Warm emb splitting finished: {} -> {}".format(org_warm_emb_len, len(warm_emb_idx)))

    # store warm df
    df_warm_emb = df.loc[warm_emb_idx]
    df_warm_val = df.loc[warm_val_idx]
    df_warm_test = df.loc[warm_test_idx]

    df_warm_emb.to_csv(os.path.join(store_path, 'warm_emb.csv'), index=False)
    df_warm_val.to_csv(os.path.join(store_path, 'warm_val.csv'), index=False)
    df_warm_test.to_csv(os.path.join(store_path, 'warm_test.csv'), index=False)
    #timer.logging("Store warm subset finished.")

    print('[warm]\tuser\titem\trecord')
    print('emb\t%d\t%d\t%d' %
        (len(set(df_warm_emb[user_col])), len(set(df_warm_emb[item_col])), len(warm_emb_idx)))
    print('val\t%d\t%d\t%d' %
        (len(set(df_warm_val[user_col])), len(set(df_warm_val[item_col])), len(warm_val_idx)))
    print('test\t%d\t%d\t%d' %
        (len(set(df_warm_test[user_col])), len(set(df_warm_test[item_col])), len(warm_test_idx)))
    """cold subset splitting"""
    # drop the records whose users don't emerge in the warm_emb set
    org_cold_len = len(cold_idx)
    warm_object = user_col if cold_object == 'item' else item_col
    warm_object_set = set(df.loc[warm_emb_idx, warm_object])
    df_cold = df.loc[cold_idx]
    cold_idx = df_cold[df_cold[warm_object].isin(warm_object_set)].index
    #timer.logging("cold: {} -> {}".format(org_cold_len, len(cold_idx)))

    # split cold val/test set by item ids
    df_cold = df.loc[cold_idx]
    cold_group = df_cold.groupby(by=cold_object_col)
    cold_group = np.array([g[1].index for g in cold_group], dtype=object)
    np.random.shuffle(cold_group)
    n_cold_val_group = int(cold_split[0] * len(cold_group))
    cold_val_idx = np.concatenate(cold_group[:n_cold_val_group].tolist(), axis=0)
    cold_test_idx = np.concatenate(cold_group[n_cold_val_group:].tolist(), axis=0)
    #timer.logging("Cold subset splitting finished.")

    # store cold df
    df_cold_val = df.loc[cold_val_idx]
    df_cold_test = df.loc[cold_test_idx]

    df_cold_val.to_csv(os.path.join(store_path, f'cold_{cold_object}_val.csv'), index=False)
    df_cold_test.to_csv(os.path.join(store_path, f'cold_{cold_object}_test.csv'), index=False)
    #timer.logging("Store cold subset finished.")

    print('[cold]\tuser\titem\trecord')
    print('val\t%d\t%d\t%d' %
        (len(set(df_cold_val[user_col])), len(set(df_cold_val[item_col])), len(cold_val_idx)))
    print('test\t%d\t%d\t%d' %
        (len(set(df_cold_test[user_col])), len(set(df_cold_test[item_col])), len(cold_test_idx)))

    df.to_csv(os.path.join(store_path, 'all.csv'), index=False)


def convert_rating_csv_to_line_txt(csv_path, txt_path=None, user_col="user", item_col='item'):
    """
    convert recommend rating csv file to line txt file for ranking task, not rating task
    
    [param] csv_path: str, path to the input CSV file
    [source format]: user,item,rating,timestamp
    [target format]: user_id item_id_1 item_id_2 ...  (separated by space)
    
    e.g.,
    0,31,5,978300760
    0,102,3,978300760
    0,110,4,978300760
    ->
    0 31 102 110
    1 ...
    """
    df = pd.read_csv(csv_path)
    user_group = df.groupby(by=user_col)
    txt_path = csv_path.replace('.csv', '.txt') if txt_path is None else txt_path
    with open(txt_path, 'w') as f:
        for user_id, group in user_group:
            item_list = group[item_col].tolist()
            line_text = str(user_id) + ' '
            for item_id in item_list:
                line_text += str(item_id) + ' '
            f.write(line_text.strip() + '\n')


def build_overall_test_valid_dataset(
        datadir="./data/CiteULike",  
        cold_object="item",
        user_col="user",
        item_col="item"
    ):
    """"
    build overall test/valid dataset for evaluation
    """
    # store path
    store_path = os.path.join(datadir)

    """read the data"""
    df_warm_val = pd.read_csv(os.path.join(store_path, 'warm_val.csv'))
    df_warm_test = pd.read_csv(os.path.join(store_path, 'warm_test.csv'))
    df_cold_val = pd.read_csv(os.path.join(store_path, f'cold_{cold_object}_val.csv'))
    df_cold_test = pd.read_csv(os.path.join(store_path, f'cold_{cold_object}_test.csv'))

    df_overall_val = pd.concat([df_warm_val, df_cold_val], ignore_index=True)
    df_overall_test = pd.concat([df_warm_test, df_cold_test], ignore_index=True)

    df_overall_val.to_csv(os.path.join(store_path, 'overall_val.csv'), index=False)
    df_overall_test.to_csv(os.path.join(store_path, 'overall_test.csv'), index=False)

    convert_rating_csv_to_line_txt(
        csv_path=os.path.join(store_path, 'overall_val.csv'),
        txt_path=os.path.join(store_path, 'overall_val.txt'),
        user_col=user_col,
        item_col=item_col
    )
    
    convert_rating_csv_to_line_txt(
        csv_path=os.path.join(store_path, 'overall_test.csv'),
        txt_path=os.path.join(store_path, 'overall_test.txt'),
        user_col=user_col,
        item_col=item_col
    )


def build_warm_and_cold_object_ids(
        datadir="./data/CiteULike",
        cold_object="item",
        user_col="user",
        item_col="item"
    ):
    """"
    get all warm and cold item ids for evaluation
    """
    # store path
    store_path = os.path.join(datadir)
    
    modes = ["warm", f"cold_{cold_object}"]
    for mode in modes:
        df_warm = pd.read_csv(os.path.join(store_path, f'{mode}_test.csv'))
        df_test = pd.read_csv(os.path.join(store_path, f'{mode}_val.csv'))
        # combine val and test set
        df_combined = pd.concat([df_warm, df_test], ignore_index=True)
        if cold_object == "item":
            cold_object_col = item_col
        else:
            cold_object_col = user_col
        items = df_combined[cold_object_col].unique().tolist()
        print(f'[{mode}] {cold_object} num: {len(items)}')

        item_ids = np.array(sorted(items))
        if mode == "warm":
            np.save(os.path.join(store_path, f'{mode}_{cold_object}_ids.npy'), item_ids)
        else:
            np.save(os.path.join(store_path, f'{mode}_ids.npy'), item_ids)
    
    df_train = pd.read_csv(os.path.join(store_path, 'warm_emb.csv'))
    train_items = df_train[cold_object_col].unique().tolist()
    # save train item ids
    np.save(os.path.join(store_path, f'train_{cold_object}_ids.npy'), np.array(sorted(train_items)))
    print(f'[train] {cold_object} num: {len(train_items)}')
    
    all_items = train_items + items
    print(f'[all] {cold_object} num: {len(set(all_items))}')  # == all unique items


def build_object_self_contrast(
    datadir="./data/CiteULike",  
    target_object="item",
    user_col="user",
    item_col='item',
    train_ratings=None,
    neg_ratio=0.7,
    patches=1,
    parallel_cores=4
):
    print(f"Building {target_object} self contrastive learning data...")
    
    # store path
    store_path = os.path.join(datadir)
    if train_ratings is None:
        train_ratings = pd.read_csv(os.path.join(store_path, 'warm_emb.csv'))
    
    if target_object == "item":    
        # get users interacted with same movie
        hist = train_ratings.groupby(item_col)[user_col].apply(list)
        unique_objects = train_ratings[item_col].unique()
    else:
        # get items interacted by same user
        hist = train_ratings.groupby(user_col)[item_col].apply(list)
        unique_objects = train_ratings[user_col].unique()
    
    if patches > 1:
        # parallel processing
        def process_one_patch(
            patch_id,
            patch_objects,
            hist,
            unique_objects,
            target_object,
            neg_ratio,
            store_path
        ):
            rows = []
            for object_id in patch_objects:
                overlap_dict = {}
                self_hist = set(hist[object_id])
                for other_object_id in hist.index:
                    if object_id == other_object_id:
                        continue
                    
                    # get other object history overlap
                    other_hist = hist[other_object_id]
                    overlap_objects = self_hist & set(other_hist)
                    overlap_dict[other_object_id] = len(overlap_objects)
                
                # sort by overlap count
                other_ids = torch.tensor(list(overlap_dict.keys()))
                overlaps  = torch.tensor(list(overlap_dict.values()))
                k = int((len(unique_objects) - 1) * neg_ratio)

                # get min overlap objects as negative samples
                neg_idx = torch.topk(
                    overlaps,
                    k=k,
                    largest=False,
                    sorted=False
                ).indices
                neg_samples = other_ids[neg_idx]
                
                # concat results
                rows.append({
                    target_object + '_id': object_id,
                    'neg_' + target_object + '_ids': neg_samples.tolist()
                })
            
            df_contrast = pd.DataFrame(rows)
            df_contrast.to_pickle(
                os.path.join(store_path, f'{target_object}_self_contrast_patch_{patch_id}.pkl')
            )
        
        # save results every patch_size objects to reduce memory usage
        n = len(unique_objects)
        processes = []
        patch_size = len(unique_objects) // max(1, patches)
        remain_size = len(unique_objects) % patches
        if remain_size > 0:
            patches += 1
        parallel_steps = patches // parallel_cores + 1
        step = 1
        for patch_id in range(patches):
            start = patch_id * patch_size
            end = min((patch_id + 1) * patch_size, n)
            if start >= end:
                break

            patch_objects = unique_objects[start:end]

            p = Process(
                target=process_one_patch,
                args=(
                    patch_id,
                    patch_objects,
                    hist,
                    unique_objects,
                    target_object,
                    neg_ratio,
                    store_path
                )
            )
            p.start()
            processes.append(p)

            if len(processes) >= parallel_cores or (patch_id + 1) == patches:
                for p in processes:
                    p.join()
                processes = []
                print(f"Finished step {step} / {parallel_steps}")
                step += 1
    else:
        # one core, one process
        rows = []
        for object_id in tqdm.tqdm(unique_objects):
            overlap_dict = {}
            self_hist = set(hist[object_id])
            for other_object_id in hist.index:
                if object_id == other_object_id:
                    continue
                
                # get other object history overlap
                other_hist = hist[other_object_id]
                overlap_objects = self_hist & set(other_hist)
                overlap_dict[other_object_id] = len(overlap_objects)
            
            # sort by overlap count
            other_ids = torch.tensor(list(overlap_dict.keys()))
            overlaps  = torch.tensor(list(overlap_dict.values()))
            k = int((len(unique_objects) - 1) * neg_ratio)

            # get min overlap objects as negative samples
            neg_idx = torch.topk(
                overlaps,
                k=k,
                largest=False,
                sorted=False
            ).indices
            neg_samples = other_ids[neg_idx]
            
            # concat results
            rows.append({
                target_object + '_id': object_id,
                'neg_' + target_object + '_ids': neg_samples.numpy()
            })
        
        df_contrast = pd.DataFrame(rows)
        df_contrast.to_pickle(os.path.join(store_path, f'{target_object}_self_contrast.pkl'))


def build_train_neg_samples_for_each_user(
    datadir="./data/CiteULike",  
    user_col="user",
    item_col='item',
    train_ratings=None,
    neg_samples=1024
):
    print("Building negative samples for each user...")
    
    # store path
    store_path = os.path.join(datadir)
    if train_ratings is None:
        train_ratings = pd.read_csv(os.path.join(store_path, 'warm_emb.csv'))
    
    # get positive items for each user
    train_user_pos = train_ratings.groupby(user_col)[item_col]
    unique_train_users = train_ratings[user_col].unique()
    
    # get all items in training set, exclude cold items
    all_train_items = set(train_ratings[item_col].unique().tolist())
    
    rows = []
    for user_id in tqdm.tqdm(unique_train_users):
        pos_items = set(train_user_pos.get_group(user_id).tolist())
        neg_items = list(all_train_items - pos_items)
        
        # sample negative items
        if len(neg_items) >= neg_samples:
            neg_items = random.sample(neg_items, neg_samples)
        else:
            neg_items = random.choices(neg_items, k=neg_samples)
        # concat results
        rows.append({
            'user_id': user_id,
            'neg_item_ids': np.array(neg_items)
        })
    
    df_neg = pd.DataFrame(rows)
    df_neg.to_pickle(os.path.join(store_path, f'user_pos_neg_samples_each_user.pkl'))


def build_train_neg_samples_for_each_rating(
    datadir="./data/CiteULike",  
    user_col="user",
    item_col='item',
    train_ratings=None,
    neg_samples=512,
    patches=1,
    parallel_cores=4
):
    print("Building negative samples for each rating...")
    
    # store path
    store_path = os.path.join(datadir)
    if train_ratings is None:
        train_ratings = pd.read_csv(os.path.join(store_path, 'warm_emb.csv'))
    
    # get positive items for each user
    train_user_pos = train_ratings.groupby(user_col)[item_col]
    
    # get all items in training set, exclude cold items
    all_train_items = set(train_ratings[item_col].unique().tolist())
    
    if patches > 1:
        def process_one_patch(
            patch_id,
            patch_df,
            user_col,
            item_col,
            all_train_items,
            train_user_pos,
            neg_samples,
            store_path
        ):
            rows = []

            for _, row in patch_df.iterrows():
                pos_items = train_user_pos.get_group(row[user_col]).tolist()
                neg_items = list(all_train_items - set(pos_items))

                if len(neg_items) >= neg_samples:
                    neg_items = random.sample(neg_items, neg_samples)
                else:
                    neg_items = random.choices(neg_items, k=neg_samples)

                rows.append({
                    'user_id': row[user_col],
                    'pos_item_id': row[item_col],
                    'neg_item_ids': np.array(neg_items, dtype=np.int32)  # instead of int64 to save space
                })

            df_neg = pd.DataFrame(rows)
            df_neg.to_pickle(
                os.path.join(store_path, f'user_pos_neg_samples_each_rating_patch_{patch_id}.pkl')
            )
        
        # save results every patch_size ratings to reduce memory usage
        n = len(train_ratings)
        processes = []
        patch_size = len(train_ratings) // max(1, patches)
        remain_size = len(train_ratings) % patches
        if remain_size > 0:
            patches += 1
        parallel_steps = patches // parallel_cores + 1
        step = 1
        for patch_id in range(patches):
            start = patch_id * patch_size
            end = min((patch_id + 1) * patch_size, n)
            if start >= end:
                break

            patch_df = train_ratings.iloc[start:end]

            p = Process(
                target=process_one_patch,
                args=(
                    patch_id,
                    patch_df,
                    user_col,
                    item_col,
                    all_train_items,
                    train_user_pos,
                    neg_samples,
                    store_path
                )
            )
            processes.append(p)

            if len(processes) % parallel_cores == 0:
                # start parallel processes
                for proc in processes:
                    proc.start()
                # wait for all to finish
                for proc in processes:
                    proc.join()
                processes = []
                print(f"Completed parallel step {step}/{parallel_steps}")
                step += 1
        
        for proc in processes:
            proc.start()
        for proc in processes:
            proc.join()
        print("Completed all parallel patches.")
        
    else:
        rows = []
        for _, row in tqdm.tqdm(train_ratings.iterrows()):
            pos_items = train_user_pos.get_group(row[user_col]).tolist()
            neg_items = list(all_train_items - set(pos_items))
            
            # sample negative items
            if len(neg_items) >= neg_samples:
                neg_items = random.sample(neg_items, neg_samples)
            else:
                neg_items = random.choices(neg_items, k=neg_samples)
            # concat results
            rows.append({
                'user_id': row[user_col],
                'pos_item_id': row[item_col],
                'neg_item_ids': np.array(neg_items)
            })
        
        df_neg = pd.DataFrame(rows)
        df_neg.to_pickle(os.path.join(store_path, f'user_pos_neg_samples_each_rating.pkl'))


def build_ccfcrec_neg_users(
    datadir="./data/CiteULike",
    user_col="user",
    item_col='item',
    train_rating=None,
):
    print("Building negative users for training data...")
    
    if train_rating is None:
        train_rating = pd.read_csv(os.path.join(datadir, 'warm_emb.csv'))
        
    all_users = set(train_rating[user_col].unique().tolist())
    user_hist = train_rating.groupby(user_col)[item_col].apply(list)
    item_hist = train_rating.groupby(item_col)[user_col].apply(list)
    train_rating['neg_user'] = -1
    index = 0
    for user_id in tqdm.tqdm(all_users):
        for i, pos_item_id in enumerate(user_hist[user_id]):
            neg_users_list = list(all_users - set(item_hist[pos_item_id]))
            # sample one negative user
            neg_user_id = random.sample(neg_users_list, 1)[0]
            # update original train_rating
            train_rating.loc[index, 'neg_user'] = neg_user_id
            index += 1
    
    # save updated train_rating
    train_rating.to_csv(os.path.join(datadir, 'warm_emb_with_neg_users.csv'), index=False)
    convert_rating_csv_to_line_txt(
        csv_path=os.path.join(datadir, 'warm_emb_with_neg_users.csv'),
        user_col=user_col,
        item_col=item_col
    )


def rebuild_user_item_ids(
    datadir="./CiteULike", 
    cold_object="item",
    user_col="user",
    item_col='item',
    has_attr=True
):
    # rebuild user and item ids to make them continuous from 0 to N-1
    print("Rebuilding user and item ids...")
    
    store_path = os.path.join(datadir)
    
    warm_data = pd.read_csv(os.path.join(store_path, 'warm_emb_with_neg_users.csv'))
    warm_test = pd.read_csv(os.path.join(store_path, 'warm_test.csv'))
    warm_val = pd.read_csv(os.path.join(store_path, 'warm_val.csv'))
    overall_test = pd.read_csv(os.path.join(store_path, 'overall_test.csv'))
    overall_val = pd.read_csv(os.path.join(store_path, 'overall_val.csv'))
    cold_test = pd.read_csv(os.path.join(store_path, 'cold_item_test.csv'))
    cold_val = pd.read_csv(os.path.join(store_path, 'cold_item_val.csv'))
    warm_data_not_neg = pd.read_csv(os.path.join(store_path, 'warm_emb.csv'))
    if has_attr:
        attr = pd.read_pickle(os.path.join(datadir, 'processed_item_attr.pkl'))
    
    new_all_ratings = pd.concat([warm_data, warm_test, warm_val, overall_test, overall_val, cold_test, cold_val, warm_data_not_neg], ignore_index=True)
    new_user_ids_mapping = {old_id: new_id for new_id, old_id in enumerate(new_all_ratings['reviewerID'].unique())}
    new_item_ids_mapping = {old_id: new_id for new_id, old_id in enumerate(new_all_ratings['asin'].unique())}
    
    warm_data[user_col] = warm_data[user_col].map(new_user_ids_mapping)
    warm_data['neg_user'] = warm_data['neg_user'].map(new_user_ids_mapping)
    warm_test[user_col] = warm_test[user_col].map(new_user_ids_mapping)
    warm_val[user_col] = warm_val[user_col].map(new_user_ids_mapping)
    overall_test[user_col] = overall_test[user_col].map(new_user_ids_mapping)
    overall_val[user_col] = overall_val[user_col].map(new_user_ids_mapping)
    cold_test[user_col] = cold_test[user_col].map(new_user_ids_mapping)
    cold_val[user_col] = cold_val[user_col].map(new_user_ids_mapping)
    warm_data_not_neg[user_col] = warm_data_not_neg[user_col].map(new_user_ids_mapping)

    warm_data[item_col] = warm_data[item_col].map(new_item_ids_mapping)
    warm_test[item_col] = warm_test[item_col].map(new_item_ids_mapping)
    warm_val[item_col] = warm_val[item_col].map(new_item_ids_mapping)
    overall_test[item_col] = overall_test[item_col].map(new_item_ids_mapping)
    overall_val[item_col] = overall_val[item_col].map(new_item_ids_mapping)
    cold_test[item_col] = cold_test[item_col].map(new_item_ids_mapping)
    cold_val[item_col] = cold_val[item_col].map(new_item_ids_mapping)
    warm_data_not_neg[item_col] = warm_data_not_neg[item_col].map(new_item_ids_mapping)
    if has_attr:
        attr[item_col] = attr[item_col].map(new_item_ids_mapping)
        attr.to_pickle(f'{datadir}/processed_item_attr.pkl')

    # save back
    warm_data.to_csv(f'{datadir}/warm_emb_with_neg_users.csv', index=False)
    warm_test.to_csv(f'{datadir}/warm_test.csv', index=False)
    warm_val.to_csv(f'{datadir}/warm_val.csv', index=False)
    overall_test.to_csv(f'{datadir}/overall_test.csv', index=False)
    overall_val.to_csv(f'{datadir}/overall_val.csv', index=False)
    cold_test.to_csv(f'{datadir}/cold_item_test.csv', index=False)
    cold_val.to_csv(f'{datadir}/cold_item_val.csv', index=False)
    warm_data_not_neg.to_csv(f'{datadir}/warm_emb.csv', index=False)
    
    # convert to line txt
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/warm_emb.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/warm_test.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/warm_val.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/cold_{cold_object}_test.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/cold_{cold_object}_val.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/overall_test.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/overall_val.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/warm_emb_with_neg_users.csv', user_col=user_col, item_col=item_col)
    
    # rebuild warm and cold object ids
    build_warm_and_cold_object_ids(datadir=datadir, cold_object=cold_object, user_col=user_col, item_col=item_col)
        

def build_all_items_freq(train_path, valid_path, test_path, item_freq_scale_method="normalize", dataset_name='baby', suffix='2'):
    """
    source dataset format: user_id item_id_1 item_id_2 ...  (separated by space)
    """
    _, train_item_set, _, train_item_freq, _ = read_rec_data(data_path=train_path)
    _, valid_item_set, _, valid_item_freq, _ = read_rec_data(data_path=valid_path)
    _, test_item_set, _, test_item_freq, _ = read_rec_data(data_path=test_path)
    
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
    
    # save results
    save_items_freq(
        all_item_freq=all_item_freq,
        item_freq_scale_method=item_freq_scale_method,
        dataset_name=dataset_name,
        suffix=suffix
    )

        
def build_cold_start_dataset_pipeline(
    datadir="./CiteULike", 
    rating_csv="all", 
    cold_object="item",
    user_col="user",
    item_col='item',
    warm_ratio=0.8, 
    warm_split=[0.8, 0.1, 0.1], 
    cold_split=[0.5, 0.5],
    neg_ratio=0.3,
    neg_sample_mode='per_rating',  # or 'per_user'
    neg_samples=512,  # recommended 2048 for 'per_user', 512 for 'per_rating'
    parallel_patches=1,
    parallel_cores=4
):
    # split dataset
    print("Splitting dataset into warm and cold subsets...")
    split_dataset_to_warm_and_cold_task(
        datadir=datadir,
        dataset=rating_csv,
        cold_object=cold_object,
        user_col=user_col,
        item_col=item_col,
        warm_ratio=warm_ratio,
        warm_split=warm_split,
        cold_split=cold_split
    )

    # convert csv to line txt to adapt my training architecture
    print("Converting rating CSV files to line TXT files...")
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/warm_emb.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/warm_test.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/warm_val.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/cold_{cold_object}_test.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/cold_{cold_object}_val.csv', user_col=user_col, item_col=item_col)
    
    # for end-to-end evaluation
    print("Building overall test/valid datasets...")
    build_overall_test_valid_dataset(datadir=datadir, cold_object=cold_object, user_col=user_col, item_col=item_col)
    print("Building warm and cold object ids...")
    build_warm_and_cold_object_ids(datadir=datadir, cold_object=cold_object, user_col=user_col, item_col=item_col)
    
    # # # rebuild user and item ids to make them continuous
    # # rebuild_user_item_ids(
    # #     datadir=datadir,
    # #     cold_object=cold_object,
    # #     user_col=user_col,
    # #     item_col=item_col
    # # )
    
    # build object self contrastive learning data
    train_ratings = pd.read_csv(os.path.join(datadir, 'warm_emb.csv'))
    build_object_self_contrast(
        datadir=datadir,
        target_object="item",
        user_col=user_col,
        item_col=item_col,
        train_ratings=train_ratings,
        neg_ratio=neg_ratio,
        patches=1  # not parallel for item self-contrastive
    )

    build_object_self_contrast(
        datadir=datadir,
        target_object="user",
        user_col=user_col,
        item_col=item_col,
        train_ratings=train_ratings,
        neg_ratio=neg_ratio,
        patches=parallel_patches,
        parallel_cores=parallel_cores
    )
    
    build_ccfcrec_neg_users(
        datadir=datadir,
        user_col=user_col,
        item_col=item_col,
        train_rating=train_ratings
    )
    
    if neg_sample_mode == 'per_rating':
        build_train_neg_samples_for_each_rating(
            datadir=datadir,
            user_col=user_col,
            item_col=item_col,
            train_ratings=train_ratings,
            neg_samples=neg_samples,
            patches=parallel_patches,
            parallel_cores=parallel_cores
        )
    else:
        build_train_neg_samples_for_each_user(
            datadir=datadir,
            user_col=user_col,
            item_col=item_col,
            train_ratings=train_ratings,
            neg_samples=neg_samples
        )
    
    if cold_object == "item":
        dataset_info = check_rec_dataset(train_path=f'{datadir}/warm_emb.txt', valid_path=f'{datadir}/cold_item_val.txt', test_path=f'{datadir}/cold_item_test.txt', task='cold-item-start')
        print("Dataset info:", dataset_info)


def build_cold_start_dataset_pipeline_parallel(
    datadir="./CiteULike", 
    rating_csv="all", 
    cold_object="item",
    user_col="user",
    item_col='item',
    warm_ratio=0.8, 
    warm_split=[0.8, 0.1, 0.1], 
    cold_split=[0.5, 0.5],
    neg_ratio=0.3,
    neg_sample_mode='per_rating',  # or 'per_user'
    neg_samples=512  # recommended 2048 for 'per_user', 512 for 'per_rating'
):
    # split dataset
    print("Splitting dataset into warm and cold subsets...")
    split_dataset_to_warm_and_cold_task(
        datadir=datadir,
        dataset=rating_csv,
        cold_object=cold_object,
        user_col=user_col,
        item_col=item_col,
        warm_ratio=warm_ratio,
        warm_split=warm_split,
        cold_split=cold_split
    )

    # convert csv to line txt to adapt my training architecture
    print("Converting rating CSV files to line TXT files...")
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/warm_emb.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/warm_test.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/warm_val.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/cold_{cold_object}_test.csv', user_col=user_col, item_col=item_col)
    convert_rating_csv_to_line_txt(csv_path=f'{datadir}/cold_{cold_object}_val.csv', user_col=user_col, item_col=item_col)
    
    # for end-to-end evaluation
    print("Building overall test/valid datasets...")
    build_overall_test_valid_dataset(datadir=datadir, cold_object=cold_object, user_col=user_col, item_col=item_col)
    print("Building warm and cold object ids...")
    build_warm_and_cold_object_ids(datadir=datadir, cold_object=cold_object, user_col=user_col, item_col=item_col)
        
    # rebuild user and item ids to make them continuous
    # rebuild_user_item_ids(
    #     datadir=datadir,
    #     cold_object=cold_object,
    #     user_col=user_col,
    #     item_col=item_col
    # )
    
    # build object self contrastive learning data
    train_ratings = pd.read_csv(os.path.join(datadir, 'warm_emb.csv'))
    p_item = Process(
        target=build_object_self_contrast,
        kwargs=dict(
            datadir=datadir,
            target_object="item",
            user_col=user_col,
            item_col=item_col,
            train_ratings=train_ratings,
            neg_ratio=neg_ratio
        )
    )

    p_user = Process(
        target=build_object_self_contrast,
        kwargs=dict(
            datadir=datadir,
            target_object="user",
            user_col=user_col,
            item_col=item_col,
            train_ratings=train_ratings,
            neg_ratio=neg_ratio
        )
    )
    
    p_item.start()
    p_user.start()
    p_item.join()
    p_user.join()
    
    p_neg_user = Process(
        target=build_ccfcrec_neg_users,
        kwargs=dict(
            datadir=datadir,
            user_col=user_col,
            item_col=item_col,
            train_rating=train_ratings
        )
    )
    
    p_neg_user.start()
    p_neg_user.join()
    
    if neg_sample_mode == 'per_rating':
        p_neg = Process(
            target=build_train_neg_samples_for_each_rating,
            kwargs=dict(
                datadir=datadir,
                user_col=user_col,
                item_col=item_col,
                train_ratings=train_ratings,
                neg_samples=neg_samples
            )
        )
    else:
        p_neg = Process(
            target=build_train_neg_samples_for_each_user,
            kwargs=dict(
                datadir=datadir,
                user_col=user_col,
                item_col=item_col,
                train_ratings=train_ratings,
                neg_samples=neg_samples
            )
        )

    p_neg.start()
    p_neg.join()
    
    if cold_object == "item":
        dataset_info = check_rec_dataset(train_path=f'{datadir}/warm_emb.txt', valid_path=f'{datadir}/cold_item_val.txt', test_path=f'{datadir}/cold_item_test.txt', task='cold-item-start')
        print("Dataset info:", dataset_info)
