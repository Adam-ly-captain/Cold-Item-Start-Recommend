from .base import BackboneDataset, WarmColdEndToEndDataset, BackBoneBPRDataset, GraphDataset, ColdStartItemCollator, BPRDataLoader, ColdItemStartDataLoader


class BabyBackboneDataset(BackboneDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    


class BabyBackboneDataLoader(ColdItemStartDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn or ColdStartItemCollator(dataset.get_dataset_type()), **kwargs)


class BabyBackboneBPRDataset(BackBoneBPRDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        
class BabyBackboneBPRDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class BabyEndToEndDataset(WarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class BabyEndToEndDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class BabyGraphDataset(GraphDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    
        
        
class BabyGraphDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)
    