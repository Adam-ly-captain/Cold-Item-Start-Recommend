from .base import (
    BackboneDataset, 
    WarmColdEndToEndDataset, 
    BackBoneBPRDataset, 
    GraphDataset, 
    RLBackBoneWarmColdEndToEndDataset, 
    BPRDataLoader, 
    ColdItemStartDataLoader, 
    MultiModalDataset, 
    RLDataLoader, 
    EndToEndDataLoader, 
    WarmColdEndtoEndSelfContrastDataset, 
    SelfContrastDataLoader,
    WarmColdEndToEndForColdItemStartDataset,
    BackBoneWarmColdEndToEndDataset,
    ColdItemStartEndToEndDataLoader
)


class Movielens20MBackboneDataset(BackboneDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    


class Movielens20MBackboneDataLoader(ColdItemStartDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class Movielens20MBackboneBPRDataset(BackBoneBPRDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        
class Movielens20MBackboneBPRDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class Movielens20MEndToEndDataset(WarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class Movielens20MEndToEndDataLoader(EndToEndDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class Movielens20MGraphDataset(GraphDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    
        
        
class Movielens20MGraphDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)
    
    
class Movielens20MCFDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=None, **kwargs)


class Movielens20MCFDataset(MultiModalDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class Movielens20MWarmColdEndToEndForColdItemStartDataset(WarmColdEndToEndForColdItemStartDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class Movielens20MWarmColdEndToEndForColdItemStartDataLoader(ColdItemStartEndToEndDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class Movielens20MBackboneEndToEndDataset(BackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)  


class Movielens20MBackboneEndToEndDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class Movielens20MRLEndToEndDataset(RLBackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    


class Movielens20MRLEndToEndDataLoader(RLDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class Movielens20MEndtoEndSelfContrastDataset(WarmColdEndtoEndSelfContrastDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class Movielens20MSelfContrastDataLoader(SelfContrastDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)

