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


class VideoGamesBackboneDataset(BackboneDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    


class VideoGamesBackboneDataLoader(ColdItemStartDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class VideoGamesBackboneBPRDataset(BackBoneBPRDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        
class VideoGamesBackboneBPRDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class VideoGamesEndToEndDataset(WarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class VideoGamesEndToEndDataLoader(EndToEndDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class VideoGamesGraphDataset(GraphDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    
        
        
class VideoGamesGraphDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)
    
    
class VideoGamesCFDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=None, **kwargs)


class VideoGamesCFDataset(MultiModalDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class VideoGamesWarmColdEndToEndForColdItemStartDataset(WarmColdEndToEndForColdItemStartDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class VideoGamesWarmColdEndToEndForColdItemStartDataLoader(ColdItemStartEndToEndDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class VideoGamesBackboneEndToEndDataset(BackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)  


class VideoGamesBackboneEndToEndDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)
        

class VideoGamesRLEndToEndDataset(RLBackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    


class VideoGamesRLEndToEndDataLoader(RLDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)

class VideoGamesEndtoEndSelfContrastDataset(WarmColdEndtoEndSelfContrastDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class VideoGamesSelfContrastDataLoader(SelfContrastDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)
        