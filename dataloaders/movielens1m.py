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
    ColdItemStartEndToEndDataLoader,
    BackBoneBPRLossEvalDataset
)


class MovieLens1MBackboneDataset(BackboneDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    


class MovieLens1MBackboneDataLoader(ColdItemStartDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class MovieLens1MBackboneBPRLossEvalDataset(BackBoneBPRLossEvalDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        

class MovieLens1MBackboneBPRDataset(BackBoneBPRDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        
class MovieLens1MBackboneBPRDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class MovieLens1MEndToEndDataset(WarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class MovieLens1MEndToEndDataLoader(EndToEndDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class MovieLens1MGraphDataset(GraphDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    
        
        
class MovieLens1MGraphDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)
    
    
class MovieLens1MCFDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=None, **kwargs)


class MovieLens1MCFDataset(MultiModalDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class MovieLens1MWarmColdEndToEndForColdItemStartDataset(WarmColdEndToEndForColdItemStartDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class MovieLens1MWarmColdEndToEndForColdItemStartDataLoader(ColdItemStartEndToEndDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class MovieLens1MBackboneEndToEndDataset(BackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)  


class MovieLens1MBackboneEndToEndDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class MovieLens1MRLEndToEndDataset(RLBackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    


class MovieLens1MRLEndToEndDataLoader(RLDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class MovieLens1MEndtoEndSelfContrastDataset(WarmColdEndtoEndSelfContrastDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class MovieLens1MSelfContrastDataLoader(SelfContrastDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)

