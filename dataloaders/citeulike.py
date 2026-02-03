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
    BackBoneBPRLossEvalDataset,
    WarmColdEndToEndForColdItemStartIdsDataset,
    WarmColdEndToEndForColdItemStartAndItemHistDataset,
    ItemHistBPRDataLoader
)


class CiteULikeBackboneDataset(BackboneDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    


class CiteULikeBackboneDataLoader(ColdItemStartDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class CiteULikeBackboneBPRDataset(BackBoneBPRDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        
class CiteULikeBackboneBPRLossEvalDataset(BackBoneBPRLossEvalDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        
class CiteULikeBackboneBPRDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class CiteULikeEndToEndDataset(WarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class CiteULikeEndToEndDataLoader(EndToEndDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class CiteULikeGraphDataset(GraphDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    
        
        
class CiteULikeGraphDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)
    
    
class CiteULikeCFDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=None, **kwargs)


class CiteULikeCFDataset(MultiModalDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class CiteULikeWarmColdEndToEndForColdItemStartDataset(WarmColdEndToEndForColdItemStartDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class CiteULikeWarmColdEndToEndForColdItemStartDataLoader(ColdItemStartEndToEndDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class CiteULikeBackboneEndToEndDataset(BackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)  


class CiteULikeBackboneEndToEndDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)


class CiteULikeRLEndToEndDataset(RLBackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)    


class CiteULikeRLEndToEndDataLoader(RLDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)
  
        
class CiteULikeEndtoEndSelfContrastDataset(WarmColdEndtoEndSelfContrastDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class CiteULikeSelfContrastDataLoader(SelfContrastDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)
        

class CiteULikeWarmColdEndToEndForColdItemStartIdsDataset(WarmColdEndToEndForColdItemStartIdsDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        
class CiteULikeWarmColdEndToEndForColdItemStartAndItemHistDataset(WarmColdEndToEndForColdItemStartAndItemHistDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class CiteULikeItemHistBPRDataLoader(ItemHistBPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)
