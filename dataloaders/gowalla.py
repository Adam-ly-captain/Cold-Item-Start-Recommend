from .base import GraphDataset, BPRDataLoader, MultiModalDataset


class GowallaGraphDataset(GraphDataset):
    def __init__(self, task='cf', dataset_type='train', **kwargs):
        super().__init__(task=task, dataset_type=dataset_type, **kwargs)    
    
    
class GowallaDataLoader(BPRDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=None, **kwargs)


class GowallaCFDataset(MultiModalDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
