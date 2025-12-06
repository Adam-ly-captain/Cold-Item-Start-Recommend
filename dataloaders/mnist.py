from .base import BaseDataset, BaseCollator, BaseDataLoader
from torchvision import datasets, transforms
import torch


class MNISTDataset(BaseDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)

        self.data_path = kwargs.get("root_data_path", "./data")
        self.data = self.load_data()

    def load_data(self):
        transform = transforms.ToTensor()  # 将图片转为 [0,1] 的Tensor
        
        if self.dataset_type == 'train':
            train_dataset = datasets.MNIST(
                root="./data",
                train=True,
                transform=transform,
                download=False
            )
            train_dataset.data = train_dataset.data.float() / 255.0  # 归一化到 [0,1]
            return train_dataset
        else:
            test_dataset = datasets.MNIST(
                root=self.data_path,
                train=False,
                transform=transform,
                download=False
            )
            test_dataset.data = test_dataset.data.float() / 255.0  # 归一化到 [0,1]
            return test_dataset
    
    def __getitem__(self, index):
        return self.data.data[index], self.data.targets[index]
    
    def __len__(self):
        return len(self.data)
    
    
class MNISTDataLoader(BaseDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn, **kwargs)
