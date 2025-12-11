import pytorch_lightning as pl
from .mnist_data import MNISTData

class DInterface(pl.LightningDataModule):
    def __init__(self, dataset_name: str = 'mnist', **kargs):
        super().__init__()
        self.dataset_name = dataset_name
        self.data_module = MNISTData(**kargs)

    def setup(self, stage: str = None):
        self.data_module.setup(stage)

    def train_dataloader(self):
        return self.data_module.train_dataloader()

    def val_dataloader(self):
        return self.data_module.val_dataloader()

    def test_dataloader(self):
        return self.data_module.test_dataloader()