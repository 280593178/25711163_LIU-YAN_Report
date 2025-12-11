import pytorch_lightning as pl
from .simple_net import SimpleNet

class MInterface(pl.LightningModule):
    def __init__(self, model_name: str = 'simple_net', **kargs):
        super().__init__()
        self.save_hyperparameters()
        self.model_name = model_name
        self.model = SimpleNet(**kargs)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        loss = self.model.training_step(batch, batch_idx)
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.model.validation_step(batch, batch_idx)
        self.log('val_loss', loss)
        return loss
    
    def test_step(self, batch, batch_idx):
        loss = self.model.test_step(batch, batch_idx)
        self.log('test_loss', loss)
        return loss

    def configure_optimizers(self):
        return self.model.configure_optimizers()