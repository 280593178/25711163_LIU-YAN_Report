import pytorch_lightning as pl
from argparse import ArgumentParser
from data import DInterface
from model import MInterface

def main():
    # Set random seed for reproducibility
    pl.seed_everything(1234)

    # 1. Define command line arguments
    parser = ArgumentParser()
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--hidden_dim', default=128, type=int)
    parser.add_argument('--learning_rate', default=1e-3, type=float)
    parser.add_argument('--max_epochs', default=3, type=int)
    
    args = parser.parse_args()

    # 2. Initialize DataModule and Model
    data_module = DInterface(**vars(args))
    model = MInterface(**vars(args))

    # 3. Initialize Trainer
    trainer = pl.Trainer(
        max_epochs=args.max_epochs, 
        accelerator='auto', 
        devices=1,
        logger=False,
        enable_checkpointing=False 
    )

    # 4. Start Training
    print("=== Start Training ===")
    trainer.fit(model, data_module)
    
    # 5. Start Testing
    print("=== Start Testing ===")
    trainer.test(model, data_module)

if __name__ == '__main__':
    main()