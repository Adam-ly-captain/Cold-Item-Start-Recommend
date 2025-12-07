import argparse

from utils.logger import Logger
from utils.parser import ConfigParser
from utils.seed import seed_everything, seed_worker
import models as model_zoo
import dataloaders as dataloader_zoo
import trainer as trainer_zoo
import copy


def log(message):
    Logger().log(message)
    

def init_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./config/', help='The config directory.')
    parser.add_argument('--mode', type=str, default='train', help='The mode to run, including: [train, test, inference]')
    parser.add_argument('--dataset', type=str, default='baby', help='The dataset to use. Available datasets: [baby, gowalla]')
    parser.add_argument('--tensorboard', action='store_true', help='Whether to enable tensorboard logging.')
    parser.add_argument('--model', type=str, default='mdcvae', help='The model to use. Available models: [lightgcn, mdcvae]')
    parser.add_argument('--task', type=str, default='cf', help='Options: [cf, cf_graph, cold_item_start, both], `both` means cf model is backbone to be trained')
    parser.add_argument('--pretrained', action='store_true', help='Whether to use pretrained model.')
    parser.add_argument('--gpu', type=int, default=0, help='The gpu index, -1 for cpu')
    args = vars(parser.parse_args())

    parser = ConfigParser(config_path=args['config'])
    logger_config = parser.get_log_config()
    model_config = parser.get_model_config(model_name=args['model'])
    dataset_config = parser.get_dataset_config(dataset_name=args['dataset'])
    Logger(filepath=logger_config.get("path", "./logs/"))
    args["log_dir"] = logger_config.get("path", "./logs/")
    generator = seed_everything(seed=model_config.get("seed", 2025))
    if model_config['device'] == "cuda":
        model_config['device'] = f"cuda:{args['gpu']}"
    if dataset_config['device'] == "cuda":
        dataset_config['device'] = f"cuda:{args['gpu']}"
    return args, model_config, dataset_config, generator


if __name__ == "__main__":
    args, model_config, dataset_config, generator = init_args()
    
    dataset_class = getattr(dataloader_zoo, dataset_config.get(f"{args['task']}_dataset_class_name"))
    loader_class = getattr(dataloader_zoo, dataset_config.get(f"{args['task']}_loader_class_name"))

    train_dataset = dataset_class(dataset_type='train', **dataset_config)
    train_loader = loader_class(
        task=args['task'],
        dataset=train_dataset,
        batch_size=model_config.get("batch_size", 32),
        num_workers=model_config.get("num_workers", 4),
        shuffle=True,
        generator=generator,
        worker_init_fn=seed_worker,
        **dataset_config
    )
    train_loader.log("Training data loader initialized. Number of records: {}".format(len(train_loader.dataset)))
    
    # init pytorch valid and test dataset
    dataset_version = dataset_config.get("dataset_version", 2)
    if dataset_version == 1:
        valid_dataset = dataset_class(dataset_type='valid', **dataset_config)
        test_dataset = dataset_class(dataset_type='test', **dataset_config)
    elif dataset_version == 2:
        # train dataset includes train data, valid data and test data
        if dataset_config.get("valid_dataset", True):
            valid_dataset = copy.deepcopy(train_dataset)
            valid_dataset.switch2valid()
        else:
            valid_dataset = None
        test_dataset = copy.deepcopy(train_dataset)
        test_dataset.switch2test()
    else:
        raise ValueError(f"Unsupported dataset_version: {dataset_version}")
    
    if valid_dataset:
        valid_loader = loader_class(
            task=args['task'],
            dataset=valid_dataset,
            batch_size=model_config.get("batch_size", 32),
            num_workers=model_config.get("num_workers", 4),
            shuffle=True,
            generator=generator,
            worker_init_fn=seed_worker,
            **dataset_config
        )
        valid_loader.log("Valid data loader initialized. Number of records: {}".format(len(valid_loader.dataset)))
    else:
        valid_loader = None
        
    test_loader = loader_class(
        task=args['task'],
        dataset=test_dataset, 
        batch_size=model_config.get("test_batch_size", model_config.get("batch_size", 32)),
        num_workers=model_config.get("num_workers", 4),
        shuffle=False,
        generator=generator,
        worker_init_fn=seed_worker,
        **dataset_config
    )
    test_loader.log("Test data loader initialized. Number of records: {}".format(len(test_loader.dataset)))

    # init model instance
    models = []
    if isinstance(model_config.get("model_class_name"), list):
        # exist more than two models to train in the same trainer
        for i, model_class_name in enumerate(model_config.get("model_class_name")):
            model_class = getattr(model_zoo, model_class_name)
            model = model_class(args['model'], dataset_config=dataset_config | train_loader.get_dataset_config(), **model_config)
            models.append(model)
    else:
        model_class = getattr(model_zoo, model_config.get("model_class_name"))
        model = model_class(args['model'], dataset_config=dataset_config | train_loader.get_dataset_config(), model_config=model_config, **args)
        models.append(model)

    trainer_class = getattr(trainer_zoo, model_config.get("trainer_class_name"))
    trainer = trainer_class(
        models=models,
        train_loader=train_loader, 
        valid_loader=valid_loader, 
        test_loader=test_loader,
        model_config=model_config,
        dataset_config=dataset_config,
        **args
    )
        
    # start training/testing
    if args['mode'] == 'train':
        trainer.fit()
    elif args['mode'] == 'test':
        trainer.test()
    elif args['mode'] == 'inference':
        trainer.inference()
    else:
        raise ValueError(f"Unsupported mode: {args['mode']}")
