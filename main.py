import os
import argparse
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

from utils.logger import Logger
from utils.parser import ConfigParser
from utils.seed import seed_everything, seed_worker
from utils.notify import send_email
import models as model_zoo
import dataloaders as dataloader_zoo
import trainer as trainer_zoo


def log(message, save=False, log_file_name=None, sub_dic_path=None, date_to_filename=True, args={}, notify_subject=""):
    Logger().log(message)
    if save:
        Logger().save(message, log_file_name=log_file_name, sub_dic_path=sub_dic_path, date_to_filename=date_to_filename)
    if args.get("notify", False):
        send_email(subject=notify_subject, body=message)


def init_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./config/', help='The config directory.')
    parser.add_argument('--mode', type=str, choices=['train', 'test', 'grid'], default='train', help='The mode to run')
    parser.add_argument('--dataset', type=str, default='baby', help='The dataset to use.')
    parser.add_argument('--tensorboard', action='store_true', help='Whether to enable tensorboard logging.')
    parser.add_argument('--model', type=str, default='mdcvae', help='The model to use.')
    parser.add_argument('--task', type=str, choices=['cf', 'cf_graph', 'cold_item_start', 'both', 'sc_both', 'rl', 'cold_item_start_bpr', 'bwc', 'bwc_bpr', 'pipeline', 'cis_bpr_loss_eval', 'bc', 'bwc_bpr_hist'], default='cf_graph', help='`both` means end-to-end training on warm and cold items; `sc_both` means self-contrastive learning on warm and cold items.')
    parser.add_argument('--backbone', type=str, choices=['BPRMF', 'LightGCN'], default='LightGCN', help='The warm model to use as backbone.')
    parser.add_argument('--pretrained', action='store_true', help='Whether to use pretrained model.')
    parser.add_argument('--notify', action='store_true', help='Whether to send email with the results of training.')
    parser.add_argument('--gpu', type=int, default=0, help='The gpu index, -1 for cpu')
    args = vars(parser.parse_args())

    parser = ConfigParser(config_path=args['config'])
    logger_config = parser.get_log_config()
    model_config = parser.get_model_config(model_name=args['model'])
    dataset_config = parser.get_dataset_config(dataset_name=args['dataset'])
    Logger(filepath=logger_config.get("path", "./logs/"))
    args["log_dir"] = logger_config.get("path", "./logs/")
    if model_config['device'] == "cuda":
        model_config['device'] = f"cuda:{args['gpu']}"
    if dataset_config['device'] == "cuda":
        dataset_config['device'] = f"cuda:{args['gpu']}"
    # specific model settings corresponding to different datasets
    if model_config.get(args['dataset'], None):
        for key, value in model_config[args['dataset']].items():
            model_config[key] = value
    generator = seed_everything(seed=model_config.get("seed", 2025))
    dataset_config['backbone'] = args['backbone']
    return args, model_config, dataset_config, generator


def run_once(args, model_config, dataset_config, generator, mode='train'):
    dataset_config['pos_k'] = model_config.get(f"{args['model']}_pos_k", model_config.get("pos_k", 1))
    dataset_config['neg_k'] = model_config.get(f"{args['model']}_neg_k", model_config.get("neg_k", 1))
    
    dataset_class = getattr(dataloader_zoo, dataset_config.get(f"{args['task']}_dataset_class_name"))
    loader_class = getattr(dataloader_zoo, dataset_config.get(f"{args['task']}_loader_class_name"))

    dataset = dataset_class(dataset_type='train', task=args['task'], **dataset_config)
    train_loader = loader_class(
        dataset=dataset,
        batch_size=model_config.get("batch_size", 32),
        num_workers=model_config.get("num_workers", 4),
        shuffle=True,
        generator=generator,
        worker_init_fn=seed_worker,
        loader_type='train',
        **dataset_config
    )
    train_loader.log("Training data loader initialized.")
    
    if dataset_config.get("valid_dataset", False):
        valid_loader = loader_class(
            dataset=dataset,
            batch_size=model_config.get("batch_size", 32),
            num_workers=model_config.get("num_workers", 4),
            shuffle=True,
            generator=generator,
            worker_init_fn=seed_worker,
            loader_type='valid',
            **dataset_config
        )
        # valid_loader.log("Valid data loader initialized. Number of records: {}".format(len(valid_loader.dataset)))
    else:
        valid_loader = None
        
    test_loader = loader_class(
        dataset=dataset, 
        batch_size=model_config.get("test_batch_size", model_config.get("batch_size", 32)),
        num_workers=model_config.get("num_workers", 4),
        shuffle=False,
        generator=generator,
        worker_init_fn=seed_worker,
        loader_type='test',
        **dataset_config
    )
    test_loader.log("Test data loader initialized.")
        
    # init model instance
    models = []
    models_name = model_config.get("model_class_name")
    if isinstance(models_name, list):
        # exist more than two models to train in the same trainer
        for i, model_class_name in enumerate(models_name):
            model_class = getattr(model_zoo, model_class_name)
            model = model_class(args['model'], dataset_config=dataset_config | train_loader.get_dataset_config(), model_config=model_config, **args)
            models.append(model)
    else:
        model_class = getattr(model_zoo, models_name)
        model = model_class(args['model'], dataset_config=dataset_config | train_loader.get_dataset_config(), model_config=model_config, **args)
        models.append(model)

    trainer_class = getattr(trainer_zoo, model_config.get(f"{args['task']}_trainer_class_name", model_config.get("trainer_class_name")))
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
    if mode == 'train':
        loss, metrics = trainer.fit()
    elif mode == 'test':
        metrics = trainer.test()
    else:
        raise ValueError(f"Unsupported mode: {mode}")
        
    return metrics, trainer.best_model_path


def run(args, model_config, dataset_config, generator, mode='train'):
    if args['task'] == 'pipeline':
        metrics = run_pipeline(args, model_config, dataset_config, generator, mode)
    else:
        # end to end training
        metrics, _ = run_once(args, model_config, dataset_config, generator, mode)
    return metrics


def run_pipeline(args, model_config, dataset_config, generator, mode='train'):
    models_name = model_config.get("model_class_name")
    trainers_name = model_config.get("trainer_class_name")
    tasks = model_config.get("task")
    assert isinstance(models_name, list) and \
            isinstance(trainers_name, list) and \
            isinstance(tasks, list), \
            "The params `model_class_name`, `trainer_class_name` and `task` must be type of list in model_config"

    pretrained_pipeline_models_path = []
    for i in range(len(models_name)):
        if pretrained_pipeline_models_path:
            model_config["pretrained_pipeline_models_path"] = pretrained_pipeline_models_path
        model_config["model_class_name"] = models_name[i]
        model_config["trainer_class_name"] = trainers_name[i]
        args["model"] = models_name[i]
        args["task"] = tasks[i]
        generator = seed_everything(seed=model_config.get("seed", 2025))
        metrics, model_checkpoint_path = run_once(args, model_config, dataset_config, generator, mode)
        pretrained_pipeline_models_path.append(model_checkpoint_path)
        
    return metrics


if __name__ == "__main__":
    args, model_config, dataset_config, generator = init_args()
    
    if args['mode'] == 'grid':
        grid_params = model_config.get('grid').get(args['dataset']).get(args['backbone'], {})
        import itertools
        keys, values = zip(*grid_params.items())
        permutations = [dict(zip(keys, v)) for v in itertools.product(*values)]
        log(f"Start grid search over {len(permutations)} configurations.")
        best_score = -float('inf')
        best_config = None
        error_times = 0
        for i, param_set in enumerate(permutations):
            log(f"Grid search iteration {i + 1}/{len(permutations)} with params: {param_set}")
            for key, value in param_set.items():
                model_config[key] = value
            # re-seed for each run
            generator = seed_everything(seed=model_config.get("seed", 2025))
            score = -1.0
            try:
                score = run(args, model_config, dataset_config, generator, mode='train')
            except Exception as e:
                if error_times >= 3:
                    # stop searching and notification
                    args["notify"] = False
                    break
                if args.get("notify", False):
                    send_email(
                        subject=f"{args['model']} Grid search error in {args['dataset']} with backbone {args['backbone']}", 
                        body=f"Grid search error with config : {param_set}.\nException: {str(e)}"
                    )
                error_times += 1
            if score > best_score:
                best_score = score
                best_config = param_set
        other_config = {k: v for k, v in model_config.items() if k not in ["CiteULike", "MovieLens-1M", "VG", "XING", "MovieLens-20M", "grid", "MovieLens-1M-v2"]}
        for key, value in best_config.items():
            other_config[key] = value
        message = f"{args['model']} best grid search config in {args['dataset']} with backbone {args['backbone']} : {best_config} with score: {best_score:.4f}\nAll config: {other_config}"
        log(
            message, save=True, sub_dic_path="grid-search", date_to_filename=False, args=args, 
            log_file_name=f"{args['model']}_{args['backbone']}_{args['dataset']}_grid_search_results.txt", 
            notify_subject=f"{args['model']} Grid search completed successfully in {args['dataset']} with backbone {args['backbone']}"
        )    
    else:
        run(args, model_config, dataset_config, generator, mode=args['mode'])
