#!/usr/bin/python3

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import logging
import os
import random

import numpy as np
import torch

from torch.utils.data import DataLoader

from model import KGEModel

from dataloader import TrainDataset
from dataloader import BidirectionalOneShotIterator
from reasoner import JenaMaterializedReasoner

def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description='Training and Testing Knowledge Graph Embedding Models',
        usage='train.py [<args>] [-h | --help]'
    )

    parser.add_argument('--cuda', action='store_true', help='use a CUDA GPU')
    parser.add_argument('--mps', action='store_true', help='use the Apple Metal GPU')
    
    parser.add_argument('--do_train', action='store_true')
    parser.add_argument('--do_valid', action='store_true')
    parser.add_argument('--do_test', action='store_true')
    parser.add_argument('--evaluate_train', action='store_true', help='Evaluate on training data')
    
    parser.add_argument('--countries', action='store_true', help='Use Countries S1/S2/S3 datasets')
    parser.add_argument('--regions', type=int, nargs='+', default=None, 
                        help='Region Id for Countries S1/S2/S3 datasets, DO NOT MANUALLY SET')
    
    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument('--model', default='TransE', type=str)
    parser.add_argument('-de', '--double_entity_embedding', action='store_true')
    parser.add_argument('-dr', '--double_relation_embedding', action='store_true')
    
    parser.add_argument('-n', '--negative_sample_size', default=128, type=int)
    parser.add_argument(
        '--negative_sampling',
        choices=['uniform', 'reasoner'],
        default=None,
        help='Strategy used to generate corrupted triples during training'
    )
    parser.add_argument(
        '--negative_filter', choices=['train', 'train_valid', 'all'], default=None,
        help='Known triples excluded during training, for either sampler '
             '(default: train; all explicitly includes validation/test data)'
    )
    parser.add_argument(
        '--reasoner_assume_distinct_entities',
        action=argparse.BooleanOptionalAction, default=None,
        help='Opt in to functional/inverse-functional corruptions assuming '
             'different dataset IDs denote distinct individuals'
    )
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed (default: 42)')
    parser.add_argument(
        '--reasoner_cache_path',
        type=str,
        default=None,
        help='Directory with TSV files materialized by Apache Jena'
    )
    parser.add_argument(
        '--negative_sample_log_path',
        type=str,
        default=None,
        help='Optional TSV file where sampled corrupted triples are logged'
    )
    parser.add_argument(
        '--negative_sample_log_limit',
        type=int,
        default=10000,
        help='Maximum corrupted triples to write per train dataset'
    )
    parser.add_argument('-d', '--hidden_dim', default=500, type=int)
    parser.add_argument('-g', '--gamma', default=12.0, type=float)
    parser.add_argument('-adv', '--negative_adversarial_sampling', action='store_true')
    parser.add_argument('-a', '--adversarial_temperature', default=1.0, type=float)
    parser.add_argument('-b', '--batch_size', default=1024, type=int)
    parser.add_argument('-r', '--regularization', default=0.0, type=float)
    parser.add_argument('--test_batch_size', default=4, type=int, help='valid/test batch size')
    parser.add_argument('--uni_weight', action='store_true', 
                        help='Otherwise use subsampling weighting like in word2vec')
    
    parser.add_argument('-lr', '--learning_rate', default=0.0001, type=float)
    parser.add_argument(
        '-cpu', '--cpu_num', default=10, type=int,
        help='Number of CPU threads; set to 0 to disable dataloader workers'
    )
    parser.add_argument('-init', '--init_checkpoint', default=None, type=str)
    parser.add_argument('-save', '--save_path', default=None, type=str)
    parser.add_argument('--max_steps', default=100000, type=int)
    parser.add_argument('--warm_up_steps', default=None, type=int)
    
    parser.add_argument('--save_checkpoint_steps', default=10000, type=int)
    parser.add_argument('--valid_steps', default=10000, type=int)
    parser.add_argument('--log_steps', default=100, type=int, help='train log every xx steps')
    parser.add_argument('--test_log_steps', default=1000, type=int, help='valid/test log every xx steps')
    
    parser.add_argument('--nentity', type=int, default=0, help='DO NOT MANUALLY SET')
    parser.add_argument('--nrelation', type=int, default=0, help='DO NOT MANUALLY SET')
    
    return parser.parse_args(args)

def override_config(args):
    '''
    Override model and data configuration
    '''
    
    with open(os.path.join(args.init_checkpoint, 'config.json'), 'r') as fjson:
        argparse_dict = json.load(fjson)
    
    args.countries = argparse_dict['countries']
    if args.data_path is None:
        args.data_path = argparse_dict['data_path']
    args.model = argparse_dict['model']
    args.double_entity_embedding = argparse_dict['double_entity_embedding']
    args.double_relation_embedding = argparse_dict['double_relation_embedding']
    args.hidden_dim = argparse_dict['hidden_dim']
    args.test_batch_size = argparse_dict['test_batch_size']
    for name in ('negative_sampling', 'negative_filter', 'seed',
                 'reasoner_cache_path', 'reasoner_assume_distinct_entities'):
        if getattr(args, name) is None and name in argparse_dict:
            setattr(args, name, argparse_dict[name])


def configure_sampling(args):
    defaults = {'negative_sampling': 'uniform', 'negative_filter': 'train',
                'seed': 42, 'reasoner_assume_distinct_entities': False}
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)


def select_negative_filter(args, train, valid, test):
    if args.negative_filter == 'train':
        return train
    if args.negative_filter == 'train_valid':
        return train + valid
    return train + valid + test


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def initialize_negative_log(path, resume=False):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if resume and os.path.isfile(path) and os.path.getsize(path):
        return
    with open(path, 'w', encoding='utf-8') as fout:
        fout.write(
            'mode\tsource\tpositive_head\tpositive_relation\t'
            'positive_tail\treplaced_entity\tnegative_entity\t'
            'corrupted_head\tcorrupted_relation\tcorrupted_tail\n'
        )
    
def save_model(model, optimizer, save_variable_list, args):
    '''
    Save the parameters of the model and the optimizer,
    as well as some other variables such as step and learning_rate
    '''
    
    argparse_dict = vars(args)
    with open(os.path.join(args.save_path, 'config.json'), 'w') as fjson:
        json.dump(argparse_dict, fjson)

    torch.save({
        **save_variable_list,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()},
        os.path.join(args.save_path, 'checkpoint')
    )
    
    entity_embedding = model.entity_embedding.detach().cpu().numpy()
    np.save(
        os.path.join(args.save_path, 'entity_embedding'), 
        entity_embedding
    )
    
    relation_embedding = model.relation_embedding.detach().cpu().numpy()
    np.save(
        os.path.join(args.save_path, 'relation_embedding'), 
        relation_embedding
    )

def read_triple(file_path, entity2id, relation2id):
    '''
    Read triples and map them into ids.
    '''
    triples = []
    with open(file_path, encoding='utf-8') as fin:
        for line in fin:
            h, r, t = line.strip().split('\t')
            triples.append((entity2id[h], relation2id[r], entity2id[t]))
    return triples

def set_logger(args):
    '''
    Write logs to checkpoint and console
    '''

    if args.do_train:
        log_file = os.path.join(args.save_path or args.init_checkpoint, 'train.log')
    else:
        log_file = os.path.join(args.save_path or args.init_checkpoint, 'test.log')

    logging.basicConfig(
        format='%(asctime)s %(levelname)-8s %(message)s',
        level=logging.INFO,
        datefmt='%Y-%m-%d %H:%M:%S',
        filename=log_file,
        filemode='a' if args.init_checkpoint else 'w',
        force=True
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s %(levelname)-8s %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)

def log_metrics(mode, step, metrics):
    '''
    Print the evaluation logs
    '''
    for metric in metrics:
        logging.info('%s %s at step %d: %f' % (mode, metric, step, metrics[metric]))
        
        
def main(args):
    if args.cuda and args.mps:
        raise ValueError('Choose only one accelerator: --cuda or --mps')
    if args.cuda and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is not available')
    if args.mps and not torch.backends.mps.is_available():
        raise ValueError('MPS was requested but is not available')

    if args.cuda:
        args.device = 'cuda'
    elif args.mps:
        args.device = 'mps'
    else:
        args.device = 'cpu'

    if (not args.do_train) and (not args.do_valid) and (not args.do_test):
        raise ValueError('one of train/val/test mode must be choosed.')
    
    if args.init_checkpoint:
        override_config(args)
    elif args.data_path is None:
        raise ValueError('one of init_checkpoint/data_path must be choosed.')

    configure_sampling(args)
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.max_steps < 1:
        raise ValueError('--max_steps must be at least 1')
    if any(value < 1 for value in (
            args.negative_sample_size, args.batch_size, args.test_batch_size,
            args.save_checkpoint_steps, args.valid_steps, args.log_steps,
            args.test_log_steps)):
        raise ValueError('Batch sizes, sample sizes and step intervals must be positive')

    if args.do_train and args.save_path is None:
        raise ValueError('Where do you want to save your trained model?')
    if not args.do_train and args.init_checkpoint is None:
        raise ValueError('Evaluation requires --init_checkpoint')

    if args.do_train and args.negative_sampling == 'reasoner':
        if args.reasoner_cache_path is None:
            raise ValueError(
                '--reasoner_cache_path is required with reasoner negative sampling'
            )
    
    if args.save_path and not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    
    # Write logs to checkpoint and console
    set_logger(args)
    logging.info('Seed: %d; negative filter: %s', args.seed, args.negative_filter)
    if args.do_train and args.negative_filter != 'train':
        logging.warning('Training negative filter uses held-out data: %s',
                        args.negative_filter)
    if args.negative_sample_log_path and args.cpu_num >= 2:
        logging.info('Using a single data-loading process for ordered negative logs')
        args.cpu_num = 0
    
    with open(os.path.join(args.data_path, 'entities.dict'), encoding='utf-8') as fin:
        entity2id = dict()
        for line in fin:
            eid, entity = line.strip().split('\t')
            entity2id[entity] = int(eid)

    with open(os.path.join(args.data_path, 'relations.dict'), encoding='utf-8') as fin:
        relation2id = dict()
        for line in fin:
            rid, relation = line.strip().split('\t')
            relation2id[relation] = int(rid)
    
    # Read regions for Countries S* datasets
    if args.countries:
        regions = list()
        with open(os.path.join(args.data_path, 'regions.list'), encoding='utf-8') as fin:
            for line in fin:
                region = line.strip()
                regions.append(entity2id[region])
        args.regions = regions

    nentity = len(entity2id)
    nrelation = len(relation2id)
    
    args.nentity = nentity
    args.nrelation = nrelation
    
    logging.info('Model: %s' % args.model)
    logging.info('Data Path: %s' % args.data_path)
    logging.info('Device: %s' % args.device)
    logging.info('#entity: %d' % nentity)
    logging.info('#relation: %d' % nrelation)
    
    train_triples = read_triple(os.path.join(args.data_path, 'train.txt'), entity2id, relation2id)
    logging.info('#train: %d' % len(train_triples))
    valid_triples = read_triple(os.path.join(args.data_path, 'valid.txt'), entity2id, relation2id)
    logging.info('#valid: %d' % len(valid_triples))
    test_triples = read_triple(os.path.join(args.data_path, 'test.txt'), entity2id, relation2id)
    logging.info('#test: %d' % len(test_triples))
    
    #All true triples
    all_true_triples = train_triples + valid_triples + test_triples

    reasoner = None
    if args.do_train and args.negative_sampling == 'reasoner':
        reasoner = JenaMaterializedReasoner(
            args.reasoner_cache_path, train_triples, entity2id, relation2id,
            assume_distinct_entities=args.reasoner_assume_distinct_entities
        )
        logging.info('Reasoner axioms: %s' % reasoner.summary())

    id2entity = {idx: entity for entity, idx in entity2id.items()}
    id2relation = {idx: relation for relation, idx in relation2id.items()}
    if args.do_train and args.negative_sample_log_path is not None:
        initialize_negative_log(args.negative_sample_log_path,
                                resume=bool(args.init_checkpoint))
    negative_filter_triples = select_negative_filter(
        args, train_triples, valid_triples, test_triples
    )
    
    kge_model = KGEModel(
        model_name=args.model,
        nentity=nentity,
        nrelation=nrelation,
        hidden_dim=args.hidden_dim,
        gamma=args.gamma,
        double_entity_embedding=args.double_entity_embedding,
        double_relation_embedding=args.double_relation_embedding
    )
    
    logging.info('Model Parameter Configuration:')
    for name, param in kge_model.named_parameters():
        logging.info('Parameter %s: %s, require_grad = %s' % (name, str(param.size()), str(param.requires_grad)))

    kge_model = kge_model.to(args.device)
    
    if args.do_train:
        # Set training dataloader iterator
        train_dataloader_head = DataLoader(
            TrainDataset(
                train_triples, nentity, nrelation, args.negative_sample_size,
                'head-batch', args.negative_sampling, reasoner,
                id2entity, id2relation,
                args.negative_sample_log_path,
                args.negative_sample_log_limit,
                negative_filter_triples
            ),
            batch_size=args.batch_size,
            shuffle=True, 
            worker_init_fn=seed_worker,
            num_workers=max(0, args.cpu_num//2),
            collate_fn=TrainDataset.collate_fn
        )
        
        train_dataloader_tail = DataLoader(
            TrainDataset(
                train_triples, nentity, nrelation, args.negative_sample_size,
                'tail-batch', args.negative_sampling, reasoner,
                id2entity, id2relation,
                args.negative_sample_log_path,
                args.negative_sample_log_limit,
                negative_filter_triples
            ),
            batch_size=args.batch_size,
            shuffle=True, 
            worker_init_fn=seed_worker,
            num_workers=max(0, args.cpu_num//2),
            collate_fn=TrainDataset.collate_fn
        )
        
        train_iterator = BidirectionalOneShotIterator(train_dataloader_head, train_dataloader_tail)
        
        # Set training configuration
        current_learning_rate = args.learning_rate
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, kge_model.parameters()), 
            lr=current_learning_rate
        )
        if args.warm_up_steps:
            warm_up_steps = args.warm_up_steps
        else:
            warm_up_steps = max(1, args.max_steps // 2)

    if args.init_checkpoint:
        # Restore model from checkpoint directory
        logging.info('Loading checkpoint %s...' % args.init_checkpoint)
        checkpoint = torch.load(
            os.path.join(args.init_checkpoint, 'checkpoint'),
            map_location=args.device
        )
        init_step = checkpoint['step'] + (1 if args.do_train else 0)
        if args.do_train and args.max_steps <= init_step:
            raise ValueError('--max_steps must exceed the completed checkpoint steps')
        kge_model.load_state_dict(checkpoint['model_state_dict'])
        if args.do_train:
            current_learning_rate = checkpoint['current_learning_rate']
            warm_up_steps = checkpoint['warm_up_steps']
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    else:
        logging.info('Ramdomly Initializing %s Model...' % args.model)
        init_step = 0
    
    step = init_step
    
    logging.info('Start Training...' if args.do_train else 'Start Evaluation...')
    logging.info('init_step = %d' % init_step)
    logging.info('batch_size = %d' % args.batch_size)
    logging.info('negative_adversarial_sampling = %d' % args.negative_adversarial_sampling)
    logging.info('hidden_dim = %d' % args.hidden_dim)
    logging.info('gamma = %f' % args.gamma)
    logging.info('negative_adversarial_sampling = %s' % str(args.negative_adversarial_sampling))
    if args.negative_adversarial_sampling:
        logging.info('adversarial_temperature = %f' % args.adversarial_temperature)
    
    # Set valid dataloader as it would be evaluated during training
    
    if args.do_train:
        logging.info('learning_rate = %g' % current_learning_rate)

        training_logs = []
        
        #Training Loop
        for step in range(init_step, args.max_steps):
            
            log = kge_model.train_step(kge_model, optimizer, train_iterator, args)
            
            training_logs.append(log)
            
            if step >= warm_up_steps:
                current_learning_rate = current_learning_rate / 10
                logging.info('Change learning_rate to %f at step %d' % (current_learning_rate, step))
                optimizer = torch.optim.Adam(
                    filter(lambda p: p.requires_grad, kge_model.parameters()), 
                    lr=current_learning_rate
                )
                warm_up_steps = warm_up_steps * 3
            
            if step % args.save_checkpoint_steps == 0:
                save_variable_list = {
                    'step': step, 
                    'current_learning_rate': current_learning_rate,
                    'warm_up_steps': warm_up_steps
                }
                save_model(kge_model, optimizer, save_variable_list, args)
                
            if step % args.log_steps == 0:
                metrics = {}
                for metric in training_logs[0].keys():
                    metrics[metric] = sum([log[metric] for log in training_logs])/len(training_logs)
                log_metrics('Training average', step, metrics)
                training_logs = []
                
            if args.do_valid and step % args.valid_steps == 0:
                logging.info('Evaluating on Valid Dataset...')
                metrics = kge_model.test_step(kge_model, valid_triples, all_true_triples, args)
                log_metrics('Valid', step, metrics)
        
        save_variable_list = {
            'step': step, 
            'current_learning_rate': current_learning_rate,
            'warm_up_steps': warm_up_steps
        }
        save_model(kge_model, optimizer, save_variable_list, args)
        
    evaluation_results = {}
    if args.do_valid:
        logging.info('Evaluating on Valid Dataset...')
        metrics = kge_model.test_step(kge_model, valid_triples, all_true_triples, args)
        evaluation_results['valid'] = metrics
        log_metrics('Valid', step, metrics)
    
    if args.do_test:
        logging.info('Evaluating on Test Dataset...')
        metrics = kge_model.test_step(kge_model, test_triples, all_true_triples, args)
        evaluation_results['test'] = metrics
        log_metrics('Test', step, metrics)
    
    if args.evaluate_train:
        logging.info('Evaluating on Training Dataset...')
        metrics = kge_model.test_step(kge_model, train_triples, all_true_triples, args)
        evaluation_results['train'] = metrics
        log_metrics('Test', step, metrics)

    result_path = args.save_path or args.init_checkpoint
    if result_path:
        with open(os.path.join(result_path, 'metrics.json'), 'w', encoding='utf-8') as fout:
            json.dump({
                'seed': args.seed,
                'negative_sampling': args.negative_sampling,
                'negative_filter': args.negative_filter,
                'reasoner_assume_distinct_entities': args.reasoner_assume_distinct_entities,
                'metrics': evaluation_results,
            }, fout, indent=2)
        
if __name__ == '__main__':
    main(parse_args())

