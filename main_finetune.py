import os, sys, pdb
import warnings
import csv
import random
import argparse
import datetime
import numpy as np
import time
import json
from pathlib import Path

import torch
from torchvision import transforms

import timm
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.utils import ModelEma
from optim_factory import create_optimizer, LayerDecayValueAssigner

from models.DLDINOv3Net import DLDINOv3Net
from models.DLDINOv3_FGA import DLDINOv3Net as DLDINOv3Net_FGA
from models.DLDINOv3_FGA_Plus import DLDINOv3Net as DLDINOv3Net_FGA_Plus
from models.DLDINOv3_FGA_Ablation import DLDINOv3Net_Ablation
from models.dinov3.dinov3_linear import DINOv3Linear
from data.datasets import TrainDataset
from engine_finetune import train_one_epoch, evaluate

import utils
from utils import NativeScalerWithGradNormCount as NativeScaler
from utils import str2bool, remap_checkpoint_keys

# 静默已知且无害的告警
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=r"No device id is provided via `init_process_group`|using GPU .* is currently unknown", category=UserWarning)


def get_args_parser():

    parser = argparse.ArgumentParser('Fine-tuning', add_help=False)
    parser.add_argument('--jpeg_factor', type=int, default=None)
    parser.add_argument('--blur_sigma', type=float, default=None)
    parser.add_argument('--mask_ratio', type=float, default=None)
    parser.add_argument('--mask_patch_size', type=int, default=None)
    parser.add_argument('--transform_mode', type=str, default='crop')

    # Training Config
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Per GPU batch size')
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--update_freq', default=1, type=int,
                        help='gradient accumulation steps')

    # Model parameters
    parser.add_argument('--model', default='resnet50', type=str, metavar='MODEL',
                        help='model architecture')
    parser.add_argument('--dinov3_pretrained_path', type=str, default='pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
                        help='path to local DINOv3 pretrained folder')
    parser.add_argument('--fusion_mode', type=str, default='concat', 
                        choices=['concat', 'add', 'weighted', 'attention'],
                        help='Feature fusion mode')
    
    # Dual Branch Network parameters
    parser.add_argument('--clip_model', default='ViT-L/14', type=str,
                        help='CLIP model name or path for dual branch network')
    parser.add_argument('--use_clip', type=str2bool, default=True,
                        help='Whether to use CLIP branch in dual branch network')
    parser.add_argument('--enable_wsgm', type=str2bool, default=True,
                        help='Whether to enable WSGM modules in CLIP branch')
    parser.add_argument('--use_clip_projection', type=str2bool, default=False,
                        help='Whether to use projection layer after CLIP branch')
    parser.add_argument('--clip_projection_dim', default=512, type=int,
                        help='CLIP projection layer output dimension')
    parser.add_argument('--mlp_hidden_dims', nargs='+', type=int, default=[512, 256],
                        help='MLP classifier hidden layer dimensions')
    parser.add_argument('--mlp_activation', default='relu', type=str,
                        choices=['relu', 'gelu', 'swish'],
                        help='MLP activation function')
    parser.add_argument('--input_size', default=256, type=int,
                        help='image input size')
    parser.add_argument('--layer_decay_type', type=str, choices=['single', 'group'], default='single',
                        help="""Layer decay strategies. The single strategy assigns a distinct decaying value for each layer,
                        whereas the group strategy assigns the same decaying value for three consecutive layers""")
    
    # EMA related parameters
    parser.add_argument('--model_ema', action='store_true')
    parser.add_argument('--model_ema_decay', type=float, default=0.9999)
    parser.add_argument('--model_ema_force_cpu', action='store_true')
    parser.add_argument('--model_ema_eval', action='store_true', help='Using ema to eval during training.')

    # Optimization parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')
    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=5e-4, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--layer_decay', type=float, default=1.0)
    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0 (1e-6)')
    parser.add_argument('--warmup_epochs', type=int, default=20, metavar='N',
                        help='epochs to warmup LR, if scheduler supports')
    
    parser.add_argument('--warmup_steps', type=int, default=-1, metavar='N',
                        help='num of steps to warmup LR, will overload warmup_epochs if set > 0')    
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER',
                        help='Optimizer (default: "adamw"')
    parser.add_argument('--opt_eps', default=1e-8, type=float, metavar='EPSILON',
                        help='Optimizer Epsilon (default: 1e-8)')
    parser.add_argument('--opt_betas', default=None, type=float, nargs='+', metavar='BETA',
                        help='Optimizer Betas (default: None, use opt default)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--weight_decay_end', type=float, default=None, help="""Final value of the
        weight decay. We use a cosine schedule for WD and using a larger decay by
        the end of training improves performance for ViTs.""")

    parser.add_argument('--smoothing', type=float, default=0.1, help='Label smoothing (default: 0.1)')

    # Mixup params
    parser.add_argument('--mixup', type=float, default=0.,
                        help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=0.,
                        help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None,
                        help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0,
                        help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5,
                        help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch',
                        help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    # Finetuning params
    parser.add_argument('--pretrained', default=True, help='finetune from checkpoint')
    parser.add_argument('--global_pool', action='store_true')
    parser.set_defaults(global_pool=True)
    parser.add_argument('--head_init_scale', default=0.001, type=float,
                        help='classifier head initial scale, typically adjusted in fine-tuning')
    parser.add_argument('--model_key', default='model|module', type=str,
                        help='which key to load from saved state dict, usually model or model_ema')
    parser.add_argument('--model_prefix', default='', type=str)

    # Dataset parameters
    parser.add_argument('--num_train', default=10000000000, type=int,
                        help="Number of training images, incluing real and fake")
    parser.add_argument('--data_path', default='', type=str,
                        help='dataset path')
    parser.add_argument('--nb_classes', default=2, type=int,
                        help='number of the classification types')
    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default=None,
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=None, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')
    
    parser.add_argument('--eval_data_path', default=None, type=str,
                        help='dataset path for evaluation')
    parser.add_argument('--imagenet_default_mean_and_std', type=str2bool, default=True)
    parser.add_argument('--data_set', default='IMNET', choices=['CIFAR', 'IMNET', 'image_folder'],
                        type=str, help='ImageNet dataset path')
    parser.add_argument('--auto_resume', type=str2bool, default=True)
    parser.add_argument('--save_ckpt', type=str2bool, default=True)
    parser.add_argument('--save_ckpt_freq', default=5, type=int)
    parser.add_argument('--save_ckpt_num', default=100, type=int)

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', type=str2bool, default=False,
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', type=str2bool, default=True,
                        help='Enabling distributed evaluation')
    parser.add_argument('--disable_eval', action='store_true',
                        help='Disabling evaluation during training')
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--pin_mem', type=str2bool, default=True,
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')

    # Evaluation parameters
    parser.add_argument('--crop_pct', type=float, default=None)

    # Distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--local-rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', type=str2bool, default=False)
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')
    
    parser.add_argument('--use_amp', action='store_true', 
                        help="Use apex AMP (Automatic Mixed Precision) or not")
    
    # Swanlab parameters
    parser.add_argument('--use_swanlab', action='store_true', help='Enable Swanlab logging')
    parser.add_argument('--project_name', type=str, default='SAFE_experiments', help='Swanlab project name')
    parser.add_argument('--run_name', type=str, default=None, help='Swanlab run name')
    
    # Ablation study parameters
    parser.add_argument('--use_dino', type=str2bool, default=True, help='Whether to use DINOv3 branch')
    parser.add_argument('--use_dino_fga', type=str2bool, default=True, help='Whether to use FGA adapter in DINOv3')
    parser.add_argument('--use_dwt', type=str2bool, default=True, help='Whether to use DWT feature extraction')
    parser.add_argument('--use_laplace', type=str2bool, default=True, help='Whether to use Laplace feature extraction')
    parser.add_argument('--use_hema', type=str2bool, default=True, help='Whether to use HEMA attention module')
    
    # FGA parameters
    parser.add_argument('--dino_fga_count', type=int, default=2, help='Number of FGA modules to create')
    parser.add_argument('--dino_fga_reduction_factor', type=int, default=4, help='FGA bottleneck reduction factor')
    parser.add_argument('--dino_fga_dropout_prob', type=float, default=0.1, help='FGA dropout probability')
    
    return parser


def seed_everything(seed, deterministic=False):
    """Set random seed.

    Args:
        seed (int): Seed to be used.
        deterministic (bool): Whether to set the deterministic option for
            CUDNN backend, i.e., set `torch.backends.cudnn.deterministic`
            to True and `torch.backends.cudnn.benchmark` to False.
            Default: False.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main(args):

    utils.init_distributed_mode(args)
    print(args)

    # Fix the Seed for Reproducibility
    if args.seed is not None:
        seed = args.seed + utils.get_rank()
        seed_everything(seed, True)
    device = torch.device(args.device)
    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()

    # Init Train & Test Datasets
    if not args.eval:

        dataset_train = TrainDataset(is_train=True, args=args)
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True,
        )
        print("Sampler_train = %s" % str(sampler_train))

        if args.disable_eval:
            args.dist_eval = False
            dataset_val = None
        else:
            dataset_val = TrainDataset(is_train=False, args=args)

        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                        'This will slightly alter validation results as extra duplicate entries are added to achieve '
                        'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
        

        data_loader_train = torch.utils.data.DataLoader(
            dataset_train, sampler=sampler_train,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=True,
        )
        if dataset_val is not None:
            data_loader_val = torch.utils.data.DataLoader(
                dataset_val, sampler=sampler_val,
                batch_size=1 if args.transform_mode == 'source' else args.batch_size,
                num_workers=args.num_workers,
                pin_memory=args.pin_mem,
                drop_last=False,
            )
        else:
            data_loader_val = None

    # Init Model
    if args.model == 'DLDINOv3Net':
        model = DLDINOv3Net(num_classes=args.nb_classes)
    elif args.model == 'DLDINOv3_FGA':
        model = DLDINOv3Net_FGA(
            num_classes=args.nb_classes,
            dino_model_path=args.dinov3_pretrained_path
        )
    elif args.model == "DLDINOv3_FGA_Plus" :
        model = DLDINOv3Net_FGA_Plus(num_classes=args.nb_classes,dino_model_path=args.dinov3_pretrained_path)
    elif args.model == 'DLDINOv3_FGA_Ablation':
        model = DLDINOv3Net_Ablation(
            num_classes=args.nb_classes,
            dino_model_path=args.dinov3_pretrained_path,
            use_dino=args.use_dino,
            use_dino_fga_adapter=args.use_dino_fga,
            dino_fga_reduction_factor=args.dino_fga_reduction_factor,
            dino_fga_dropout_prob=args.dino_fga_dropout_prob,
            dino_fga_count=args.dino_fga_count,
            use_dwt=args.use_dwt,
            use_laplace=args.use_laplace,
            use_hema=args.use_hema
        )
    elif args.model == 'dinov3_linear':
        model = DINOv3Linear(pretrained_path=args.dinov3_pretrained_path, num_classes=args.nb_classes)
    else:
        model = timm.create_model(args.model, pretrained=args.pretrained, num_classes=2)
    model.to(device)

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)

    model_ema = None
    if args.model_ema:
        # Important to create EMA model after cuda(), DP wrapper, and AMP but before SyncBN and DDP wrapper
        model_ema = ModelEma(
            model,
            decay=args.model_ema_decay,
            device='cpu' if args.model_ema_force_cpu else '',
            resume='')
        print("Using EMA with decay = %.8f" % args.model_ema_decay)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # print("Model = %s" % str(model_without_ddp))
    print(f"Number of params: {n_parameters/1e6:.2f}M")

    eff_batch_size = args.batch_size * args.update_freq * utils.get_world_size()
    if not args.eval: num_training_steps_per_epoch = len(dataset_train) // eff_batch_size
    
    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256

    print("Base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("Actual lr: %.2e" % args.lr)

    print("Accumulate grad iterations: %d" % args.update_freq)
    print("Effective batch size: %d" % eff_batch_size)

    if args.layer_decay < 1.0 or args.layer_decay > 1.0:
        assert args.layer_decay_type in ['single', 'group']
        if args.layer_decay_type == 'group': # applies for Base and Large models
            num_layers = 12
        else:
            num_layers = sum(model_without_ddp.depths)
            print("--------------------------------------")
            print(num_layers)
            print("--------------------------------------")
        assigner = LayerDecayValueAssigner(
            list(args.layer_decay ** (num_layers + 1 - i) for i in range(num_layers + 2)),
            depths=model_without_ddp.depths, layer_decay_type=args.layer_decay_type)
    else:
        assigner = None

    if assigner is not None:
        print("Assigned values = %s" % str(assigner.values))
    
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=False)
        model_without_ddp = model.module

    optimizer = create_optimizer(
        args, model_without_ddp, skip_list=None,
        get_num_layer=assigner.get_layer_id if assigner is not None else None, 
        get_layer_scale=assigner.get_scale if assigner is not None else None)
    loss_scaler = NativeScaler()

    if mixup_fn is not None:
        # smoothing is handled with mixup label transform
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    
    print("criterion = %s" % str(criterion))

    utils.auto_load_model(
        args=args, model=model, model_without_ddp=model_without_ddp,
        optimizer=optimizer, loss_scaler=loss_scaler, model_ema=model_ema)

    # Initialize logger (for both training and evaluation)
    if global_rank == 0:
        if args.use_swanlab:
            log_writer = utils.SwanlabLogger(args)
            print("Swanlab logging enabled")
        elif args.log_dir is not None:
            os.makedirs(args.log_dir, exist_ok=True)
            log_writer = utils.TensorboardLogger(log_dir=args.log_dir)
            print("Tensorboard logging enabled")
        else:
            log_writer = None
            print("No logging enabled")
    else:
        log_writer = None

    if args.eval:

        model.eval(); print(f"Eval only mode")
        
        ROOT = args.eval_data_path
        
        # Log evaluation configuration to Swanlab
        if log_writer is not None and hasattr(log_writer, 'writer'):
            log_writer.writer.config.update({
                'eval_mode': True,
                'eval_root_dataset': ROOT,
                'checkpoint_path': args.resume,
                'model_name': args.model
            })
        VAL_DICT = {
            "./data/datasets/test1_ForenSynths/test": ['progan', 'stylegan', 'stylegan2', 'biggan', 'cyclegan', 'stargan', 'gaugan', 'deepfake'],
            "./data/datasets/test4_GenImage/test": ['Midjourney', 'stable_diffusion_v_1_4', 'stable_diffusion_v_1_5', 'ADM', 'Glide', 'wukong', 'VQDM', 'BigGAN', 'FLUX.1', 'SDXL'],
        }
        try:
            vals = VAL_DICT[args.eval_data_path]
        except:
            vals = sorted(os.listdir(args.eval_data_path))

        rows = [["{} model testing on...".format(args.resume)],
            ['testset', 'accuracy', 'avg precision']]
        
        acc_list = []
        ap_list = []
        for v_id, val in enumerate(vals):
            
            args.eval_data_path = os.path.join(ROOT, val)
            dataset_val = TrainDataset(is_train=False, args=args)

            if args.dist_eval:
                if len(dataset_val) % num_tasks != 0:
                    print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                            'This will slightly alter validation results as extra duplicate entries are added to achieve '
                            'equal num of samples per-process.')
                sampler_val = torch.utils.data.DistributedSampler(
                    dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
            else:
                sampler_val = torch.utils.data.SequentialSampler(dataset_val)

            data_loader_val = torch.utils.data.DataLoader(
                dataset_val, sampler=sampler_val,
                batch_size=1 if args.transform_mode == 'source' else args.batch_size,
                num_workers=args.num_workers,
                pin_memory=args.pin_mem,
                drop_last=False
            )

            test_stats, acc, ap = evaluate(data_loader_val, model, device, val)
            print(f"Accuracy of the network on {len(dataset_val)} test images: {test_stats['acc1']:.2%}")

            print(f"test dataset is {val} acc: {acc:.2%}, ap: {ap:.2%}")
            acc_list.append(acc)
            ap_list.append(ap)
            print("**********************************************************************")
            
            # Log evaluation metrics to Swanlab with dataset name
            if log_writer is not None:
                # 只记录标量数据，不提供step参数，避免曲线图
                log_writer.writer.log({
                    f'evaluation_metrics/accuracy_{val}': acc,
                    f'evaluation_metrics/ap_{val}': ap,
                    f'evaluation_metrics/loss_{val}': test_stats.get('loss', 0.0)
                })
            
            rows.append([val, acc * 100, ap * 100])
        acc_mean = sum(acc_list) / len(acc_list)
        ap_mean = sum(ap_list) / len(ap_list)
        print(f"Mean Acc: {acc_mean:.2%}, Mean AP: {ap_mean:.2%}")
        
        # Log mean evaluation metrics to Swanlab
        if log_writer is not None:
            # 只记录标量数据，不提供step参数，避免曲线图
            log_writer.writer.log({
                'evaluation_summary/mean_accuracy': acc_mean,
                'evaluation_summary/mean_ap': ap_mean
            })

        def calculate_column_means(rows):
            if not rows or len(rows[0]) < 2:
                raise ValueError("The input rows list is empty or lacks numeric columns.")
            num_columns = len(rows[0]) - 1
            means = ['mean'] + [sum(row[i] for row in rows) / len(rows) for i in range(1, num_columns + 1)]
            return means
        rows.append(calculate_column_means(rows[2:]))

        test_dataset_name  = ROOT.split('/')[-2]

        # Add perturbation parameters to filename to avoid overwriting
        perturbation_suffix = ""
        if args.jpeg_factor is not None:
            perturbation_suffix += f"_jpeg{args.jpeg_factor}"
        if args.blur_sigma is not None:
            perturbation_suffix += f"_blur{args.blur_sigma}"

        csv_name = os.path.join(args.output_dir, f'{os.path.basename(args.resume)}{perturbation_suffix}_{test_dataset_name}.csv')
        with open(csv_name, 'w') as f:
            csv_writer = csv.writer(f, delimiter=',')
            csv_writer.writerows(rows)
        return
    
    max_accuracy = 0.0
    if args.model_ema and args.model_ema_eval:
        max_accuracy_ema = 0.0

    print("Start training for %d epochs" % args.epochs)
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        if log_writer is not None:
            log_writer.set_step(epoch * num_training_steps_per_epoch * args.update_freq)
        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler, 
            args.clip_grad, model_ema, mixup_fn,
            log_writer=log_writer, args=args, 
        )
        if args.output_dir and args.save_ckpt:
            if (epoch + 1) % args.save_ckpt_freq == 0 or epoch + 1 == args.epochs:
                utils.save_model(
                    args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                    loss_scaler=loss_scaler, epoch=epoch, model_ema=model_ema)
                utils.save_model(
                    args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                    loss_scaler=loss_scaler, epoch='last', model_ema=model_ema)
        if data_loader_val is not None:
            test_stats = evaluate(data_loader_val, model, device, use_amp=args.use_amp)[0]
            print(f"Accuracy of the model on the {len(dataset_val)} test images: {test_stats['acc1']:.2%}")
            if max_accuracy < test_stats["acc1"]:
                max_accuracy = test_stats["acc1"]
                if args.output_dir and args.save_ckpt:
                    utils.save_model(
                        args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                        loss_scaler=loss_scaler, epoch="best", model_ema=model_ema)
            print(f'Max accuracy: {max_accuracy:.2%}')

            if log_writer is not None:
                log_writer.update(test_acc1=test_stats['acc1'], head="perf", step=epoch)
                # log_writer.update(test_acc5=test_stats['acc5'], head="perf", step=epoch)
                log_writer.update(test_loss=test_stats['loss'], head="perf", step=epoch)

            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         **{f'test_{k}': v for k, v in test_stats.items()},
                         'epoch': epoch,
                         'n_parameters': n_parameters}
            
            # repeat testing routines for EMA, if ema eval is turned on
            if args.model_ema and args.model_ema_eval:
                test_stats_ema = evaluate(data_loader_val, model_ema.ema, device, use_amp=args.use_amp)[0]

                print(f"Accuracy of the model EMA on {len(dataset_val)} test images: {test_stats_ema['acc1']:.2%}")
                if max_accuracy_ema < test_stats_ema["acc1"]:
                    max_accuracy_ema = test_stats_ema["acc1"]
                    if args.output_dir and args.save_ckpt:
                        utils.save_model(
                            args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                            loss_scaler=loss_scaler, epoch="best-ema", model_ema=model_ema)
                    print(f'Max EMA accuracy: {max_accuracy_ema:.2%}')
                if log_writer is not None:
                    log_writer.update(test_acc1_ema=test_stats_ema['acc1'], head="perf", step=epoch)
                log_stats.update({**{f'test_{k}_ema': v for k, v in test_stats_ema.items()}})
        else:
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}
        
        if args.output_dir and utils.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':

    parser = argparse.ArgumentParser('Fine-tuning', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir: Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    main(args)