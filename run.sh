#!/bin/bash

## --------------------------- autodl vpn -------------------------------
source /etc/network_turbo

## ------------------------ run tensorboard ------------------------------
tensorboard --logdir logs/runs


## ----------------------- backbone pretrain -----------------------------
# ---------------------------- run BPRMF ---------------------------------
python main.py --model bprmf --dataset gowalla --task cf --mode train --tensorboard
python main.py --model bprmf --dataset XING --task cf --mode train --tensorboard
python main.py --model bprmf --dataset CiteULike --task cf --mode train --tensorboard


# --------------------------- run LightGCN --------------------------------
python main.py --model lightgcn --dataset gowalla --task cf_graph --mode train --tensorboard --pretrained
python main.py --model lightgcn --dataset baby --task cf_graph --mode train --tensorboard
python main.py --model lightgcn --dataset XING --task cf_graph --mode train --tensorboard
python main.py --model lightgcn --dataset CiteULike --task cf_graph --mode train --tensorboard
python main.py --model lightgcn --dataset MovieLens-20M --task cf_graph --mode train --tensorboard
python main.py --model lightgcn --dataset VG --task cf_graph --mode train --tensorboard

# --------------------------- run SimGCL --------------------------------
python main.py --model simgcl --dataset gowalla --task cf_graph --mode train --tensorboard
python main.py --model simgcl --dataset baby --task cf_graph --mode train --tensorboard
python main.py --model simgcl --dataset XING --task cf_graph --mode train --tensorboard
python main.py --model simgcl --dataset CiteULike --task cf_graph --mode train --tensorboard


## ----------------------- cold item start task -------------------------
# --------------------------- run GoRec --------------------------------
python main.py --model gorec --dataset baby --task cold_item_start --mode train --tensorboard


# --------------------------- run CVAR --------------------------------
python main.py --model cvar --dataset baby --task cold_item_start --mode train --tensorboard


# --------------------------- run CVAE --------------------------------
python main.py --model cvae --dataset baby --task cold_item_start --mode train --tensorboard


# --------------------------- run DropoutNet ----------------------------
python main.py --model dropoutnet --dataset baby --task cold_item_start --mode train --tensorboard


# --------------------------- run CLCRec --------------------------------
python main.py --model clcrec --dataset baby --task both --mode train --tensorboard
python main.py --model clcrec --dataset XING --task both --mode train --tensorboard
python main.py --model clcrec --dataset CiteULike --task both --mode train --tensorboard
python main.py --model clcrec --dataset Movielens-20M --task both --mode train --tensorboard


# --------------------------- run GAR -----------------------------------
python main.py --model gar --dataset baby --task cold_item_start --mode train  # original GAR
python main.py --model gar --dataset baby --task cold_item_start_bpr --mode train  # simplified GARv2, `model_class_name` need to be changed before running in `model.yaml` 


# --------------------------- run ALDI -----------------------------------
python main.py --model aldi --dataset baby --task cold_item_start_bpr --mode train --tensorboard
python main.py --model aldi --dataset XING --task cold_item_start_bpr --mode train --tensorboard
python main.py --model aldi --dataset CiteULike --task cold_item_start_bpr --mode train --tensorboard
python main.py --model aldi --dataset Movielens-20M --task cold_item_start_bpr --mode train --tensorboard
python main.py --model aldi --dataset VG --task cold_item_start_bpr --mode train --tensorboard


# --------------------------- run USIM -----------------------------------
## ------------------------- USIM - MLP ---------------------------------
python main.py --model usim-mlp --dataset CiteULike --task cold_item_start --mode train   # need backbone
## -------------------------- USIM --------------------------------------
python main.py --model usim --dataset CiteULike --task rl --mode train
