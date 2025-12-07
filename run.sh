#!/bin/bash

# --------------------------- autodl vpn -----------------------------
# source /etc/network_turbo

# --------------------------- run tensorboard --------------------------------
# tensorboard --logdir logs/runs

# --------------------------- run LightGCN --------------------------------
python main.py --model lightgcn --dataset gowalla --task cf_graph --mode train --tensorboard
# python main.py --model lightgcn --dataset gowalla --task cf_graph --mode train --tensorboard --pretrained

# python main.py --model lightgcn --dataset baby --task cf_graph --mode train --tensorboard
