#!/bin/bash

## --------------------------- autodl vpn -------------------------------
source /etc/network_turbo

## ------------------------ run tensorboard ------------------------------
tensorboard --logdir logs/runs


## ----------------------- backbone pretrain -----------------------------
# ---------------------------- run BPRMF ---------------------------------
python main.py --model BPRMF --dataset gowalla --task cf --mode train --tensorboard
python main.py --model BPRMF --dataset baby --task cf --mode train --tensorboard
python main.py --model BPRMF --dataset XING --task cf --mode train --tensorboard
python main.py --model BPRMF --dataset CiteULike --task cf --mode train --tensorboard
python main.py --model BPRMF --dataset MovieLens-1M --task cf --mode train --tensorboard
python main.py --model BPRMF --dataset MovieLens-1M-v2 --task cf --mode train --tensorboard
python main.py --model BPRMF --dataset MovieLens-20M --task cf --mode train --tensorboard
python main.py --model BPRMF --dataset VG --task cf --mode train --tensorboard


# --------------------------- run LightGCN --------------------------------
python main.py --model LightGCN --dataset gowalla --task cf_graph --mode train --tensorboard --pretrained
python main.py --model LightGCN --dataset baby --task cf_graph --mode train --tensorboard
python main.py --model LightGCN --dataset XING --task cf_graph --mode train --tensorboard
python main.py --model LightGCN --dataset CiteULike --task cf_graph --mode train --tensorboard
python main.py --model LightGCN --dataset MovieLens-1M --task cf_graph --mode train --tensorboard --pretrained
python main.py --model LightGCN --dataset MovieLens-1M-v2 --task cf_graph --mode train --tensorboard --pretrained
python main.py --model LightGCN --dataset MovieLens-20M --task cf_graph --mode train --tensorboard
python main.py --model LightGCN --dataset VG --task cf_graph --mode train --tensorboard --pretrained


# --------------------------- run SimGCL --------------------------------
python main.py --model SimGCL --dataset gowalla --task cf_graph --mode train --tensorboard
python main.py --model SimGCL --dataset baby --task cf_graph --mode train --tensorboard
python main.py --model SimGCL --dataset XING --task cf_graph --mode train --tensorboard
python main.py --model SimGCL --dataset CiteULike --task cf_graph --mode train --tensorboard
python main.py --model SimGCL --dataset MovieLens-1M --task cf_graph --mode train --tensorboard
python main.py --model SimGCL --dataset MovieLens-20M --task cf_graph --mode train --tensorboard
python main.py --model SimGCL --dataset VG --task cf_graph --mode train --tensorboard


## ---------------------- cold item start task -------------------------
# --------------------------- run Random --------------------------------
python main.py --model Random --dataset XING         --task bwc --backbone BPRMF --mode train
python main.py --model Random --dataset CiteULike    --task bwc --backbone BPRMF --mode train
python main.py --model Random --dataset MovieLens-1M --task bwc --backbone BPRMF --mode train
python main.py --model Random --dataset VG           --task bwc --backbone BPRMF --mode train

python main.py --model Random --dataset XING         --task bwc --backbone LightGCN --mode train
python main.py --model Random --dataset CiteULike    --task bwc --backbone LightGCN --mode train
python main.py --model Random --dataset MovieLens-1M --task bwc --backbone LightGCN --mode train
python main.py --model Random --dataset VG           --task bwc --backbone LightGCN --mode train

python main.py --model Random --dataset XING         --task bwc --backbone BPRMF --mode grid
python main.py --model Random --dataset CiteULike    --task bwc --backbone BPRMF --mode grid
python main.py --model Random --dataset MovieLens-1M --task bwc --backbone BPRMF --mode grid
python main.py --model Random --dataset VG           --task bwc --backbone BPRMF --mode grid

python main.py --model Random --dataset XING         --task bwc --backbone LightGCN --mode grid
python main.py --model Random --dataset CiteULike    --task bwc --backbone LightGCN --mode grid
python main.py --model Random --dataset MovieLens-1M --task bwc --backbone LightGCN --mode grid
python main.py --model Random --dataset VG           --task bwc --backbone LightGCN --mode grid


# --------------------------- run GoRec --------------------------------
python main.py --model GoRec --dataset baby --task cold_item_start --mode train --tensorboard
python main.py --model GoRec --dataset CiteULike --task cold_item_start --mode train --tensorboard

python main.py --model GoRec --dataset CiteULike --task bwc --mode train --tensorboard
python main.py --model GoRec --dataset MovieLens-1M --task bwc --mode train --tensorboard

python main.py --model GoRec --dataset XING      --task bwc --backbone BPRMF --mode grid
python main.py --model GoRec --dataset CiteULike --task bwc --backbone BPRMF --mode grid

python main.py --model GoRec --dataset XING      --task bwc --backbone LightGCN --mode grid
python main.py --model GoRec --dataset CiteULike --task bwc --backbone LightGCN --mode grid


# --------------------------- run CVAR --------------------------------
python main.py --model CVAR --dataset baby --task cold_item_start --mode train --tensorboard
python main.py --model CVAR --dataset CiteULike --task cold_item_start --mode train --tensorboard

python main.py --model CVAR --dataset CiteULike --task bwc --mode train --tensorboard
python main.py --model CVAR --dataset MovieLens-1M --task bwc --mode train --tensorboard

python main.py --model CVAR --dataset XING      --task bwc --backbone BPRMF --mode grid
python main.py --model CVAR --dataset CiteULike --task bwc --backbone BPRMF --mode grid

python main.py --model CVAR --dataset XING      --task bwc --backbone LightGCN --mode grid
python main.py --model CVAR --dataset CiteULike --task bwc --backbone LightGCN --mode grid


# --------------------------- run CVAE --------------------------------
python main.py --model CVAE --dataset baby --task cold_item_start --mode train --tensorboard
python main.py --model CVAE --dataset CiteULike --task cold_item_start --mode train --tensorboard

python main.py --model CVAE --dataset XING         --task bwc --backbone BPRMF --mode train --tensorboard
python main.py --model CVAE --dataset CiteULike    --task bwc --backbone BPRMF --mode train --tensorboard
python main.py --model CVAE --dataset MovieLens-1M --task bwc --backbone BPRMF --mode train --tensorboard
python main.py --model CVAE --dataset VG           --task bwc --backbone BPRMF --mode train --tensorboard

python main.py --model CVAE --dataset XING         --task bwc --backbone LightGCN --mode train --tensorboard
python main.py --model CVAE --dataset CiteULike    --task bwc --backbone LightGCN --mode train --tensorboard
python main.py --model CVAE --dataset MovieLens-1M --task bwc --backbone LightGCN --mode train --tensorboard
python main.py --model CVAE --dataset VG           --task bwc --backbone LightGCN --mode train --tensorboard

python main.py --model CVAE --dataset VG --task bwc --mode grid

python main.py --model CVAE --dataset XING      --task bwc --backbone BPRMF --mode grid
python main.py --model CVAE --dataset CiteULike --task bwc --backbone BPRMF --mode grid

python main.py --model CVAE --dataset XING      --task bwc --backbone LightGCN --mode grid
python main.py --model CVAE --dataset CiteULike --task bwc --backbone LightGCN --mode grid


# --------------------------- run DropoutNet ----------------------------
python main.py --model DropoutNet --dataset baby --task cold_item_start --mode train --tensorboard
python main.py --model DropoutNet --dataset CiteULike --task cold_item_start --mode train --tensorboard

python main.py --model DropoutNet --dataset CiteULike       --task bwc --backbone BPRMF --mode train --tensorboard
python main.py --model DropoutNet --dataset MovieLens-1M    --task bwc --backbone BPRMF --mode train --tensorboard
python main.py --model DropoutNet --dataset MovieLens-1M-v2 --task bwc --backbone BPRMF --mode train --tensorboard

python main.py --model DropoutNet --dataset XING      --task bwc --backbone BPRMF --mode grid
python main.py --model DropoutNet --dataset CiteULike --task bwc --backbone BPRMF --mode grid

python main.py --model DropoutNet --dataset XING      --task bwc --backbone LightGCN --mode grid
python main.py --model DropoutNet --dataset CiteULike --task bwc --backbone LightGCN --mode grid


# --------------------------- run CLCRec --------------------------------
python main.py --model CLCRec --dataset baby --task both --mode train --tensorboard
python main.py --model CLCRec --dataset XING --task both --mode train --tensorboard
python main.py --model CLCRec --dataset CiteULike --task both --mode train --tensorboard
python main.py --model CLCRec --dataset MovieLens-1M --task both --mode train --tensorboard
python main.py --model CLCRec --dataset MovieLens-20M --task both --mode train --tensorboard
python main.py --model CLCRec --dataset VG --task both --mode train --tensorboard

python main.py --model CLCRec --dataset XING      --task both --backbone BPRMF --mode grid
python main.py --model CLCRec --dataset CiteULike --task both --backbone BPRMF --mode grid

python main.py --model CLCRec --dataset XING      --task both --backbone LightGCN --mode grid
python main.py --model CLCRec --dataset CiteULike --task both --backbone LightGCN --mode grid


# --------------------------- run CCFCRec --------------------------------
python main.py --model CCFCRec --dataset baby --task sc_both --mode train --tensorboard
python main.py --model CCFCRec --dataset XING --task sc_both --mode train --tensorboard
python main.py --model CCFCRec --dataset CiteULike --task sc_both --mode train --tensorboard
python main.py --model CCFCRec --dataset MovieLens-1M --task sc_both --mode train --tensorboard
python main.py --model CCFCRec --dataset MovieLens-20M --task sc_both --mode train --tensorboard

python main.py --model CCFCRec --dataset XING      --task sc_both --backbone BPRMF --mode grid
python main.py --model CCFCRec --dataset CiteULike --task sc_both --backbone BPRMF --mode grid

python main.py --model CCFCRec --dataset XING      --task sc_both --backbone LightGCN --mode grid
python main.py --model CCFCRec --dataset CiteULike --task sc_both --backbone LightGCN --mode grid


# --------------------------- run GAR -----------------------------------
python main.py --model GAR --dataset baby --task cold_item_start --mode train --tensorboard  # original GAR
python main.py --model GAR --dataset baby --task cold_item_start_bpr --mode train --tensorboard  # simplified GARv2, `model_class_name` need to be changed before running in `model.yaml` 
python main.py --model GAR --dataset VG --task cold_item_start_bpr --mode train --tensorboard  # simplified GARv2, `model_class_name` need to be changed before running in `model.yaml` 

python main.py --model GAR --dataset CiteULike --task bwc_bpr --mode train --tensorboard  # simplified GARv2, `model_class_name` need to be changed before running in `model.yaml` 

python main.py --model GAR --dataset XING      --task bwc_bpr --backbone BPRMF --mode grid
python main.py --model GAR --dataset CiteULike --task bwc_bpr --backbone BPRMF --mode grid

python main.py --model GAR --dataset XING      --task bwc_bpr --backbone LightGCN --mode grid
python main.py --model GAR --dataset CiteULike --task bwc_bpr --backbone LightGCN --mode grid


# --------------------------- run ALDI -----------------------------------
python main.py --model ALDI --dataset baby          --task cold_item_start_bpr --mode train --tensorboard
python main.py --model ALDI --dataset XING          --task cold_item_start_bpr --mode train --tensorboard
python main.py --model ALDI --dataset CiteULike     --task cold_item_start_bpr --mode train --tensorboard
python main.py --model ALDI --dataset MovieLens-20M --task cold_item_start_bpr --mode train --tensorboard
python main.py --model ALDI --dataset VG            --task cold_item_start_bpr --mode train --tensorboard

python main.py --model ALDI --dataset XING            --task bwc_bpr --backbone BPRMF --mode train --tensorboard
python main.py --model ALDI --dataset CiteULike       --task bwc_bpr --backbone BPRMF --mode train --tensorboard
python main.py --model ALDI --dataset MovieLens-1M    --task bwc_bpr --backbone BPRMF --mode train --tensorboard
python main.py --model ALDI --dataset MovieLens-1M-v2 --task bwc_bpr --backbone BPRMF --mode train --tensorboard
python main.py --model ALDI --dataset MovieLens-20M   --task bwc_bpr --backbone BPRMF --mode train --tensorboard
python main.py --model ALDI --dataset VG              --task bwc_bpr --backbone BPRMF --mode train --tensorboard

python main.py --model ALDI --dataset XING          --task bwc_bpr --backbone LightGCN --mode train --tensorboard
python main.py --model ALDI --dataset CiteULike     --task bwc_bpr --backbone LightGCN --mode train --tensorboard
python main.py --model ALDI --dataset MovieLens-1M  --task bwc_bpr --backbone LightGCN --mode train --tensorboard
python main.py --model ALDI --dataset MovieLens-20M --task bwc_bpr --backbone LightGCN --mode train --tensorboard
python main.py --model ALDI --dataset VG            --task bwc_bpr --backbone LightGCN --mode train --tensorboard

python main.py --model ALDI --dataset XING      --task bwc_bpr --backbone BPRMF --mode grid
python main.py --model ALDI --dataset CiteULike --task bwc_bpr --backbone BPRMF --mode grid

python main.py --model ALDI --dataset XING      --task bwc_bpr --backbone LightGCN --mode grid
python main.py --model ALDI --dataset CiteULike --task bwc_bpr --backbone LightGCN --mode grid


# --------------------------- run USIM ----------------------------------
## ------------------------- USIM - MLP ---------------------------------
python main.py --model USIM-MLP --dataset XING            --task cold_item_start --backbone BPRMF --mode train --tensorboard  # need backbone
python main.py --model USIM-MLP --dataset CiteULike       --task cold_item_start --backbone BPRMF --mode train --tensorboard  # need backbone
python main.py --model USIM-MLP --dataset MovieLens-1M    --task cold_item_start --backbone BPRMF --mode train --tensorboard  # need backbone
python main.py --model USIM-MLP --dataset MovieLens-1M-v2 --task cold_item_start --backbone BPRMF --mode train --tensorboard  # need backbone
python main.py --model USIM-MLP --dataset MovieLens-20M   --task cold_item_start --backbone BPRMF --mode train --tensorboard  # need backbone
python main.py --model USIM-MLP --dataset VG              --task cold_item_start --backbone BPRMF --mode train --tensorboard  # need backbone

python main.py --model USIM-MLP --dataset XING            --task cold_item_start --backbone LightGCN --mode train --tensorboard  # need backbone
python main.py --model USIM-MLP --dataset CiteULike       --task cold_item_start --backbone LightGCN --mode train --tensorboard  # need backbone
python main.py --model USIM-MLP --dataset MovieLens-1M    --task cold_item_start --backbone LightGCN --mode train --tensorboard  # need backbone
python main.py --model USIM-MLP --dataset MovieLens-1M-v2 --task cold_item_start --backbone LightGCN --mode train --tensorboard  # need backbone
python main.py --model USIM-MLP --dataset MovieLens-20M   --task cold_item_start --backbone LightGCN --mode train --tensorboard  # need backbone
python main.py --model USIM-MLP --dataset VG              --task cold_item_start --backbone LightGCN --mode train --tensorboard  # need backbone

python main.py --model USIM-MLP --dataset XING      --task bwc --backbone BPRMF --mode grid
python main.py --model USIM-MLP --dataset CiteULike --task bwc --backbone BPRMF --mode grid

python main.py --model USIM-MLP --dataset XING      --task bwc --backbone LightGCN --mode grid
python main.py --model USIM-MLP --dataset CiteULike --task bwc --backbone LightGCN --mode grid

## -------------------------- USIM --------------------------------------
python main.py --model USIM --dataset XING            --task rl --backbone BPRMF --mode train --tensorboard  # vGPU-48G
python main.py --model USIM --dataset CiteULike       --task rl --backbone BPRMF --mode train --tensorboard  # vGPU-48G
python main.py --model USIM --dataset MovieLens-1M    --task rl --backbone BPRMF --mode train --tensorboard  # H800
python main.py --model USIM --dataset MovieLens-1M-v2 --task rl --backbone BPRMF --mode train --tensorboard  # H800
python main.py --model USIM --dataset MovieLens-20M   --task rl --backbone BPRMF --mode train --tensorboard  # H800
python main.py --model USIM --dataset VG              --task rl --backbone BPRMF --mode train --tensorboard

python main.py --model USIM --dataset XING            --task rl --backbone LightGCN --mode train --tensorboard  # vGPU-48G
python main.py --model USIM --dataset CiteULike       --task rl --backbone LightGCN --mode train --tensorboard  # vGPU-48G
python main.py --model USIM --dataset MovieLens-1M    --task rl --backbone LightGCN --mode train --tensorboard  # H800
python main.py --model USIM --dataset MovieLens-1M-v2 --task rl --backbone LightGCN --mode train --tensorboard  # H800
python main.py --model USIM --dataset MovieLens-20M   --task rl --backbone LightGCN --mode train --tensorboard  # H800
python main.py --model USIM --dataset VG              --task rl --backbone LightGCN --mode train --tensorboard

python main.py --model USIM --dataset XING      --task rl --backbone BPRMF --mode grid
python main.py --model USIM --dataset CiteULike --task rl --backbone BPRMF --mode grid

python main.py --model USIM --dataset XING      --task rl --backbone LightGCN --mode grid
python main.py --model USIM --dataset CiteULike --task rl --backbone LightGCN --mode grid


# --------------------------- run MDCVAE --------------------------------
python main.py --model MDCVAE --dataset baby      --task cold_item_start --mode train --tensorboard
python main.py --model MDCVAE --dataset CiteULike --task both --mode train --tensorboard

python main.py --model MDCVAEv2 --dataset CiteULike --task bwc_bpr --mode train --tensorboard


# --------------------------- run DMCIR --------------------------------
python main.py --model DMCIR --dataset XING            --task bwc_bpr --backbone BPRMF --mode train
python main.py --model DMCIR --dataset CiteULike       --task bwc_bpr --backbone BPRMF --mode train
python main.py --model DMCIR --dataset MovieLens-1M    --task bwc_bpr --backbone BPRMF --mode train
python main.py --model DMCIR --dataset MovieLens-1M-v2 --task bwc_bpr --backbone BPRMF --mode train

python main.py --model DMCIR --dataset XING            --task bwc_bpr --backbone LightGCN --mode train
python main.py --model DMCIR --dataset CiteULike       --task bwc_bpr --backbone LightGCN --mode train
python main.py --model DMCIR --dataset MovieLens-1M    --task bwc_bpr --backbone LightGCN --mode train
python main.py --model DMCIR --dataset MovieLens-1M-v2 --task bwc_bpr --backbone LightGCN --mode train

python main.py --model DMCIR --dataset XING         --task bwc_bpr --backbone BPRMF --mode grid
python main.py --model DMCIR --dataset CiteULike    --task bwc_bpr --backbone BPRMF --mode grid
python main.py --model DMCIR --dataset MovieLens-1M --task bwc_bpr --backbone BPRMF --mode grid
python main.py --model DMCIR --dataset VG           --task bwc_bpr --backbone BPRMF --mode grid

python main.py --model DMCIR --dataset XING         --task bwc_bpr --backbone LightGCN --mode grid
python main.py --model DMCIR --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode grid
python main.py --model DMCIR --dataset MovieLens-1M --task bwc_bpr --backbone LightGCN --mode grid
python main.py --model DMCIR --dataset VG           --task bwc_bpr --backbone LightGCN --mode grid


# --------------------------- run CSDM --------------------------------
python main.py --model CSDM --dataset XING            --task bwc_bpr --backbone BPRMF --mode train
python main.py --model CSDM --dataset CiteULike       --task bwc_bpr --backbone BPRMF --mode train
python main.py --model CSDM --dataset MovieLens-1M    --task bwc_bpr --backbone BPRMF --mode train
python main.py --model CSDM --dataset MovieLens-1M-v2 --task bwc_bpr --backbone BPRMF --mode train

python main.py --model CSDM --dataset XING            --task bwc_bpr --backbone LightGCN --mode train
python main.py --model CSDM --dataset CiteULike       --task bwc_bpr --backbone LightGCN --mode train
python main.py --model CSDM --dataset MovieLens-1M    --task bwc_bpr --backbone LightGCN --mode train
python main.py --model CSDM --dataset MovieLens-1M-v2 --task bwc_bpr --backbone LightGCN --mode train

python main.py --model CSDM --dataset XING         --task bwc_bpr --backbone BPRMF --mode grid
python main.py --model CSDM --dataset CiteULike    --task bwc_bpr --backbone BPRMF --mode grid
python main.py --model CSDM --dataset MovieLens-1M --task bwc_bpr --backbone BPRMF --mode grid
python main.py --model CSDM --dataset VG           --task bwc_bpr --backbone BPRMF --mode grid

python main.py --model CSDM --dataset XING         --task bwc_bpr --backbone LightGCN --mode grid
python main.py --model CSDM --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode grid
python main.py --model CSDM --dataset MovieLens-1M --task bwc_bpr --backbone LightGCN --mode grid
python main.py --model CSDM --dataset VG           --task bwc_bpr --backbone LightGCN --mode grid


# --------------------------- run DDPM --------------------------------
python main.py --model DDPM --dataset XING            --task bwc_bpr --backbone BPRMF --mode train --tensorboard
python main.py --model DDPM --dataset CiteULike       --task bwc_bpr --backbone BPRMF --mode train --tensorboard
python main.py --model DDPM --dataset MovieLens-1M    --task bwc_bpr --backbone BPRMF --mode train --tensorboard
python main.py --model DDPM --dataset MovieLens-1M-v2 --task bwc_bpr --backbone BPRMF --mode train --tensorboard
python main.py --model DDPM --dataset VG              --task bwc_bpr --backbone BPRMF --mode train --tensorboard

python main.py --model DDPM --dataset XING         --task bwc_bpr --backbone LightGCN --mode train --tensorboard
python main.py --model DDPM --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode train --tensorboard
python main.py --model DDPM --dataset MovieLens-1M --task bwc_bpr --backbone LightGCN --mode train --tensorboard
python main.py --model DDPM --dataset VG           --task bwc_bpr --backbone LightGCN --mode train --tensorboard

python main.py --model DDPM --dataset XING         --task bwc_bpr --backbone BPRMF --mode grid
python main.py --model DDPM --dataset CiteULike    --task bwc_bpr --backbone BPRMF --mode grid
python main.py --model DDPM --dataset MovieLens-1M --task bwc_bpr --backbone BPRMF --mode grid
python main.py --model DDPM --dataset VG           --task bwc_bpr --backbone BPRMF --mode grid

python main.py --model DDPM --dataset XING         --task bwc_bpr --backbone LightGCN --mode grid
python main.py --model DDPM --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode grid
python main.py --model DDPM --dataset MovieLens-1M --task bwc_bpr --backbone LightGCN --mode grid
python main.py --model DDPM --dataset VG           --task bwc_bpr --backbone LightGCN --mode grid


# --------------------------- run LDM --------------------------------
python main.py --model LDM --dataset CiteULike    --task pipeline --backbone LightGCN --mode train


# --------------------------- run UDDPM --------------------------------
python main.py --model UDDPM --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode train

python main.py --model UDDPM --dataset CiteULike    --task bwc_bpr --backbone BPRMF --mode train


# --------------------------- run DisDDPM --------------------------------
python main.py --model DisDDPM --dataset CiteULike    --task pipeline --backbone LightGCN --mode train

python main.py --model DisDDPM --dataset XING            --task pipeline --backbone BPRMF --mode train
python main.py --model DisDDPM --dataset CiteULike       --task pipeline --backbone BPRMF --mode train
python main.py --model DisDDPM --dataset MovieLens-1M    --task pipeline --backbone BPRMF --mode train
python main.py --model DisDDPM --dataset MovieLens-1M-v2 --task pipeline --backbone BPRMF --mode train


# --------------------------- run DDIM --------------------------------
python main.py --model DDIM --dataset XING         --task bwc_bpr --backbone LightGCN --mode train
python main.py --model DDIM --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode train

python main.py --model DDIM --dataset XING         --task bwc_bpr --backbone BPRMF --mode train
python main.py --model DDIM --dataset CiteULike    --task bwc_bpr --backbone BPRMF --mode train
python main.py --model DDIM --dataset MovieLens-1M --task bwc_bpr --backbone BPRMF --mode train


# --------------------------- run DisDDIM --------------------------------
python main.py --model DisDDIM --dataset XING            --task pipeline --backbone LightGCN --mode train
python main.py --model DisDDIM --dataset CiteULike       --task pipeline --backbone LightGCN --mode train
python main.py --model DisDDIM --dataset MovieLens-1M-v2 --task pipeline --backbone LightGCN --mode train

python main.py --model DisDDIM --dataset XING            --task pipeline --backbone BPRMF --mode train
python main.py --model DisDDIM --dataset CiteULike       --task pipeline --backbone BPRMF --mode train
python main.py --model DisDDIM --dataset MovieLens-1M    --task pipeline --backbone BPRMF --mode train
python main.py --model DisDDIM --dataset MovieLens-1M-v2 --task pipeline --backbone BPRMF --mode train

python main.py --model DisDDIM --dataset XING            --task bwc_bpr --backbone LightGCN --mode grid --notify
python main.py --model DisDDIM --dataset CiteULike       --task bwc_bpr --backbone LightGCN --mode grid --notify
python main.py --model DisDDIM --dataset MovieLens-1M-v2 --task bwc_bpr --backbone LightGCN --mode grid --notify

python main.py --model DisDDIM --dataset XING            --task bwc_bpr --backbone BPRMF --mode grid --notify
python main.py --model DisDDIM --dataset CiteULike       --task bwc_bpr --backbone BPRMF --mode grid --notify
python main.py --model DisDDIM --dataset MovieLens-1M    --task bwc_bpr --backbone BPRMF --mode grid --notify
python main.py --model DisDDIM --dataset MovieLens-1M-v2 --task bwc_bpr --backbone BPRMF --mode grid --notify


# --------------------------- run FlowMatching --------------------------------
python main.py --model FlowMatching --dataset XING            --task pipeline --backbone LightGCN --mode train
python main.py --model FlowMatching --dataset CiteULike       --task pipeline --backbone LightGCN --mode train
python main.py --model FlowMatching --dataset MovieLens-1M-v2 --task pipeline --backbone LightGCN --mode train

python main.py --model FlowMatching --dataset XING            --task pipeline --backbone BPRMF --mode train
python main.py --model FlowMatching --dataset CiteULike       --task pipeline --backbone BPRMF --mode train
python main.py --model FlowMatching --dataset MovieLens-1M    --task pipeline --backbone BPRMF --mode train
python main.py --model FlowMatching --dataset MovieLens-1M-v2 --task pipeline --backbone BPRMF --mode train


# --------------------------- run SemDDIM --------------------------------
python main.py --model SemDDIM --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode train

python main.py --model SemDDIM --dataset XING         --task bwc_bpr --backbone BPRMF --mode train
python main.py --model SemDDIM --dataset CiteULike    --task bwc_bpr --backbone BPRMF --mode train
python main.py --model SemDDIM --dataset MovieLens-1M --task bwc_bpr --backbone BPRMF --mode train


# --------------------------- run SemDDIM --------------------------------
python main.py --model GANDDIM --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode train

python main.py --model GANDDIM --dataset XING         --task bwc_bpr --backbone BPRMF --mode train
python main.py --model GANDDIM --dataset CiteULike    --task bwc_bpr --backbone BPRMF --mode train
python main.py --model GANDDIM --dataset MovieLens-1M --task bwc_bpr --backbone BPRMF --mode train


# --------------------------- run GeoDDIM --------------------------------
python main.py --model GeoDDIM --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode train

python main.py --model GeoDDIM --dataset XING         --task bwc_bpr --backbone BPRMF --mode train
python main.py --model GeoDDIM --dataset CiteULike    --task bwc_bpr --backbone BPRMF --mode train
python main.py --model GeoDDIM --dataset MovieLens-1M --task bwc_bpr --backbone BPRMF --mode train


# --------------------------- run ResDDIM --------------------------------
python main.py --model ResDDIM --dataset XING            --task pipeline --backbone LightGCN --mode train
python main.py --model ResDDIM --dataset CiteULike       --task pipeline --backbone LightGCN --mode train
python main.py --model ResDDIM --dataset MovieLens-1M-v2 --task pipeline --backbone LightGCN --mode train

python main.py --model ResDDIM --dataset XING            --task pipeline --backbone BPRMF --mode train
python main.py --model ResDDIM --dataset CiteULike       --task pipeline --backbone BPRMF --mode train
python main.py --model ResDDIM --dataset MovieLens-1M    --task pipeline --backbone BPRMF --mode train
python main.py --model ResDDIM --dataset MovieLens-1M-v2 --task pipeline --backbone BPRMF --mode train


# --------------------------- run CRDDIM --------------------------------
python main.py --model CRDDIM --dataset XING         --task bwc_bpr --backbone LightGCN --mode train
python main.py --model CRDDIM --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode train

python main.py --model CRDDIM --dataset XING         --task bwc_bpr --backbone BPRMF --mode train
python main.py --model CRDDIM --dataset CiteULike    --task bwc_bpr --backbone BPRMF --mode train
python main.py --model CRDDIM --dataset MovieLens-1M --task bwc_bpr --backbone BPRMF --mode train


# --------------------------- run MIDDIM --------------------------------
python main.py --model MIDDIM --dataset XING         --task bwc_bpr --backbone LightGCN --mode train
python main.py --model MIDDIM --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode train

python main.py --model MIDDIM --dataset XING         --task bwc_bpr --backbone BPRMF --mode train
python main.py --model MIDDIM --dataset CiteULike    --task bwc_bpr --backbone BPRMF --mode train
python main.py --model MIDDIM --dataset MovieLens-1M --task bwc_bpr --backbone BPRMF --mode train

python main.py --model MIDDIM --dataset XING         --task bwc_bpr_hist --backbone LightGCN --mode train
python main.py --model MIDDIM --dataset CiteULike    --task bwc_bpr_hist --backbone LightGCN --mode train

python main.py --model MIDDIM --dataset XING         --task bwc_bpr_hist --backbone BPRMF --mode train
python main.py --model MIDDIM --dataset CiteULike    --task bwc_bpr_hist --backbone BPRMF --mode train
python main.py --model MIDDIM --dataset MovieLens-1M --task bwc_bpr_hist --backbone BPRMF --mode train

python main.py --model MIDDIM --dataset XING         --task bwc_bpr_hist --backbone LightGCN --mode grid --notify
python main.py --model MIDDIM --dataset CiteULike    --task bwc_bpr_hist --backbone LightGCN --mode grid --notify

python main.py --model MIDDIM --dataset XING         --task bwc_bpr_hist --backbone BPRMF --mode grid --notify
python main.py --model MIDDIM --dataset CiteULike    --task bwc_bpr_hist --backbone BPRMF --mode grid --notify
python main.py --model MIDDIM --dataset MovieLens-1M --task bwc_bpr_hist --backbone BPRMF --mode grid --notify

python main.py --model MIDDIM --dataset XING         --task bwc_bpr --backbone LightGCN --mode grid --notify
python main.py --model MIDDIM --dataset CiteULike    --task bwc_bpr --backbone LightGCN --mode grid --notify

python main.py --model MIDDIM --dataset XING         --task bwc_bpr --backbone BPRMF --mode grid --notify
python main.py --model MIDDIM --dataset CiteULike    --task bwc_bpr --backbone BPRMF --mode grid --notify
