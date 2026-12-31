TYPE=$1
SEED=$2
LOAD_DIR=$3

NAME=${TYPE}_salient_seed${SEED}

python run_salient.py --do_train \
--data_dir dataset/docred \
--transformer_type bert \
--model_name_or_path bert-base-cased \
--display_name ${NAME} \
--save_path ${NAME} \
--train_file train_annotated.json \
--dev_file dev.json \
--train_batch_size 4 \
--test_batch_size 8 \
--gradient_accumulation_steps 1 \
--num_labels 4 \
--lr_transformer 5e-5 \
--max_grad_norm 1.0 \
--warmup_ratio 0.3 \
--num_train_epochs 10.0 \
--seed ${SEED} \
--salient_standard max_relation \
--load_path ${LOAD_DIR} \
