TYPE=$1
LAMBDA=$2
SEED=$3
KG_ALPHA=100

NAME=${TYPE}_twice_lambda${LAMBDA}_seed${SEED}_alpha${KG_ALPHA}

python run_twice.py --do_train \
--data_dir dataset/docred \
--transformer_type bert \
--model_name_or_path bert-base-cased \
--display_name ${NAME} \
--save_path ${NAME} \
--train_file train_annotated_max_relation_sparse.json \
--dev_file dev_with_salients_sparse.json \
--train_batch_size 4 \
--test_batch_size 8 \
--gradient_accumulation_steps 1 \
--num_labels 4 \
--lr_transformer 5e-5 \
--max_grad_norm 1.0 \
--evi_thresh 0.2 \
--evi_lambda ${LAMBDA} \
--warmup_ratio 0.06 \
--num_train_epochs 30.0 \
--seed ${SEED} \
--num_class 97 \
--train_result_file dataset/docred/train_annotated_max_relation_dense_results.json \
--dev_result_file dataset/docred/dev_with_salients_dense_results.json \
--kg_alpha ${KG_ALPHA}

