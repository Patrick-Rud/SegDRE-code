NAME=$1
MODEL_DIR=$2
SPLIT=$3
RESULT_FILE=$4
KG_ALPHA=$5


python run_twice.py --data_dir dataset/docred \
--transformer_type bert \
--model_name_or_path bert-base-cased \
--display_name  ${NAME}_${RESULT_FILE}_${KG_ALPHA} \
--load_path ${MODEL_DIR} \
--eval_mode single \
--test_file ${SPLIT}.json \
--test_batch_size 8 \
--num_labels 4 \
--evi_thresh 0.2 \
--num_class 97 \
--dev_result_file ${RESULT_FILE} \
--kg_alpha ${KG_ALPHA} \
