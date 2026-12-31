# SegDRE

## Requirements

Packages listed below are required.

- Python (tested on 3.9.25)
- CUDA (tested on 12.8)
- [PyTorch](http://pytorch.org/) (tested on 2.7.1)
- [Transformers](https://github.com/huggingface/transformers) (tested on 4.52.4)
- numpy (tested on 1.22.4)
- [opt-einsum](https://github.com/dgasmith/opt_einsum) (tested on 3.4.0)
- swanlab
- ujson
- tqdm

## Dataset

The [DocRED](https://www.aclweb.org/anthology/P19-1074/) dataset can be downloaded following the instructions at [link](https://github.com/thunlp/DocRED/tree/master/data). The expected structure of files is:

```
DREEAM
 |-- dataset
 |    |-- docred
 |    |    |-- train_annotated.json
 |    |    |-- train_distant.json
 |    |    |-- dev.json
 |    |    |-- test.json
 |    |    |-- (train_revised.json)
 |    |    |-- (dev_revised.json)
 |    |    |-- (test_revised.json)
 |-- meta
 |    |-- rel2id.json
 |    |-- rel_info.json

```

## Training

### Base model

First, we train the base model by running:
```bash
bash scripts/run_bert.sh ${name} ${lambda} ${seed}
```

### Salient Entity Identification

We train the model using parameters from another trained DocRE model, run:

```bash
bash scripts/train_salient.sh ${name} ${seed} ${base_model_dir}
```

where `${base_model_dir}` is the path to the base model's checkpoint.

### Dense RE

Before dense RE, we mark the salient entity for each doc using the salient model produced last stage, run:

```bash
bash scripts/infer_salient.sh ${name} ${salient_model_dir} dev
```
where the `${salient_model_dir}` is the path to the salient identification model's checkpoint. Then move the marked dev set from model directory to data directory by running:

```bash
mv ${salient_model_dir}/dev_with_salients.json ${data_dir}/
```

Then run the following command to split datasets:

```bash
python salient.py
```

And then train dense RE model by running:

```bash
bash scripts/train_dense.sh ${name} ${lambda} ${seed}
```

### Sparse RE

To train sparse RE model, run below:

```bash
bash scripts/train_twice.sh ${name} ${lambda} ${seed}
```

## Evaluation

### Dev

First run below using infered dense prediction to get sparse RE model's results.

```bash
bash scripts/infer_twice.sh ${name} ${sparse_model_dir} dev ${dense_model_dir}/results.json 100
```

where `${sparse_model_dir}` is the the path to the sparse RE model checkpoint. Then we mv both dense and sparse RE's predictions to base model's directory:

```bash
mv ${dense_model_dir}/topk_results.json ${base_model_dir}/topk_results_dense.json
mv ${sparse_model_dir}/topk_results.json ${base_model_dir}/topk_results_sparse.json
```

Then run below to tune the thresh tuple

```bash
bash scripts/isf_bert.sh ${name} ${base_model_dir} dev
```

### Test

1. mark the salient entities in test set:

```bash
bash scripts/infer_salient.sh ${name} ${salient_model_dir} test
mv ${salient_model_dir}/test_with_salients.json ${data_dir}/
```

2. dense RE model makes predictions:

```bash
bash scripts/infer_dense.sh ${name} ${dense_model_dir} test
mv ${dense_model_dir}/topk_results.json ${base_model_dir}/topk_results_dense.json
```

3. sparse RE model makes predictions:

```bash
bash scripts/infer_twice.sh ${name} ${sparse_model_dir} test ${dense_model_dir}/results.json 100
mv ${sparse_model_dir}/topk_results.json ${base_model_dir}/topk_results_sparse.json
```

4. merge:

```bash
bash scripts/isf_bert.sh ${name} ${base_model_dir} test
```

The final results is `${base_model_dir}/fused_results.json`, which could be submitted to [codalab](https://codalab.lisn.upsaclay.fr/competitions/365#participate).
