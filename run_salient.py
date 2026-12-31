import argparse
import os
import datetime

import numpy as np
import torch
import ujson as json
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer
from torch.optim import AdamW
from transformers.optimization import get_linear_schedule_with_warmup

from args import add_args
from model_salient import DocREModel
from utils import set_seed, collate_fn_salient, create_directory
from prepro import read_docred_salient, read_docred
from evaluation import to_official, official_evaluate, merge_results
from salient import add_salient_sign_to_dataset
import swanlab
from tqdm import tqdm

import pandas as pd
import pickle

def load_input(batch, device, tag="dev"):
    # labels = batch[2].to(device)
    # count_labels = labels[:, 1:].sum(dim=-1)

    input = {'input_ids': batch[0].to(device),
            'attention_mask': batch[1].to(device),
            'labels': batch[2].to(device),
            'entity_pos': batch[3],
            'hts': batch[4],
            'sent_pos': batch[5],
            'sent_labels': batch[6].to(device), # if (not batch[6] is None) and (batch[7] is None) else None,
            # 'teacher_attns': batch[7].to(device) if not batch[7] is None else None,
            'salient_ents':batch[7].to(device),
            'rel_counts': batch[8].to(device),
            'ent_rel_count': batch[9],
            'tag': tag,
            # 'count_labels': count_labels
            } 

    return input

def train(args, model, train_features, dev_features):

    def finetune(features, optimizer, num_epoch, num_steps):
        best_score = -1
        train_dataloader = DataLoader(features, batch_size=args.train_batch_size, shuffle=True, collate_fn=collate_fn_salient, drop_last=True)
        train_iterator = range(int(num_epoch))
        total_steps = int(len(train_dataloader) * num_epoch // args.gradient_accumulation_steps)
        warmup_steps = int(total_steps * args.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        scaler = GradScaler()
        print("Total steps: {}".format(total_steps))
        print("Warmup steps: {}".format(warmup_steps))
        for epoch in tqdm(train_iterator, desc='Train epoch'):
            for step, batch in enumerate(train_dataloader):
                model.zero_grad()
                optimizer.zero_grad()
                model.train()

                inputs = load_input(batch, args.device)  
                outputs = model(**inputs)

                # loss = []

                loss = [outputs["loss"]["rel_loss"]]
                loss.append(outputs["loss"]["sa_loss"])
                if inputs["sent_labels"] != None:
                    loss.append(outputs["loss"]["evi_loss"] * args.evi_lambda)

                loss = sum(loss) / args.gradient_accumulation_steps
                
                scaler.scale(loss).backward()

                if step % args.gradient_accumulation_steps == 0:
                    if args.max_grad_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    model.zero_grad()
                    num_steps += 1
                    
                swanlab.log(outputs["loss"], step=num_steps)
                
                # if (step + 1) == len(train_dataloader) or (args.evaluation_steps > 0 and num_steps % args.evaluation_steps == 0 and step % args.gradient_accumulation_steps == 0):
                if (step + 1) == len(train_dataloader) or (args.evaluation_steps > 0 and num_steps % args.evaluation_steps == 0 and step % args.gradient_accumulation_steps == 0) or (epoch == 0 and step == 0):

                    dev_scores, dev_output, official_results, results, sa_preds = evaluate(args, model, dev_features, tag="dev")
                    swanlab.log(dev_scores, step=num_steps)
                    
                    print(dev_output)
                    # if dev_scores["dev_acc"] > best_score:
                        # best_score = dev_scores["dev_acc"]
                    if dev_scores["dev_saliency"] > best_score:
                        best_score = dev_scores["dev_saliency"]

                        best_offi_results = official_results
                        best_results = results
                        best_output = dev_output

                        ckpt_file = os.path.join(args.save_path, "best.ckpt")
                        print(f"saving model checkpoint into {ckpt_file} ...")
                        torch.save(model.state_dict(), ckpt_file)
                        
                    if epoch == train_iterator[-1]: # last epoch

                        ckpt_file = os.path.join(args.save_path, "last.ckpt")
                        print(f"saving model checkpoint into {ckpt_file} ...")
                        torch.save(model.state_dict(), ckpt_file)
                        
                        pred_file = os.path.join(args.save_path, args.pred_file)
                        score_file = os.path.join(args.save_path, "scores.csv")
                        results_file = os.path.join(args.save_path, f"topk_{args.pred_file}")

                        dump_to_file(best_offi_results, pred_file, best_output, score_file, best_results, results_file)
                     

        return num_steps

    new_layer = ["extractor", "bilinear", "count"]
    # new_layer = ["count"]
    optimizer_grouped_parameters = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in new_layer)], },
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in new_layer)], "lr": args.lr_added},
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=args.lr_transformer, eps=args.adam_epsilon)
    num_steps = 0
    set_seed(args)
    model.zero_grad()
    finetune(train_features, optimizer, args.num_train_epochs, num_steps)

def evaluate(args, model, features, tag="dev"):
    
    dataloader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False, collate_fn=collate_fn_salient, drop_last=False)
    preds, evi_preds = [], []
    scores, topks = [], []
    sa_preds, sa_labels = [], []
    ent_rel_counts = []
    
    for batch in tqdm(dataloader, desc=f"Evaluating batches"):
        model.eval()

        inputs = load_input(batch, args.device, tag)

        ent_start = 0
        curr_labels = inputs["salient_ents"].cpu().numpy()
        curr_ent_rel_count = inputs["ent_rel_count"]
            
        for i in range(len(inputs["entity_pos"])):
            ent_count = len(inputs["entity_pos"][i])
            label = curr_labels[ent_start: ent_start + ent_count]
            ent_rel_count = curr_ent_rel_count[i]
            ent_start += ent_count
            sa_labels.append(label)
            ent_rel_counts.append(ent_rel_count)

        with torch.no_grad():
            outputs = model(**inputs)
            pred = outputs["rel_pred"]
            pred = pred.cpu().numpy()
            pred[np.isnan(pred)] = 0
            preds.append(pred)

            sa_pred = outputs["salient_pred"]
            sa_preds.extend(sa_pred)

            if "scores" in outputs:
                scores.append(outputs["scores"].cpu().numpy())  
                topks.append(outputs["topks"].cpu().numpy())   

            if "evi_pred" in outputs: # relation extraction and evidence extraction
                evi_pred = outputs["evi_pred"]
                evi_pred = evi_pred.cpu().numpy()
                evi_preds.append(evi_pred)   
            
    preds = np.concatenate(preds, axis=0)

    if scores != []:
        scores = np.concatenate(scores, axis=0)
        topks =  np.concatenate(topks, axis=0)

    if evi_preds != []:
        evi_preds = np.concatenate(evi_preds, axis=0)
    
    evi_preds = list(evi_preds)
    scores = list(scores)
    topks = list(topks)
    
    official_results, results = to_official(preds, features, evi_preds = evi_preds, scores = scores, topks = topks)
    
    if len(official_results) > 0:
        if tag == "dev":
            best_re, best_evi, best_re_ign, _ = official_evaluate(official_results, args.data_dir, args.train_file, args.dev_file)
        else:
            best_re, best_evi, best_re_ign, _ = official_evaluate(official_results, args.data_dir, args.train_file, args.test_file)
    else:
        best_re = best_evi = best_re_ign = [-1, -1, -1]
    
    if ent_rel_counts[0] != []:
        correct = 0
        avg_saliency = 0.0
        doc_count = 0
        for p, l, ent_rel_count in zip(sa_preds, sa_labels, ent_rel_counts):
            if l[p] == 1:
                correct += 1
            max_ent_rel_count = max(ent_rel_count)
            if max_ent_rel_count > 0:
                doc_count += 1
                avg_saliency += ent_rel_count[p] / max_ent_rel_count
        acc = correct / len(sa_labels)
        if doc_count > 0:
            avg_saliency /= doc_count
    else:
        acc = avg_saliency = 0

    output = {
        tag + "_rel": [i * 100 for i in best_re],
        tag + "_rel_ign": [i * 100 for i in best_re_ign], 
        tag + "_evi": [i * 100 for i in best_evi],
        tag + "_acc": [acc * 100 for _ in range(3)],
        tag + "_saliency": [avg_saliency * 100 for _ in range(3)],
    }
    scores = {"dev_F1": best_re[-1] * 100, "dev_evi_F1": best_evi[-1] * 100, "dev_F1_ign": best_re_ign[-1] * 100, "dev_acc": acc * 100, "dev_saliency": avg_saliency * 100}

    return scores, output, official_results, results, sa_preds

def dump_to_file(offi:list, offi_path: str, scores: list, score_path: str, results: list = [], res_path: str = "", thresh: float = None):
    '''
    dump scores and (top-k) predictions to file.
    
    '''
    print(f"saving official predictions into {offi_path} ...")
    json.dump(offi, open(offi_path, "w"))
    
    print(f"saving evaluations into {score_path} ...")
    headers = ["precision", "recall", "F1"]
    scores_pd = pd.DataFrame.from_dict(scores, orient="index", columns = headers)
    print(scores_pd)
    scores_pd.to_csv(score_path, sep='\t')

    if len(results) != 0:
        assert res_path != ""
        print(f"saving topk results into {res_path} ...")
        json.dump(results, open(res_path, "w"))
    
    if thresh != None:
        thresh_path = os.path.join(os.path.dirname(offi_path), "thresh")
        if not os.path.exists(thresh_path):
            print(f"saving threshold into {thresh_path} ...")
            json.dump(thresh, open(thresh_path, "w"))        

    return


def main():
    
    parser = argparse.ArgumentParser()
    parser = add_args(parser)
    args = parser.parse_args()
        
    swanlab.init(project="SegDRE", name=args.display_name)

    save_path_ = args.save_path

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.n_gpu = torch.cuda.device_count()
    args.device = device

    config = AutoConfig.from_pretrained(
        args.config_name if args.config_name else args.model_name_or_path,
        num_labels=args.num_class,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name if args.tokenizer_name else args.model_name_or_path,
    )
    model = AutoModel.from_pretrained(
        args.model_name_or_path,
        from_tf=bool(".ckpt" in args.model_name_or_path),
        config=config,
    )

    config.transformer_type = args.transformer_type

    set_seed(args)
    
    read = read_docred_salient    
    config.cls_token_id = tokenizer.cls_token_id
    config.sep_token_id = tokenizer.sep_token_id

    model = DocREModel(config, model, tokenizer,
                    num_labels=args.num_labels,
                    max_sent_num=args.max_sent_num, 
                    evi_thresh=args.evi_thresh)
    model.to(args.device)

    if args.load_path != "": # load model from existing checkpoint

        model_path = os.path.join(args.load_path, "best.ckpt")
        model.load_state_dict(torch.load(model_path), strict=False)

    if args.do_train:  # Training
        
        create_directory(save_path_)
        args.save_path = save_path_

        train_file = os.path.join(args.data_dir, args.train_file)
        dev_file = os.path.join(args.data_dir, args.dev_file)

        train_features = read(train_file, tokenizer, transformer_type=args.transformer_type, max_seq_length=args.max_seq_length, salient_standard=args.salient_standard)
        dev_features = read(dev_file, tokenizer, transformer_type=args.transformer_type, max_seq_length=args.max_seq_length, salient_standard=args.salient_standard)

        train(args, model, train_features, dev_features)

    else:  # Testing
        # read = read_docred

        basename = os.path.splitext(args.test_file)[0]
        test_file = os.path.join(args.data_dir, args.test_file)

        test_features = read(test_file, tokenizer, transformer_type=args.transformer_type, max_seq_length=args.max_seq_length, salient_standard=args.salient_standard)
        test_scores, test_output, official_results, results, salient_preds = evaluate(args, model, test_features, tag="test")   
        swanlab.log(test_scores)
        print(test_output)

        result_file = os.path.join(args.load_path, f"{basename}_with_salients.json")

        docs = add_salient_sign_to_dataset(test_file, preds=salient_preds)
        with open(result_file, "w") as f:
            json.dump(docs, f)

        

        


if __name__ == "__main__":
    main()
