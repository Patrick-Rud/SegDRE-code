import torch
import os
import random
import numpy as np



def create_directory(d):
    if d and not os.path.exists(d):
        os.makedirs(d)
    return d

def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0 and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)


def collate_fn(batch):

    max_len = max([len(f["input_ids"]) for f in batch])
    max_sent = max([len(f["sent_pos"]) for f in batch])
    input_ids = [f["input_ids"] + [0] * (max_len - len(f["input_ids"])) for f in batch]
    input_mask = [[1.0] * len(f["input_ids"]) + [0.0] * (max_len - len(f["input_ids"])) for f in batch]
    labels = [f["labels"] for f in batch]
    entity_pos = [f["entity_pos"] for f in batch]
    hts = [f["hts"] for f in batch]
    sent_pos =  [f["sent_pos"] for f in batch]
    sent_labels = [f["sent_labels"] for f in batch if "sent_labels" in f]
    attns = [f["attns"] for f in batch if "attns" in f]

    input_ids = torch.tensor(input_ids, dtype=torch.long)
    input_mask = torch.tensor(input_mask, dtype=torch.float)

    labels = [torch.tensor(label) for label in labels] 
    labels = torch.cat(labels, dim=0)
    
    if sent_labels != [] and None not in sent_labels:
        sent_labels_tensor = []
        for sent_label in sent_labels:
            sent_label = np.array(sent_label)
            sent_labels_tensor.append(np.pad(sent_label, ((0, 0), (0, max_sent - sent_label.shape[1]))))
        sent_labels_tensor = torch.from_numpy(np.concatenate(sent_labels_tensor, axis=0))
    else:
        sent_labels_tensor = None
    
    if attns != []:

        attns = [np.pad(attn, ((0, 0), (0, max_len - attn.shape[1]))) for attn in attns]
        attns = torch.from_numpy(np.concatenate(attns, axis=0))
    else:
        attns = None

    output = (input_ids, input_mask, labels, entity_pos, hts, sent_pos, sent_labels_tensor, attns)

    return output


def salient_index2label(salient_index, ent_count):
    label = [0] * ent_count
    for idx in salient_index:
        if 0 <=idx < ent_count:
            label[idx] = 1
    return label

def rescale_list_to_0_1(l):
    l_max = max(l)
    if l_max == 0:
        return l
    else:
        return [i/l_max for i in l]


def collate_fn_salient(batch):
    max_len = max([len(f["input_ids"]) for f in batch])
    max_sent = max([len(f["sent_pos"]) for f in batch])
    input_ids = [f["input_ids"] + [0] * (max_len - len(f["input_ids"])) for f in batch]
    input_mask = [[1.0] * len(f["input_ids"]) + [0.0] * (max_len - len(f["input_ids"])) for f in batch]
    labels = [f["labels"] for f in batch]
    entity_pos = [f["entity_pos"] for f in batch]
    hts = [f["hts"] for f in batch]
    sent_pos =  [f["sent_pos"] for f in batch]
    sent_labels = [f["sent_labels"] for f in batch if "sent_labels" in f]
    rel_counts = [f["rel_counts"] for f in batch]
    ent_rel_count = [f["ent_rel_count"] for f in batch]

    input_ids = torch.tensor(input_ids, dtype=torch.long)
    input_mask = torch.tensor(input_mask, dtype=torch.float)

    labels = [torch.tensor(label) for label in labels] 
    labels = torch.cat(labels, dim=0)

    if sent_labels != [] and None not in sent_labels:
        sent_labels_tensor = []
        for sent_label in sent_labels:
            sent_label = np.array(sent_label)
            sent_labels_tensor.append(np.pad(sent_label, ((0, 0), (0, max_sent - sent_label.shape[1]))))
        sent_labels_tensor = torch.from_numpy(np.concatenate(sent_labels_tensor, axis=0))
    else:
        sent_labels_tensor = None

    # ent_rel_count = [f["ent_rel_count"] for f in batch]
    # # ent_rel_count = [rescale_list_to_0_1(count) for count in ent_rel_count]
    # ent_rel_count = [torch.tensor(count) for count in ent_rel_count] 
    # ent_rel_count = torch.cat(ent_rel_count, dim=0)

    salient_labels = [salient_index2label(f["salient_ents"], len(f["entity_pos"])) for f in batch]
    salient_labels = [torch.tensor(label) for label in salient_labels] 
    salient_labels = torch.cat(salient_labels, dim=0)

    rel_counts = [torch.tensor(rc, dtype=torch.float) for rc in rel_counts]
    rel_counts = torch.cat(rel_counts, dim=0)

    output = (input_ids, input_mask, labels, entity_pos, hts, sent_pos, sent_labels_tensor, salient_labels, rel_counts, ent_rel_count)

    return output


def collate_fn_twice(batch):

    max_len = max([len(f["input_ids"]) for f in batch])
    max_sent = max([len(f["sent_pos"]) for f in batch])
    input_ids = [f["input_ids"] + [0] * (max_len - len(f["input_ids"])) for f in batch]
    attention_mask = [np.pad(f["attention_mask"], ((0, max_len - len(f["attention_mask"])),(0, max_len - len(f["attention_mask"]))), 'constant') for f in batch]
    labels = [f["labels"] for f in batch]
    entity_pos = [f["entity_pos"] for f in batch]
    hts = [f["hts"] for f in batch]
    sent_pos =  [f["sent_pos"] for f in batch]
    sent_labels = [f["sent_labels"] for f in batch if "sent_labels" in f]
    
    input_ids = torch.tensor(input_ids, dtype=torch.long)
    attention_mask = np.array(attention_mask)
    attention_mask = torch.tensor(attention_mask, dtype=torch.float)

    labels = [torch.tensor(label) for label in labels] 
    labels = torch.cat(labels, dim=0)
    
    if sent_labels != [] and None not in sent_labels:
        sent_labels_tensor = []
        for sent_label in sent_labels:
            sent_label = np.array(sent_label)
            sent_labels_tensor.append(np.pad(sent_label, ((0, 0), (0, max_sent - sent_label.shape[1]))))
        sent_labels_tensor = torch.from_numpy(np.concatenate(sent_labels_tensor, axis=0))
    else:
        sent_labels_tensor = None
    
    position_ids = [np.pad(f["position_ids"], (0, max_len - len(f["position_ids"])), 'constant') for f in batch]
    position_ids = np.array(position_ids)
    position_ids = torch.tensor(position_ids, dtype=torch.long)

    seq_mask = [[1.0] * len(f["input_ids"]) + [0.0] * (max_len - len(f["input_ids"])) for f in batch]
    seq_mask = torch.tensor(seq_mask, dtype=torch.float)
    
    output = (input_ids, attention_mask, labels, entity_pos, hts, sent_pos, sent_labels_tensor, position_ids, seq_mask)

    return output