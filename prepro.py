from random import sample
from tqdm import tqdm
import ujson as json
import numpy as np
import pickle
import os
from salient import select_salient_entity, get_entity_intra_relation_count, get_entity_relation_count
from collections import defaultdict

docred_rel2id = json.load(open('meta/rel2id.json', 'r'))
docred_ent2id = {'NA': 0, 'ORG': 1, 'LOC': 2, 'NUM': 3, 'TIME': 4, 'MISC': 5, 'PER': 6}
docred_rel_info = json.load(open('meta/rel_info.json', 'r'))
# docred_rel_info = json.load(open('meta/rel_phrase.json', 'r'))

def add_entity_markers(sample, tokenizer, entity_start, entity_end):
    ''' add entity marker (*) at the end and beginning of entities. '''

    sents = []
    sent_map = []
    sent_pos = []

    sent_start = 0
    for i_s, sent in enumerate(sample['sents']):
    # add * marks to the beginning and end of entities
        new_map = {}
        
        for i_t, token in enumerate(sent):
            tokens_wordpiece = tokenizer.tokenize(token)
            if (i_s, i_t) in entity_start:
                tokens_wordpiece = ["*"] + tokens_wordpiece
            if (i_s, i_t) in entity_end:
                tokens_wordpiece = tokens_wordpiece + ["*"]
            new_map[i_t] = len(sents)
            sents.extend(tokens_wordpiece)
        
        sent_end = len(sents)
        # [sent_start, sent_end)
        sent_pos.append((sent_start, sent_end,))
        sent_start = sent_end
        
        # update the start/end position of each token.
        new_map[i_t + 1] = len(sents)
        sent_map.append(new_map)

    return sents, sent_map, sent_pos


def get_pseudo_features(raw_feature: dict, pred_rels: list, entities: list, sent_map: dict, offset: int, tokenizer = None, read_part=""): 

    ''' Construct pseudo documents from predictions.'''
    salient_ents = raw_feature.get('salient_ents', None)
    if salient_ents:
        salient_ents_ref = salient_ents.copy()
    else:
        salient_ents_ref = []

    pos_samples = 0
    neg_samples = 0
    
    sent_grps = []
    pseudo_features = []

    for pred_rel in pred_rels:
        curr_sents = pred_rel["evidence"]
        if len(curr_sents) == 0:
            continue

        head_sents = sorted([m["sent_id"] for m in entities[pred_rel["h_idx"]]])
        tail_sents = sorted([m["sent_id"] for m in entities[pred_rel["t_idx"]]])

        if len(set(head_sents) & set(curr_sents)) == 0:
            curr_sents.append(head_sents[0])
        if len(set(tail_sents) & set(curr_sents)) == 0:
            curr_sents.append(tail_sents[0])

        curr_sents = sorted(set(curr_sents))
        if curr_sents in sent_grps:
            continue
        sent_grps.append(curr_sents)

        old_sent_pos = [raw_feature["sent_pos"][i] for i in curr_sents]
        new_input_ids_each = [raw_feature["input_ids"][s[0] + offset:s[1] + offset] for s in old_sent_pos]
        new_input_ids = sum(new_input_ids_each, [])
        new_input_ids = tokenizer.build_inputs_with_special_tokens(new_input_ids)
 
        new_sent_pos = []

        prev_len = 0
        for sent in old_sent_pos:
            curr_sent_pos =  (prev_len, prev_len + sent[1] - sent[0])
            new_sent_pos.append(curr_sent_pos)
            prev_len += sent[1] - sent[0]

        curr_entities = []  
        ent_new2old = {}
        new_entity_pos = []

        for i, entity in enumerate(entities):
            curr = []
            curr_pos = []
            for mention in entity:
                if mention["sent_id"] in curr_sents:
                    curr.append(mention)
                    prev_len = new_sent_pos[curr_sents.index(mention["sent_id"])][0]
                    pos = [sent_map[mention["sent_id"]][pos] - sent_map[mention["sent_id"]][0] + prev_len for pos in mention['pos']]
                    curr_pos.append(pos)

            if curr != []:
                curr_entities.append(curr)
                new_entity_pos.append(curr_pos)
                ent_new2old[len(ent_new2old)] = i
        
        new_hts = []
        new_labels = []
        for h in range(len(curr_entities)):
            for t in range(len(curr_entities)):
                if h != t:
                    old_h, old_t = ent_new2old[h], ent_new2old[t]
                    if read_part == "dense" and old_h not in salient_ents_ref and old_t not in salient_ents_ref:
                        continue
                    
                    new_hts.append([h, t])
                    curr_label = raw_feature["labels"][raw_feature["hts"].index([old_h, old_t])]
                    new_labels.append(curr_label)

                    neg_samples += curr_label[0]
                    pos_samples += 1 - curr_label[0]

        pseudo_feature = {'input_ids': new_input_ids,
                    'entity_pos': new_entity_pos,
                    'labels': new_labels,
                    'hts': new_hts,
                    'sent_pos': new_sent_pos,
                    'sent_labels': None,
                    'title': raw_feature['title'],
                    'entity_map': ent_new2old,
                    }
        pseudo_features.append(pseudo_feature)

    return pseudo_features, pos_samples, neg_samples

def read_docred(file_in, 
                tokenizer, 
                transformer_type="bert",
                max_seq_length=1024, 
                teacher_sig_path="",
                single_results=None):
    i_line = 0
    pos_samples = 0
    neg_samples = 0
    features = []

    if file_in == "":
        return None

    with open(file_in, "r") as fh:
        data = json.load(fh)

    if teacher_sig_path != "":
        basename = os.path.splitext(os.path.basename(file_in))[0]
        attns_file = os.path.join(teacher_sig_path, f"{basename}.attns")
        attns = pickle.load(open(attns_file, 'rb'))

    if single_results != None:  
        pred_pos_samples = 0
        pred_neg_samples = 0
        pred_rels = single_results
        title2preds = {}
        for pred_rel in pred_rels:
            if pred_rel["title"] in title2preds:
                title2preds[pred_rel["title"]].append(pred_rel)
            else:
                title2preds[pred_rel["title"]] = [pred_rel]

    for doc_id in tqdm(range(len(data)), desc="Loading examples"):

        sample = data[doc_id]
        entities = sample['vertexSet']
        entity_start, entity_end = [], []
        for entity in entities:
            for mention in entity:
                sent_id = mention["sent_id"]
                pos = mention["pos"]
                entity_start.append((sent_id, pos[0],))
                entity_end.append((sent_id, pos[1] - 1,))

        sents, sent_map, sent_pos = add_entity_markers(sample, tokenizer, entity_start, entity_end)

        train_triple = {}

        if "labels" in sample:
            for label in sample['labels']:
                evidence = label['evidence']
                r = int(docred_rel2id[label['r']])

                if (label['h'], label['t']) not in train_triple:
                    train_triple[(label['h'], label['t'])] = [
                        {'relation': r, 'evidence': evidence}]
                else:
                    train_triple[(label['h'], label['t'])].append(
                        {'relation': r, 'evidence': evidence})
                
        entity_pos = []

        for e in entities:
            entity_pos.append([])
            assert len(e) != 0
            for m in e:
                start = sent_map[m["sent_id"]][m["pos"][0]]
                end = sent_map[m["sent_id"]][m["pos"][1]]
                label = m["type"]
                entity_pos[-1].append((start, end,))

        relations, hts, sent_labels = [], [], []

        for h, t in train_triple.keys(): # for every entity pair with gold relation
            relation = [0] * len(docred_rel2id)
            sent_evi = [0] * len(sent_pos)

            for mention in train_triple[h, t]: # for each relation mention with head h and tail t
                relation[mention["relation"]] = 1
                for i in mention["evidence"]:
                    sent_evi[i] += 1

            relations.append(relation)
            hts.append([h, t])
            sent_labels.append(sent_evi)
            pos_samples += 1

        for h in range(len(entities)):
            for t in range(len(entities)):
                # all entity pairs that do not have relation are treated as negative samples
                if h != t and [h, t] not in hts: #and [t, h] not in hts:
                    relation = [1] + [0] * (len(docred_rel2id) - 1)
                    sent_evi = [0] * len(sent_pos)
                    relations.append(relation)

                    hts.append([h, t])
                    sent_labels.append(sent_evi)
                    neg_samples += 1
                    
        assert len(relations) == len(entities) * (len(entities) - 1)
        assert len(sents) < max_seq_length
        sents = sents[:max_seq_length - 2] # truncate, -2 for [CLS] and [SEP]
        input_ids = tokenizer.convert_tokens_to_ids(sents)
        input_ids = tokenizer.build_inputs_with_special_tokens(input_ids)

        feature = [{'input_ids': input_ids,
                   'entity_pos': entity_pos,
                   'labels': relations,
                   'hts': hts,
                   'sent_pos': sent_pos,
                   'sent_labels': sent_labels,
                   'title': sample['title'],
                   }]

        if teacher_sig_path != '': # add evidence distributions from the teacher model
            feature[0]['attns'] = attns[doc_id][:, :len(input_ids)]

        if single_results != None: # get pseudo documents from predictions of the single run
            offset = 1 if transformer_type in ["bert", "roberta"] else 0
            if sample["title"] in title2preds:
                feature, pos_sample, neg_sample, = get_pseudo_features(feature[0], title2preds[sample["title"]], entities, sent_map, offset, tokenizer)
                pred_pos_samples += pos_sample
                pred_neg_samples += neg_sample

        i_line += len(feature)
        features.extend(feature)

    print("# of documents {}.".format(i_line))
    if single_results != None:
        print("# of positive examples {}.".format(pred_pos_samples))
        print("# of negative examples {}.".format(pred_neg_samples))

    else:        
        print("# of positive examples {}.".format(pos_samples))
        print("# of negative examples {}.".format(neg_samples))

    return features

# part = ['dense', 'sparse']
def read_docred_part(file_in, 
                tokenizer, 
                transformer_type="bert",
                max_seq_length=1024, 
                teacher_sig_path="",
                single_results=None,
                part='dense'):
    i_line = 0
    pos_samples = 0
    neg_samples = 0
    features = []

    if file_in == "":
        return None

    with open(file_in, "r") as fh:
        data = json.load(fh)

    if teacher_sig_path != "": # load logits
        basename = os.path.splitext(os.path.basename(file_in))[0]
        attns_file = os.path.join(teacher_sig_path, f"{basename}.attns")
        attns = pickle.load(open(attns_file, 'rb'))

    if single_results != None:  
        #reorder predictions as relations by title
        pred_pos_samples = 0
        pred_neg_samples = 0
        pred_rels = single_results
        title2preds = {}
        for pred_rel in pred_rels:
            if pred_rel["title"] in title2preds:
                title2preds[pred_rel["title"]].append(pred_rel)
            else:
                title2preds[pred_rel["title"]] = [pred_rel]
    
    # debug = []

    for doc_id in tqdm(range(len(data)), desc="Loading examples"):
    # for doc_id in tqdm(range(2), desc="Loading examples"):

        sample = data[doc_id]
        entities = sample['vertexSet']

        # run dense on signed and filtered dataset, run sparse on original dataset
        salient_ents = sample.get('salient_ents', None)
        if salient_ents:
            salient_ents_ref = salient_ents.copy()
        else:
            salient_ents_ref = []
        # salient_ents = list(range(len(entities)))

        entity_start, entity_end = [], []
        # record entities
        for entity in entities:
            for mention in entity:
                sent_id = mention["sent_id"]
                pos = mention["pos"]
                entity_start.append((sent_id, pos[0],))
                entity_end.append((sent_id, pos[1] - 1,))

        # add entity markers
        sents, sent_map, sent_pos = add_entity_markers(sample, tokenizer, entity_start, entity_end)

        # training triples with positive examples (entity pairs with labels)
        train_triple = {}

        if "labels" in sample:
            for label in sample['labels']:
                # only keep intra-sentence relations for training
                evidence = label['evidence']

                if part == 'dense':
                    # dense: keep relations that involve at least one salient entity
                    # and have at most 1 evidence (<=1)
                    # if not ((label['h'] in salient_ents_ref or label['t'] in salient_ents_ref) and len(evidence) <= 1):
                    if not (label['h'] in salient_ents_ref or label['t'] in salient_ents_ref):
                        continue
                elif part == 'sparse':
                    # sparse: exclude relations that are salient-entity-related with <=1 evidence
                    # (i.e., keep everything else)
                    # if (label['h'] in salient_ents_ref or label['t'] in salient_ents_ref) and len(evidence) <= 1:
                    if (label['h'] in salient_ents_ref or label['t'] in salient_ents_ref):
                        continue
                else:
                    raise NotImplementedError(f"Unknown part: {part}")

                r = int(docred_rel2id[label['r']])

                # update training triples
                if (label['h'], label['t']) not in train_triple:
                    train_triple[(label['h'], label['t'])] = [
                        {'relation': r, 'evidence': evidence}]
                else:
                    train_triple[(label['h'], label['t'])].append(
                        {'relation': r, 'evidence': evidence})
        
        # entity start, end position
        entity_pos = []

        for e in entities:
            entity_pos.append([])
            assert len(e) != 0
            for m in e:
                start = sent_map[m["sent_id"]][m["pos"][0]]
                end = sent_map[m["sent_id"]][m["pos"][1]]
                label = m["type"]
                entity_pos[-1].append((start, end,))

        relations, hts, sent_labels = [], [], []
        
        for h, t in train_triple.keys(): # for every entity pair with gold relation

            relation = [0] * len(docred_rel2id)
            sent_evi = [0] * len(sent_pos)

            for mention in train_triple[h, t]: # for each relation mention with head h and tail t
                relation[mention["relation"]] = 1
                for i in mention["evidence"]:
                    sent_evi[i] += 1

            relations.append(relation)
            hts.append([h, t])
            sent_labels.append(sent_evi)
            pos_samples += 1

        for h in range(len(entities)):
            for t in range(len(entities)):
                if part == 'dense' and h not in salient_ents_ref and t not in salient_ents_ref:
                    continue
                # all entity pairs that do not have relation are treated as negative samples
                if h != t and [h, t] not in hts: #and [t, h] not in hts:
                    relation = [1] + [0] * (len(docred_rel2id) - 1)
                    sent_evi = [0] * len(sent_pos)
                    relations.append(relation)

                    hts.append([h, t])
                    sent_labels.append(sent_evi)
                    neg_samples += 1

        if part == 'dense':
            assert len(relations) == len(salient_ents_ref) * (len(entities) - len(salient_ents_ref)) * 2 + len(salient_ents_ref) * (len(salient_ents_ref) - 1)
        elif part == 'sparse':
            assert len(relations) == len(entities) * (len(entities) - 1)
        else:
            raise NotImplementedError
        assert len(sents) < max_seq_length
        sents = sents[:max_seq_length - 2] # truncate, -2 for [CLS] and [SEP]
        input_ids = tokenizer.convert_tokens_to_ids(sents)
        input_ids = tokenizer.build_inputs_with_special_tokens(input_ids)

        feature = [{'input_ids': input_ids,
                   'entity_pos': entity_pos,
                   'labels': relations,
                   'hts': hts,
                   'sent_pos': sent_pos,
                   'sent_labels': sent_labels,
                   'title': sample['title'],
                   'salient_ents': salient_ents, # only for get_pseudo_features
                   }]
        
        
        # if teacher_sig_path != '': # add evidence distributions from the teacher model
        #     feature[0]['attns'] = attns[doc_id][:, :len(input_ids)]

        if single_results != None: # get pseudo documents from predictions of the single run
            offset = 1 if transformer_type in ["bert", "roberta"] else 0
            if sample["title"] in title2preds:
                feature, pos_sample, neg_sample, = get_pseudo_features(feature[0], title2preds[sample["title"]], entities, sent_map, offset, tokenizer, part)
                pred_pos_samples += pos_sample
                pred_neg_samples += neg_sample
                # print(feature[0]['hts'])

        i_line += len(feature)
        features.extend(feature)

    print("# of documents {}.".format(i_line))
    if single_results != None:
        print("# of positive examples {}.".format(pred_pos_samples))
        print("# of negative examples {}.".format(pred_neg_samples))

    else:        
        print("# of positive examples {}.".format(pos_samples))
        print("# of negative examples {}.".format(neg_samples))

    return features

    

def read_docred_salient(file_in, 
                        tokenizer, 
                        transformer_type="bert",
                        max_seq_length=1024,
                        salient_standard="max_relation"):
    i_line = 0
    salient_pos_samples = 0
    salient_neg_samples = 0
    pos_samples = 0
    neg_samples = 0
    features = []

    if file_in == "":
        return None

    with open(file_in, "r") as fh:
        data = json.load(fh)

    for doc_id in tqdm(range(len(data)), desc="Loading examples"):

        sample = data[doc_id]
        salient_entities = []
        ent_rel_count = []
        if "labels" in sample:
            salient_entities = select_salient_entity(sample, salient_standard)
            if salient_standard == "max_relation_intra":
                ent_rel_count = get_entity_intra_relation_count(sample)
            elif salient_standard == "max_relation":
                ent_rel_count = get_entity_relation_count(sample)
            salient_pos_samples += len(salient_entities)
            salient_neg_samples += len(sample['vertexSet']) - len(salient_entities)

        entities = sample['vertexSet']
        entity_start, entity_end = [], []
        # record entities
        for entity in entities:
            for mention in entity:
                sent_id = mention["sent_id"]
                pos = mention["pos"]
                entity_start.append((sent_id, pos[0],))
                entity_end.append((sent_id, pos[1] - 1,))

        # add entity markers
        sents, sent_map, sent_pos = add_entity_markers(sample, tokenizer, entity_start, entity_end)

        # training triples with positive examples (entity pairs with labels)
        train_triple = {}

        if "labels" in sample:
            for label in sample['labels']:
                evidence = label['evidence']
                r = int(docred_rel2id[label['r']])

                # update training triples
                if (label['h'], label['t']) not in train_triple:
                    train_triple[(label['h'], label['t'])] = [
                        {'relation': r, 'evidence': evidence}]
                else:
                    train_triple[(label['h'], label['t'])].append(
                        {'relation': r, 'evidence': evidence})
                
        # entity start, end position
        entity_pos = []

        for e in entities:
            entity_pos.append([])
            assert len(e) != 0
            for m in e:
                start = sent_map[m["sent_id"]][m["pos"][0]]
                end = sent_map[m["sent_id"]][m["pos"][1]]
                label = m["type"]
                entity_pos[-1].append((start, end,))

        relations, hts, sent_labels = [], [], []

        rel_counts = []

        for h, t in train_triple.keys(): # for every entity pair with gold relation
            relation = [0] * len(docred_rel2id)
            sent_evi = [0] * len(sent_pos)
            rel_count = 0

            for mention in train_triple[h, t]: # for each relation mention with head h and tail t
                relation[mention["relation"]] = 1
                for i in mention["evidence"]:
                    sent_evi[i] += 1
                if salient_standard == 'max_relation_intra':
                    rel_count += (len(mention["evidence"]) <= 1)
                elif salient_standard == 'max_relation':
                    rel_count += 1
                else:
                    raise NotImplementedError

            relations.append(relation)
            hts.append([h, t])
            sent_labels.append(sent_evi)
            rel_counts.append(rel_count)
            pos_samples += 1

        for h in range(len(entities)):
            for t in range(len(entities)):
                # all entity pairs that do not have relation are treated as negative samples
                if h != t and [h, t] not in hts: #and [t, h] not in hts:
                    relation = [1] + [0] * (len(docred_rel2id) - 1)
                    sent_evi = [0] * len(sent_pos)
                    relations.append(relation)
                    hts.append([h, t])
                    sent_labels.append(sent_evi)

                    rel_counts.append(0)

                    neg_samples += 1
                    
        assert len(relations) == len(entities) * (len(entities) - 1)
        assert len(sents) < max_seq_length
        sents = sents[:max_seq_length - 2] # truncate, -2 for [CLS] and [SEP]
        input_ids = tokenizer.convert_tokens_to_ids(sents)
        input_ids = tokenizer.build_inputs_with_special_tokens(input_ids)

        feature = [{'input_ids': input_ids,
                   'entity_pos': entity_pos,
                   'labels': relations,
                   'hts': hts,
                   'sent_pos': sent_pos,
                   'sent_labels': sent_labels,
                   'salient_ents': salient_entities,
                   'rel_counts': rel_counts,
                   'ent_rel_count': ent_rel_count,
                   'title': sample['title'],
                   }]

        i_line += len(feature)
        features.extend(feature)

    print("# of documents {}.".format(i_line))

    print("# of positive examples {}.".format(pos_samples))
    print("# of negative examples {}.".format(neg_samples))
    print("# of salient positive examples {}.".format(salient_pos_samples))
    print("# of salient negative examples {}.".format(salient_neg_samples))
    return features

import copy
def add_rel_tail_pairs(sample, preds, max_insert, tokenizer):
    '''
    insert preds into sample, resulting changes in vertexSet and sents
    try to insert without exceeding max_seq_len until max_insert=0
    insert into the evidence sentence. If h is not in evidence sentence, then insert into h's first mention
    '''
    max_insert = min(max_insert, len(preds))

    if max_insert == 0:
        return sample

    ret_sample = copy.deepcopy(sample)

    entities = ret_sample["vertexSet"]
    for i in range(max_insert):
        pred = preds[i]
        h_idx = pred["h_idx"]
        t_idx = pred["t_idx"]
        r_idx = pred["r"]

        # get r's name (the shortest one)
        t_name = min(entities[t_idx], key=lambda x: len(x["name"]))["name"]
        t_type = min(entities[t_idx], key=lambda x: len(x["name"]))["type"]
        r_info = docred_rel_info[r_idx]
        tail_name_token_len = len(tokenizer.tokenize(t_name))
        rel_info_token_len = len(tokenizer.tokenize(r_info))

        # get the inserted sent_id
        evidence_sents = pred.get("evidence", [])
        # evidence_sents = pred["evidence"]
        insert_sent_id = -1
        for i, mention in enumerate(entities[h_idx]):
            if mention["sent_id"] in evidence_sents:
                insert_sent_id = mention["sent_id"]
                h_mention = mention
                anchor = i
                break
        if insert_sent_id == -1:
            insert_sent_id = entities[h_idx][0]["sent_id"]
            h_mention = entities[h_idx][0]
            anchor = 0
        
        insert_sent = ret_sample["sents"][insert_sent_id]
        r_info = r_info.split()
        t_entity = t_name.split()
        new_sent = insert_sent[:h_mention["pos"][1]] + r_info + t_entity + insert_sent[h_mention["pos"][1]:]

        # insert new mention to t_entity
        insert_mention = {
            "pos": [h_mention["pos"][1]+len(r_info), h_mention["pos"][1]+len(r_info)+len(t_entity)],
            "type": t_type,
            "sent_id": insert_sent_id,
            "name": t_name,
            "visible_anchor": anchor, #entities[visible_to][visible_anchor]
            "visible_to": h_idx,
            "tail_token_len": tail_name_token_len + 2, # +2 for * tail *
            "rel_token_len": rel_info_token_len
        }
        
        # update positions of mentions in the new sentence
        for entity in ret_sample["vertexSet"]:
            for mention in entity:
                if mention["sent_id"] == insert_sent_id and mention["pos"][0] > h_mention["pos"][1]:
                    mention["pos"][0] += (len(r_info) + len(t_entity))
                    mention["pos"][1] += (len(r_info) + len(t_entity))

        ret_sample["sents"][insert_sent_id] = new_sent
        ret_sample["vertexSet"][t_idx].append(insert_mention)

    return ret_sample

def build_pos_att(entities, entity_pos, seq_len, offset=1):
    '''
    Build k-bert style position ids and attention masks for the transformed sample.
    Returns:
        position_ids: (seq_len,)
        attention_mask: (seq_len, seq_len)
    '''
    position_ids = np.arange(seq_len)
    attention_mask = np.ones((seq_len, seq_len), dtype=int)

    for e, e_pos in zip(entities, entity_pos):
        for m, m_pos in zip(e, e_pos):
            if "visible_to" in m:
                m_pos = [pos + offset for pos in m_pos]
                # anchor_pos = [pos + offset for pos in entity_pos[m["visible_to"]][m["visible_anchor"]]]
                # anchor_shift = m_pos[0] - anchor_pos[1] - m["rel_token_len"]
                res_shift = m["rel_token_len"] + m["tail_token_len"]

                # position_ids[m_pos[0]-m["rel_token_len"]:] -= anchor_shift
                position_ids[m_pos[1]:] -= res_shift

                visible_pos = [m_pos[1]-res_shift, m_pos[1]]
                attention_mask[visible_pos[0]:visible_pos[1], :] = 0
                attention_mask[:, visible_pos[0]:visible_pos[1]] = 0
                attention_mask[visible_pos[0]:visible_pos[1], visible_pos[0]:visible_pos[1]] = 1

                visible_e, visible_e_pos = entities[m["visible_to"]], entity_pos[m["visible_to"]]
                for vm, vm_pos in zip(visible_e, visible_e_pos):
                # for vm, vm_pos in zip([visible_e[m["visible_anchor"]]], [visible_e_pos[m["visible_anchor"]]]): # only visible to the inserted area
                    vm_pos = [pos + offset for pos in vm_pos]

                    attention_mask[vm_pos[0]:vm_pos[1], visible_pos[0]:visible_pos[1]] = 1  # all h's mentions see (r,t)
                    attention_mask[visible_pos[0]:visible_pos[1], vm_pos[0]:vm_pos[1]] = 1  # (r,t) sees all h's mentions
    
    return position_ids, attention_mask


def read_docred_twice(file_in, 
                      result_file, 
                      tokenizer, 
                      transformer_type="bert",
                      max_seq_length=1024,
                      single_results=None,
                      kg_alpha=100,
                      result_file_1=None,
                      kg_alpha_1=100):
    i_line = 0
    pos_samples = 0
    neg_samples = 0
    result_triplets = 0
    inserted_triplets = 0
    features = []

    if file_in == "" or result_file == "":
        return None
    
    with open(file_in, "r") as fh:
        data = json.load(fh)
    

    with open(result_file, "r") as fh:
        results = json.load(fh)
    # aggregate results by doc title
    agg_results = defaultdict(list)
    scores = []
    for result in results:
        r_title = result["title"]
        result.pop("title")
        agg_results[r_title].append(result)
        if "score" in result:
            scores.append(result["score"])
    total = sum(len(agg_results[title]) for title in agg_results)
    print(f"Loaded {len(agg_results)} documents with total {total} results from {result_file}.")
    # filter agg_results by scores, keeping top args.kg_alpha %
    if kg_alpha < 100:
        if scores != []:
            score_threshold = np.percentile(np.array(scores), 100 - kg_alpha)
            print(f"Score threshold for top {kg_alpha}%: {score_threshold:.4f}")
            for title in agg_results:
                filtered_preds = [pred for pred in agg_results[title] if pred["score"] > score_threshold]
                agg_results[title] = filtered_preds
        else:
            for title in agg_results:
                agg_results[title] = []
    total_filtered = sum(len(agg_results[title]) for title in agg_results)
    print(f"After filtering, {total_filtered} (r,t) pairs remain")
    result_triplets = total_filtered

    if result_file_1:
        with open(result_file_1, "r") as fh:
            results = json.load(fh)
        # aggregate results by doc title
        agg_results_1 = defaultdict(list)
        scores = []
        for result in results:
            r_title = result["title"]
            result.pop("title")
            agg_results_1[r_title].append(result)
            if "score" in result:
                scores.append(result["score"])
        total = sum(len(agg_results_1[title]) for title in agg_results_1)
        print(f"Loaded {len(agg_results_1)} documents with total {total} results from {result_file_1}.")
        # filter agg_results by scores, keeping top args.kg_alpha %
        if kg_alpha_1 < 100:
            if scores != []:
                score_threshold = np.percentile(np.array(scores), 100 - kg_alpha_1)
                print(f"Score threshold for top {kg_alpha_1}%: {score_threshold:.4f}")
                for title in agg_results_1:
                    filtered_preds = [pred for pred in agg_results_1[title] if pred["score"] > score_threshold]
                    agg_results_1[title] = filtered_preds
            else:
                for title in agg_results_1:
                    agg_results_1[title] = []
        total_filtered_1 = sum(len(agg_results_1[title]) for title in agg_results_1)
        print(f"After filtering, {total_filtered_1} (r,t) pairs remain.")

        # merge two result files (remove duplicates)
        for title in agg_results_1:
            if title in agg_results:
                existing_preds = set((pred["h_idx"], pred["t_idx"], pred["r"]) for pred in agg_results[title])
                for pred in agg_results_1[title]:
                    key = (pred["h_idx"], pred["t_idx"], pred["r"])
                    if key not in existing_preds:
                        agg_results[title].append(pred)
            else:
                pass
        total_merged = sum(len(agg_results[title]) for title in agg_results)
        print(f"After merging, {total_merged} (r,t) pairs remain, {total_merged - total_filtered} new pairs added.")
        result_triplets = total_merged
        
    if single_results != None:  
        #reorder predictions as relations by title
        pred_pos_samples = 0
        pred_neg_samples = 0
        pred_rels = single_results
        title2preds = {}
        for pred_rel in pred_rels:
            if pred_rel["title"] in title2preds:
                title2preds[pred_rel["title"]].append(pred_rel)
            else:
                title2preds[pred_rel["title"]] = [pred_rel]
    
    for doc_id in tqdm(range(len(data)), desc="Loading examples with result (r,t) pairs"):
        sample = data[doc_id]
        title = sample["title"]
        preds = agg_results[title]
        insert_count = len(preds)

        while insert_count > 0:
            temp_sample = add_rel_tail_pairs(sample, preds, insert_count, tokenizer)
            entities = temp_sample["vertexSet"]
            entity_start, entity_end = [], []
            # record entities
            for entity in entities:
                for mention in entity:
                    sent_id = mention["sent_id"]
                    pos = mention["pos"]
                    entity_start.append((sent_id, pos[0],))
                    entity_end.append((sent_id, pos[1] - 1,))
            sents, sent_map, sent_pos = add_entity_markers(temp_sample, tokenizer, entity_start, entity_end)
            if len(sents) + 2 <= max_seq_length:  # +2 for [CLS] and [SEP]
                break
            insert_count -= 1
        inserted_triplets += insert_count
        sample = temp_sample if insert_count > 0 else sample

        entities = sample["vertexSet"]
        entity_start, entity_end = [], []
        # record entities
        for entity in entities:
            for mention in entity:
                sent_id = mention["sent_id"]
                pos = mention["pos"]
                entity_start.append((sent_id, pos[0],))
                entity_end.append((sent_id, pos[1] - 1,))

        # add entity markers
        sents, sent_map, sent_pos = add_entity_markers(sample, tokenizer, entity_start, entity_end)

        # training triples with positive examples (entity pairs with labels)
        train_triple = {}
        
        if "labels" in sample:
            for label in sample['labels']:
                evidence = label['evidence']
                r = int(docred_rel2id[label['r']])

                # update training triples
                if (label['h'], label['t']) not in train_triple:
                    train_triple[(label['h'], label['t'])] = [
                        {'relation': r, 'evidence': evidence}]
                else:
                    train_triple[(label['h'], label['t'])].append(
                        {'relation': r, 'evidence': evidence})

        # entity start, end position
        entity_pos = []

        for e in entities:
            entity_pos.append([])
            assert len(e) != 0
            for m in e:
                start = sent_map[m["sent_id"]][m["pos"][0]]
                end = sent_map[m["sent_id"]][m["pos"][1]]
                label = m["type"]
                entity_pos[-1].append((start, end,))
        
        relations, hts, sent_labels = [], [], []

        for h, t in train_triple.keys(): # for every entity pair with gold relation
            relation = [0] * len(docred_rel2id)
            sent_evi = [0] * len(sent_pos)

            for mention in train_triple[h, t]: # for each relation mention with head h and tail t
                relation[mention["relation"]] = 1
                for i in mention["evidence"]:
                    sent_evi[i] += 1

            relations.append(relation)
            hts.append([h, t])
            sent_labels.append(sent_evi)
            pos_samples += 1

        for h in range(len(entities)):
            for t in range(len(entities)):
                # all entity pairs that do not have relation are treated as negative samples
                if h != t and [h, t] not in hts: #and [t, h] not in hts:
                    relation = [1] + [0] * (len(docred_rel2id) - 1)
                    sent_evi = [0] * len(sent_pos)
                    relations.append(relation)

                    hts.append([h, t])
                    sent_labels.append(sent_evi)
                    neg_samples += 1
        assert len(relations) == len(entities) * (len(entities) - 1)
        assert len(sents) < max_seq_length
        sents = sents[:max_seq_length - 2] # truncate, -2 for [CLS] and [SEP]
        input_ids = tokenizer.convert_tokens_to_ids(sents)
        input_ids = tokenizer.build_inputs_with_special_tokens(input_ids)

        seq_len = len(input_ids)
        positions_ids, attention_mask = np.arange(seq_len), np.ones((seq_len, seq_len), dtype=int)
        if insert_count > 0:
            positions_ids, attention_mask = build_pos_att(entities, entity_pos, seq_len, offset=1 if transformer_type in ["bert", "roberta"] else 0)


        feature = [{'input_ids': input_ids,
                   'entity_pos': entity_pos,
                   'labels': relations,
                   'hts': hts,
                   'sent_pos': sent_pos,
                   'sent_labels': sent_labels,
                   'position_ids': positions_ids,
                   'attention_mask': attention_mask,
                   'title': sample['title'],
                   }]
        if single_results != None: # get pseudo documents from predictions of the single run
            offset = 1 if transformer_type in ["bert", "roberta"] else 0
            if sample["title"] in title2preds:
                feature, pos_sample, neg_sample, = get_pseudo_features(feature[0], title2preds[sample["title"]], entities, sent_map, offset, tokenizer)
                pred_pos_samples += pos_sample
                pred_neg_samples += neg_sample
        
        i_line += len(feature)
        features.extend(feature)

    print("# of documents {}.".format(i_line))
    if single_results != None:
        print("# of positive examples {}.".format(pred_pos_samples))
        print("# of negative examples {}.".format(pred_neg_samples))

    else:        
        print("# of positive examples {}.".format(pos_samples))
        print("# of negative examples {}.".format(neg_samples))
    print("# of result (r,t) triplets {}.".format(result_triplets))
    print("# of inserted (r,t) triplets {}.".format(inserted_triplets))

    return features

