import ujson as json
from collections import Counter, defaultdict
import os
from typing import List
import numpy as np
import argparse


def get_entity_intra_relation_count(doc) -> List[int]:
    '''
    get the intra-sentence relation count for each entity in the document
    doc: an entry in DocRED dataset
    return: list of intra-sentence relation counts for each entity
    '''
    ent_count = len(doc["vertexSet"])
    intra_rel_count = [0] * ent_count
    for label in doc["labels"]:
        if len(label["evidence"]) > 1:
            continue
        h, t = label["h"], label["t"]
        intra_rel_count[h] += 1
        intra_rel_count[t] += 1
    return intra_rel_count

def get_entity_relation_count(doc) -> List[int]:
    '''
    get the relation count for each entity in the document
    doc: an entry in DocRED dataset
    return: list of intra-sentence relation counts for each entity
    '''
    ent_count = len(doc["vertexSet"])
    intra_rel_count = [0] * ent_count
    for label in doc["labels"]:
        h, t = label["h"], label["t"]
        intra_rel_count[h] += 1
        intra_rel_count[t] += 1
    return intra_rel_count


def select_salient_entity_by_intra_relation(doc) -> List[int]:
    '''
    select the entities with most intra-sentence relations
    doc: an entry in DocRED dataset
    return: entity index list
    '''
    intra_rel_count = Counter()
    for label in doc["labels"]:
        if len(label["evidence"]) > 1:
            continue
        h, t = label["h"], label["t"]
        intra_rel_count[h] += 1
        intra_rel_count[t] += 1
    if not intra_rel_count:
        return []
    max_count = max(intra_rel_count.values())
    candidates = [ent for ent, count in intra_rel_count.items() if count == max_count]
    return candidates

def select_salient_entity_by_relation(doc) -> List[int]:
    '''
    select the entities with most relations
    doc: an entry in DocRED dataset
    return: entity index list
    '''
    rel_count = Counter()
    for label in doc["labels"]:
        h, t = label["h"], label["t"]
        rel_count[h] += 1
        rel_count[t] += 1
    if not rel_count:
        return []
    max_count = max(rel_count.values())
    candidates = [ent for ent, count in rel_count.items() if count == max_count]
    return candidates

def select_salient_entity_by_mention(doc) -> List[int]:
    '''
    select the entities with most mentions
    doc: an entry in DocRED dataset
    return: entity index list
    '''
    mention_count = Counter()
    for idx, mentions in enumerate(doc["vertexSet"]):
        mention_count[idx] = len(mentions)
    if not mention_count:
        return []
    max_count = max(mention_count.values())
    candidates = [ent for ent, count in mention_count.items() if count == max_count]
    return candidates

def select_salient_entity_random(doc) -> List[int]:
    '''
    randomly select an entity as salient entity
    doc: an entry in DocRED dataset
    return: entity index list
    '''
    ent_count = len(doc["vertexSet"])
    if ent_count == 0:
        return []
    import random
    rand_idx = random.randint(0, ent_count - 1)
    return [rand_idx]

def select_salient_entity_by_edit_distance(doc) -> List[int]:
    '''
    select the entities with minimum edit distance between title and mentions
    doc: an entry in DocRED dataset
    return: entity index list
    '''
    def edit_distance(s1, s2):
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i - 1] == s2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    dp[i][j] = min(dp[i - 1][j] + 1,    # deletion
                                   dp[i][j - 1] + 1,    # insertion
                                   dp[i - 1][j - 1] + 1) # substitution
        return dp[m][n]
    ent_distance = Counter()
    for idx, mentions in enumerate(doc["vertexSet"]):
        min_distance = 1e6
        for mention in mentions:
            min_distance = min(min_distance, edit_distance(doc["title"], mention["name"]))
        ent_distance[idx] = min_distance
    if not ent_distance:
        return []
    min_distance = min(ent_distance.values())
    candidates = [ent for ent, dist in ent_distance.items() if dist == min_distance]
    return candidates

def select_salient_entity(doc, standard="max_relation_intra"):
    '''
    doc: an entry in DocRED dataset
    standard: ["max_relation_intra", "max_relation", "max_mention", "edit_distance"]
    return: entity index list
    '''
    if standard == "max_relation_intra":
        ret = select_salient_entity_by_intra_relation(doc)
        if not ret:
            ret = select_salient_entity_by_relation(doc)
        if not ret:
            ret = select_salient_entity_by_mention(doc)
        return ret
    elif standard == "max_relation":
        ret = select_salient_entity_by_relation(doc)
        if not ret:
            ret = select_salient_entity_by_mention(doc)
        return ret
    elif standard == "max_mention":
        return select_salient_entity_by_mention(doc)
    elif standard == "random":
        return select_salient_entity_random(doc)
    elif standard == "edit_distance":
        return select_salient_entity_by_edit_distance(doc)
    else:
        raise ValueError(f"Unknown standard: {standard}")


def split_dataset(dev_file):
    '''
    one ht pair may have multiple relations, so the dense number here will be bigger than pos_examples in read_docred_part('dense')
    '''
    dense_dataset, sparse_dataset = [], []
    results = []
    dense_label, sparse_label = 0, 0
    docs = json.load(open(dev_file, "r"))
    for doc in docs:
        dense_doc, sparse_doc = {}, {}
        dense_doc["vertexSet"] = sparse_doc["vertexSet"] = doc["vertexSet"]
        dense_doc["title"] = sparse_doc["title"] = doc["title"]
        dense_doc["sents"] = sparse_doc["sents"] = doc["sents"]
        dense_doc["labels"] = []
        sparse_doc["labels"] = []
        # salient_entities = select_salient_entity(doc, "max_relation_intra")
        salient_entities = doc["salient_ents"]
        dense_doc["salient_ents"] = sparse_doc["salient_ents"] = salient_entities
        for label in doc["labels"]:
            h, t = label["h"], label["t"]
            # if (h in salient_entities or t in salient_entities) and (len(label["evidence"]) <= 1):
            if (h in salient_entities or t in salient_entities):
                dense_doc["labels"].append(label)
                dense_label += 1
                results.append({
                    'title': doc["title"],
                    'h_idx': label['h'],
                    't_idx': label['t'],
                    'r': label['r'],
                    'evidence': label['evidence'],
                })
            else:
                sparse_doc["labels"].append(label)
                sparse_label += 1
        dense_dataset.append(dense_doc)
        sparse_dataset.append(sparse_doc)
    dense_file = os.path.splitext(dev_file)[0] + f"_dense.json"
    sparse_file = os.path.splitext(dev_file)[0] + f"_sparse.json"
    result_file = os.path.splitext(dev_file)[0] + f"_dense_results.json"
    with open(dense_file, "w") as f:
        json.dump(dense_dataset, f)
    with open(sparse_file, "w") as f:
        json.dump(sparse_dataset, f)
    with open(result_file, "w") as fh:
        json.dump(results, fh)
    print(f"Dense dataset saved to {dense_file} with {len(dense_dataset)} entries and {dense_label} labels.")
    print(f"Sparse dataset saved to {sparse_file} with {len(sparse_dataset)} entries and {sparse_label} labels.")
    return dense_dataset, sparse_dataset


def add_salient_sign_to_dataset(dev_file, salient_standard='max_relation', preds=None):
    '''
    add salient entity sign to each document in dev_file
    '''
    # result_file = os.path.splitext(dev_file)[0] + f"_{salient_standard}.json"
    docs = json.load(open(dev_file, "r"))
    if preds is not None:
        assert len(docs) == len(preds)
        for doc, pred in zip(docs, preds):
            doc["salient_ents"] = [pred]
    else:
        for doc in docs:
            salient_entities = select_salient_entity(doc, salient_standard)
            doc["salient_ents"] = salient_entities

    # with open(result_file, "w") as f:
    #     json.dump(docs, f)
    return docs

if __name__ == "__main__":
    train_file = "dataset/docred/train_annotated.json"
    standard = 'max_relation'
    docs = add_salient_sign_to_dataset("dataset/docred/train_annotated.json", preds=standard)
    result_file = os.path.splitext(train_file)[0] + f"_{standard}.json"
    with open(result_file, "w") as f:
        json.dump(docs, f)
    split_dataset("dataset/docred/train_annotated_max_relation.json")
    split_dataset("dataset/docred/dev_with_salients.json")

