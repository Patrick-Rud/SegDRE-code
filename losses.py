import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

class ATLoss(nn.Module):
    
    def __init__(self):
        super().__init__()

    def forward(self, logits, labels):
        # TH label
        th_label = torch.zeros_like(labels, dtype=torch.float).to(labels)
        th_label[:, 0] = 1.0
        labels[:, 0] = 0.0

        p_mask = labels + th_label
        n_mask = 1 - labels

        # Rank positive classes to TH
        logit1 = logits - (1 - p_mask) * 1e30
        loss1 = -(F.log_softmax(logit1, dim=-1) * labels).sum(1)
        # Rank TH to negative classes
        logit2 = logits - (1 - n_mask) * 1e30
        loss2 = -(F.log_softmax(logit2, dim=-1) * th_label).sum(1)
        # Sum two parts
        loss = loss1 + loss2
        loss = loss.mean()
        return loss

    def get_label(self, logits, num_labels=-1):

        th_logit = logits[:, 0].unsqueeze(1)  # theshold is norelation
        output = torch.zeros_like(logits).to(logits)
        mask = (logits > th_logit)
        if num_labels > 0:
            top_v, _ = torch.topk(logits, num_labels, dim=1)
            top_v = top_v[:, -1] # smallest logits among the num_labels
            # predictions are those logits > thresh and logits >= smallest
            mask = (logits >= top_v.unsqueeze(1)) & mask
        output[mask] = 1.0
        # if no such relation label exist: set its label to 'Nolabel'
        output[:, 0] = (output.sum(1) == 0.).to(logits)
        return output

    def get_score(self, logits, num_labels=-1):

        if num_labels > 0:
            return torch.topk(logits, num_labels, dim=1)
        else:
            return logits[:,1] - logits[:,0], 0


class BaseLoss(nn.Module):
    """
    Unified BaseLoss supporting multiple loss types:
        ['at', 'balance', 'af', 'sat', 'meansat', 'relusat', 'am', 'ncr']

    Usage:
        loss_fn = BaseLoss(loss_type='at')
        loss = loss_fn(logits, labels)
    """
    def __init__(self, loss_type, **kwargs):
        super().__init__()
        self.loss_type = loss_type.lower()
        self.kwargs = kwargs
        # For NCR and ReLUSAT losses
        self.m = kwargs.get("m", 5)
        self.shift = kwargs.get("shift", 0.0)
        self.isReg = kwargs.get("isReg", True)
        self.eps = kwargs.get("eps", 1e-8)
        self.reduction = kwargs.get("reduction", "mean")

    # ----------------------------
    # Dispatcher
    # ----------------------------
    def forward(self, logits, labels):
        if self.loss_type == "at":
            return self._at_loss(logits, labels)
        elif self.loss_type == "balance":
            return self._balance_loss(logits, labels)
        elif self.loss_type == "af":
            return self._af_loss(logits, labels)
        elif self.loss_type == "sat":
            return self._sat_loss(logits, labels)
        elif self.loss_type == "meansat":
            return self._meansat_loss(logits, labels)
        elif self.loss_type == "relusat":
            return self._relusat_loss(logits, labels)
        elif self.loss_type == "am":
            return self._am_loss(logits, labels)
        elif self.loss_type == "ncr":
            return self._ncr_loss(logits, labels)
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")
    
    # ----------------------------
    # Helper functions
    # ----------------------------
    def get_label(self, logits, num_labels=-1):
        if self.loss_type == "balance":
            th_logit = torch.zeros_like(logits[..., :1])
        else:
            th_logit = logits[:, 0].unsqueeze(1)
        output = torch.zeros_like(logits).to(logits)
        mask = logits > th_logit
        if num_labels > 0:
            top_v, _ = torch.topk(logits, num_labels, dim=1)
            top_v = top_v[:, -1]
            mask = (logits >= top_v.unsqueeze(1)) & mask
        output[mask] = 1.0
        output[:, 0] = (output.sum(1) == 0.).to(logits)
        return output

    def get_score(self, logits, num_labels=-1):
        if num_labels > 0:
            return torch.topk(logits, num_labels, dim=1)
        else:
            return logits[:, 1] - logits[:, 0], 0

    # ----------------------------
    # Loss implementations
    # ----------------------------
    def _at_loss(self, logits, labels):
        th_label = torch.zeros_like(labels, dtype=torch.float).to(labels)
        th_label[:, 0] = 1.0
        labels[:, 0] = 0.0
        p_mask = labels + th_label
        n_mask = 1 - labels
        logit1 = logits - (1 - p_mask) * 1e30
        loss1 = -(F.log_softmax(logit1, dim=-1) * labels).sum(1)
        logit2 = logits - (1 - n_mask) * 1e30
        loss2 = -(F.log_softmax(logit2, dim=-1) * th_label).sum(1)
        return (loss1 + loss2).mean()

    def _balance_loss(self, logits, labels):
        y_true = labels
        y_pred = logits
        y_pred = (1 - 2 * y_true) * y_pred
        y_pred_neg = y_pred - y_true * 1e30
        y_pred_pos = y_pred - (1 - y_true) * 1e30
        zeros = torch.zeros_like(y_pred[..., :1])
        y_pred_neg = torch.cat([y_pred_neg, zeros], dim=-1)
        y_pred_pos = torch.cat((y_pred_pos, zeros), dim=-1)
        neg_loss = torch.logsumexp(y_pred_neg, axis=-1)
        pos_loss = torch.logsumexp(y_pred_pos, axis=-1)
        return (neg_loss + pos_loss).mean()

    def _af_loss(self, logits, labels):
        th_label = torch.zeros_like(labels, dtype=torch.float).to(labels)
        th_label[:, 0] = 1.0
        labels[:, 0] = 0.0
        n_mask = 1 - labels
        num_ex, num_class = labels.size()
        th_mask = torch.cat(num_class * [logits[:, :1]], dim=1)
        logit_th = torch.cat([logits.unsqueeze(1), 1.0 * th_mask.unsqueeze(1)], dim=1)
        log_probs = F.log_softmax(logit_th, dim=1)
        probs = torch.exp(log_probs)
        prob_0 = probs[:, 1, :]
        prob_0_gamma = torch.pow(prob_0, 1)
        log_prob_1 = log_probs[:, 0, :]
        logit2 = logits - (1 - n_mask) * 1e30
        rank2 = F.log_softmax(logit2, dim=-1)
        loss1 = - (log_prob_1 * (1 + prob_0_gamma) * labels)
        loss2 = -(rank2 * th_label).sum(1)
        return 1.0 * loss1.sum(1).mean() + 1.0 * loss2.mean()

    def _sat_loss(self, logits, labels):
        exp_th = torch.exp(logits[:, 0].unsqueeze(dim=1))
        p_prob = torch.exp(logits) / (torch.exp(logits) + exp_th)
        n_prob = exp_th / (exp_th + torch.exp(logits))
        p_item = -torch.log(p_prob + 1e-30) * labels
        p_item = p_item[:, 1:]
        n_item = -torch.log(n_prob + 1e-30) * (1 - labels)
        n_item = n_item[:, 1:]
        return (p_item.sum(1) + n_item.sum(1)).mean()

    def _meansat_loss(self, logits, labels):
        exp_th = torch.exp(logits[:, 0].unsqueeze(dim=1))
        p_prob = torch.exp(logits) / (torch.exp(logits) + exp_th)
        n_prob = exp_th / (exp_th + torch.exp(logits))
        p_num = labels[:, 1:].sum(dim=1)
        n_num = 96 - p_num
        p_item = -torch.log(p_prob + 1e-30) * labels
        p_item = p_item[:, 1:]
        n_item = -torch.log(n_prob + 1e-30) * (1 - labels)
        n_item = n_item[:, 1:]
        p_loss = p_item.sum(1) / (p_num + 1e-30)
        n_loss = n_item.sum(1) / (n_num + 1e-30)
        return (p_loss + n_loss).mean()

    def _relusat_loss(self, logits, labels):
        m = self.m
        p_logits_diff = logits[:, 0].unsqueeze(dim=1) - logits
        p_logits_imp = F.relu(p_logits_diff + m)
        p_logits_imp = p_logits_imp * labels
        p_logits_imp = p_logits_imp[:, 1:]
        p_logits_imp = p_logits_imp / (p_logits_imp.sum(dim=1).unsqueeze(dim=1) + 1e-30)
        n_logits_diff = logits - logits[:, 0].unsqueeze(dim=1)
        n_logits_imp = F.relu(n_logits_diff + m)
        n_logits_imp = n_logits_imp * (1 - labels)
        n_logits_imp = n_logits_imp[:, 1:]
        n_logits_imp = n_logits_imp / (n_logits_imp.sum(dim=1).unsqueeze(dim=1) + 1e-30)
        exp_th = torch.exp(logits[:, 0].unsqueeze(dim=1))
        p_prob = torch.exp(logits) / (torch.exp(logits) + exp_th)
        n_prob = exp_th / (exp_th + torch.exp(logits))
        p_item = -torch.log(p_prob + 1e-30) * labels
        p_item = p_item[:, 1:] * p_logits_imp
        n_item = -torch.log(n_prob + 1e-30) * (1 - labels)
        n_item = n_item[:, 1:] * n_logits_imp
        return (p_item.sum(1) + n_item.sum(1)).mean()

    def _am_loss(self, logits, labels):
        th_label = torch.zeros_like(labels, dtype=torch.float).to(labels)
        th_label[:, 0] = 1.0
        labels[:, 0] = 0.0
        p_mask = labels
        n_mask = 1 - labels
        n_mask[:, 0] = 0.0
        logit3 = 1 - logits + logits[:, 0].unsqueeze(1)
        loss3 = (F.relu(logit3) * p_mask).sum(1)
        logit4 = 1 + logits - logits[:, 0].unsqueeze(1)
        loss4 = (F.relu(logit4) * n_mask).sum(1)
        return (loss3 + loss4).mean()

    def _ncr_loss(self, logits, labels):
        rel_margin = logits[:, 1:] - logits[:, 0].unsqueeze(1)
        loss = self._compute_CE(rel_margin.float(), labels[:, 1:].float())
        if self.isReg:
            na_margin = logits[:, 0] - logits[:, 1:].mean(-1)
            loss += self._compute_CE(na_margin.float(), labels[:, 0].float())
        if self.reduction == "mean":
            loss /= labels.shape[0]
        return loss

    def _compute_CE(self, x, y):
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid
        if self.shift is not None and self.shift > 0:
            xs_neg = (xs_neg + self.shift).clamp(max=1)
        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))
        return - (los_pos + los_neg).sum()

