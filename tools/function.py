import os

import numpy as np
import torch
from easydict import EasyDict



from sklearn.metrics import classification_report
from sklearn import metrics

import numpy as np
from scipy.optimize import minimize_scalar
def ratio2weight(targets, ratio):
    ratio = torch.from_numpy(ratio).type_as(targets)
    pos_weights = targets * (1 - ratio)
    neg_weights = (1 - targets) * ratio
    weights = torch.exp(neg_weights + pos_weights)

    # for RAP dataloader, targets element may be 2, with or without smooth, some element must great than 1
    weights[targets > 1] = 0.0
    return weights

def count_parameters(model,model2,selected_param_names,selected_param_names2):
    total_params = sum(p.numel() for p in model.parameters())
    total_params += sum(p.numel() for p in model2.parameters())
    selected_params1 = []
    selected_params2 = []
    for name, param in model.named_parameters():
        if any(param_name in name for param_name in selected_param_names):
            selected_params1.append(param)
    for name, param in model2.named_parameters():
        if any(param_name in name for param_name in selected_param_names2):
            selected_params2.append(param)  
      
    selected_params_count1 = sum(p.numel() for p in selected_params1)
    selected_params_count2 = sum(p.numel() for p in selected_params2)
    trainable_percentage = ((selected_params_count1+selected_params_count2) / total_params) * 100 if total_params > 0 else 0
    print(f"MM-former trainable params: {selected_params_count1} || prompt trainable params: {selected_params_count2}")
    print(f"trainable params: {(selected_params_count1+selected_params_count2)} || all params: {total_params} || trainable%: {trainable_percentage:.12f}")
    
class LogVisual:

    def __init__(self, args):
        self.args = vars(args)
        self.train_loss = []
        self.val_loss = []

        self.ap = []
        self.map = []
        self.acc = []
        self.prec = []
        self.recall = []
        self.f1 = []

        self.error_num = []
        self.fn_num = []
        self.fp_num = []

        self.save = False

    def append(self, **kwargs):
        self.save = False

        if 'result' in kwargs:
            self.ap.append(kwargs['result']['label_acc'])
            self.map.append(np.mean(kwargs['result']['label_acc']))
            self.acc.append(np.mean(kwargs['result']['instance_acc']))
            self.prec.append(np.mean(kwargs['result']['instance_precision']))
            self.recall.append(np.mean(kwargs['result']['instance_recall']))
            self.f1.append(np.mean(kwargs['result']['floatance_F1']))

            self.error_num.append(kwargs['result']['error_num'])
            self.fn_num.append(kwargs['result']['fn_num'])
            self.fp_num.append(kwargs['result']['fp_num'])

        if 'train_loss' in kwargs:
            self.train_loss.append(kwargs['train_loss'])
        if 'val_loss' in kwargs:
            self.val_loss.append(kwargs['val_loss'])


def get_pkl_rootpath(dataset):
    root = os.path.join("/dataset", f"{dataset}")
    data_path = os.path.join(root, 'dataset.pkl')

    return data_path

def custom_replace(tensor,on_neg_1,on_zero,on_one):
        res = tensor.clone()
        res[tensor==-1] = on_neg_1
        res[tensor==0] = on_zero
        res[tensor==1] = on_one
        return res

def get_pedestrian_metrics(gt_label, preds_probs, thresholds = None, other = False):
    print(f'Label shape : {gt_label.shape}')
    if thresholds is None :
        thresholds = 0.5
    # Apply per-label thresholds if provided    
    gt_label = (gt_label >= 0.5).astype(int)
    pred_label = (preds_probs >= thresholds).astype(int)
    if other:
        # Add a new column to the gt_label, other, if the sum of a row is zero for any sample set other column to 1, otherwise other column is 0
        other = (gt_label == 0).all(axis=1)
        gt_label = np.column_stack((gt_label, other.astype(int)))
        other = (pred_label == 0).all(axis=1)
        pred_label = np.column_stack((pred_label, other.astype(int)))


     
    eps = 1e-20
    result = EasyDict()

    ###############################
    # label metrics
    # TP + FN
    gt_pos = np.sum((gt_label == 1), axis=0).astype(float)
    # TN + FP
    gt_neg = np.sum((gt_label == 0), axis=0).astype(float)
    # TP
    true_pos = np.sum((gt_label == 1) * (pred_label == 1), axis=0).astype(float)
    # TN
    true_neg = np.sum((gt_label == 0) * (pred_label == 0), axis=0).astype(float)
    # FP
    false_pos = np.sum(((gt_label == 0) * (pred_label == 1)), axis=0).astype(float)
    # FN
    false_neg = np.sum(((gt_label == 1) * (pred_label == 0)), axis=0).astype(float)

    label_pos_recall = 1.0 * true_pos / (gt_pos + eps)  # true positive
    label_neg_recall = 1.0 * true_neg / (gt_neg + eps)  # true negative
    # mean accuracy
    label_ma = (label_pos_recall + label_neg_recall) / 2

    result.label_pos_recall = label_pos_recall
    result.label_neg_recall = label_neg_recall
    result.label_prec = true_pos / (true_pos + false_pos + eps)
    result.label_acc = true_pos / (true_pos + false_pos + false_neg + eps)
    result.label_f1 = 2 * result.label_prec * result.label_pos_recall / (
            result.label_prec + result.label_pos_recall + eps)

    result.label_ma = label_ma
    result.ma = np.mean(label_ma)

    ################
    # instance metrics
    gt_pos = np.sum((gt_label == 1), axis=1).astype(float)
    true_pos = np.sum((pred_label == 1), axis=1).astype(float)
    # true positive
    intersect_pos = np.sum((gt_label == 1) * (pred_label == 1), axis=1).astype(float)
    # IOU
    union_pos = np.sum(((gt_label == 1) + (pred_label == 1)), axis=1).astype(float)

    instance_acc = intersect_pos / (union_pos + eps)
    instance_prec = intersect_pos / (true_pos + eps)
    instance_recall = intersect_pos / (gt_pos + eps)
    instance_f1 = 2 * instance_prec * instance_recall / (instance_prec + instance_recall + eps)

    instance_acc = np.mean(instance_acc)
    instance_prec = np.mean(instance_prec)
    instance_recall = np.mean(instance_recall)
    instance_f1 = np.mean(instance_f1)

    result.instance_acc = instance_acc
    result.instance_prec = instance_prec
    result.instance_recall = instance_recall
    result.instance_f1 = instance_f1

    result.error_num, result.fn_num, result.fp_num = false_pos + false_neg, false_neg, false_pos
    CP = metrics.precision_score(gt_label, pred_label, average='macro')
    CR = metrics.recall_score(gt_label, pred_label, average='macro')
    CF1 = (2*CP*CR)/(CP+CR)
    OP = metrics.precision_score(gt_label, pred_label, average='micro')
    OR = metrics.recall_score(gt_label, pred_label, average='micro')
    OF1 = (2*OP*OR)/(OP+OR)  
    meanAP = metrics.average_precision_score(gt_label,preds_probs, average='macro', pos_label=1)
    result.cf1 = CF1
    result.of1 = OF1
    result.map = meanAP
    print('----')
    print('mAP:   {:0.4f}'.format(meanAP*100))
    print('----')
    print('CP:    {:0.4f}'.format(CP*100))
    print('CR:    {:0.4f}'.format(CR*100))
    print('CF1:   {:0.4f}'.format(CF1*100))
    print('OP:    {:0.4f}'.format(OP*100))
    print('OR:    {:0.4f}'.format(OR*100))
    print('OF1:   {:0.4f}'.format(OF1*100))
    report = classification_report(gt_label, pred_label,digits=3,zero_division=1)
    print(report)
    return result

def get_signle_metrics(gt_label, preds_probs, threshold=0.45):
    pred_label = (preds_probs > threshold).astype(int)
    gt_label = (gt_label > threshold).astype(int)
    eps = 1e-20
    result = EasyDict()

    ###############################
    # label metrics
    # TP + FN
    gt_pos = np.sum((gt_label == 1)).astype(float)
    # TN + FP
    gt_neg = np.sum((gt_label == 0)).astype(float)
    # TP
    true_pos = np.sum((gt_label == 1) * (pred_label == 1)).astype(float)
    # TN
    true_neg = np.sum((gt_label == 0) * (pred_label == 0)).astype(float)
    # FP
    false_pos = np.sum(((gt_label == 0) * (pred_label == 1))).astype(float)
    # FN
    false_neg = np.sum(((gt_label == 1) * (pred_label == 0))).astype(float)

    label_pos_recall = 1.0 * true_pos / (gt_pos + eps)  # true positive
    label_neg_recall = 1.0 * true_neg / (gt_neg + eps)  # true negative
    # mean accuracy
    label_ma = (label_pos_recall + label_neg_recall) / 2

    result.label_pos_recall = label_pos_recall
    result.label_neg_recall = label_neg_recall
    result.label_prec = true_pos / (true_pos + false_pos + eps)
    result.label_acc = true_pos / (true_pos + false_pos + false_neg + eps)
    result.label_f1 = 2 * result.label_prec * result.label_pos_recall / (
            result.label_prec + result.label_pos_recall + eps)

    result.label_ma = label_ma
    result.ma = np.mean(label_ma)

    result.instance_f1 = np.mean(result.label_f1)
    result.instance_acc = np.mean(label_ma)
    result.instance_prec = np.mean(result.label_prec)
    result.instance_recall = np.mean(result.label_pos_recall)


    return result

def find_per_label_thresholds(y_true, y_probs):
    n_labels = y_true.shape[1]
    best_thresholds = np.zeros(n_labels)
    
    for i in range(n_labels):
        def obj(t):
            return -metrics.f1_score(y_true[:, i] > 0.5, y_probs[:, i] > t, average='macro')
        
        res = minimize_scalar(obj, bounds=(0, 1), method='bounded')
        best_thresholds[i] = res.x
        
    return best_thresholds


from sklearn.metrics import precision_recall_curve

def find_per_label_thresholds_auc(y_true, y_probs):
    """
    Finds the optimal threshold for each label to maximize the F1 score.
    """
    n_labels = y_true.shape[1]
    best_thresholds = np.zeros(n_labels)
    
    for i in range(n_labels):
        yt = y_true[:, i] > 0.5
        yp = y_probs[:, i]
        
        # If a label has no positive samples, default threshold to 0.5
        if not np.any(yt):
            best_thresholds[i] = 0.5
            continue
            
        # Get precision, recall, and thresholds from precision_recall_curve
        precision, recall, thresholds = precision_recall_curve(yt, yp)
        
        # Calculate F1 score for all thresholds
        # Handle division by zero safely
        with np.errstate(divide='ignore', invalid='ignore'):
            f1_scores = 2 * (precision * recall) / (precision + recall)
            f1_scores = np.nan_to_num(f1_scores)
            
        # Find the threshold that maximizes the F1 score
        best_idx = np.argmax(f1_scores)
        
        # precision_recall_curve returns thresholds of length n_thresholds 
        # where precision/recall have length n_thresholds + 1
        if best_idx < len(thresholds):
            best_thresholds[i] = thresholds[best_idx]
        else:
            best_thresholds[i] = 1.0  # Fallback if max is at the very end
            
    return best_thresholds