'''
This is a supporting library with the code of the model.

Paper: Predicting Dynamic Embedding Trajectory in Temporal Interaction Networks. S. Kumar, X. Zhang, J. Leskovec. ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), 2019. 
'''

from __future__ import division
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.autograd import Variable
from torch import optim
import numpy as np
import math, random
import sys
from collections import defaultdict
import os
import gpustat
from itertools import chain
from tqdm import tqdm, trange, tqdm_notebook, tnrange
import csv
import json

PATH = "./"

try:
    get_ipython
    trange = tnrange
    tqdm = tqdm_notebook
except NameError:
    pass

total_reinitialization_count = 0

# A NORMALIZATION LAYER
class NormalLinear(nn.Linear):
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.normal_(0, stdv)
        if self.bias is not None:
            self.bias.data.normal_(0, stdv)


# THE JODIE MODULE
class JODIE(nn.Module):
    def __init__(self, args, num_features, num_users, num_items):
        super(JODIE,self).__init__()

        print("*** Initializing the JODIE model ***")
        self.modelname = args.model
        self.embedding_dim = args.embedding_dim
        self.num_users = num_users
        self.num_items = num_items
        self.user_static_embedding_size = num_users
        self.item_static_embedding_size = num_items

        print("Initializing user and item embeddings")
        self.initial_user_embedding = nn.Parameter(torch.Tensor(args.embedding_dim))
        self.initial_item_embedding = nn.Parameter(torch.Tensor(args.embedding_dim))

        # Timediff embedding parameters
        self.timediff_embed_dim = args.timediff_embed_dim
        self.timediff_embed_layers = args.timediff_embed_layers
        self.timediff_activation = args.timediff_activation
        self.timediff_separate_encoder = getattr(args, 'timediff_separate_encoder', False)
        
        # Calculate effective timediff dimension
        if self.timediff_embed_layers == 0:
            # No embedding: use scalar timediff directly
            effective_timediff_dim = 1
        else:
            # Use embedding dimension
            effective_timediff_dim = self.timediff_embed_dim
        
        # Build timediff embedding layers only if timediff_embed_layers > 0
        if self.timediff_embed_layers > 0:
            print("Initializing timediff embedding layers")
            # Get activation function
            if self.timediff_activation == 'relu':
                activation_fn = nn.ReLU()
            elif self.timediff_activation == 'leaky_relu':
                activation_fn = nn.LeakyReLU()
            else:
                activation_fn = nn.ReLU()
            
            # Build timediff embedding MLP
            # Activation is applied after every layer
            timediff_layers = []
            for layer_idx in range(self.timediff_embed_layers):
                if layer_idx == 0:
                    # First layer: 1 -> embedding_dim
                    timediff_layers.append(nn.Linear(1, self.timediff_embed_dim))
                else:
                    # Subsequent layers: embedding_dim -> embedding_dim
                    timediff_layers.append(nn.Linear(self.timediff_embed_dim, self.timediff_embed_dim))
                
                # Apply activation after each layer
                timediff_layers.append(activation_fn)
            
            if self.timediff_separate_encoder:
                # Separate encoders for user and item
                self.user_timediff_embedding = nn.Sequential(*timediff_layers)
                self.item_timediff_embedding = nn.Sequential(*[
                    nn.Linear(1, self.timediff_embed_dim) if i == 0 else 
                    nn.Linear(self.timediff_embed_dim, self.timediff_embed_dim) if isinstance(timediff_layers[i], nn.Linear) else 
                    activation_fn
                    for i in range(len(timediff_layers))
                ])
            else:
                # Shared encoder
                self.timediff_embedding = nn.Sequential(*timediff_layers)
        
        rnn_input_size_items = rnn_input_size_users = self.embedding_dim + effective_timediff_dim + num_features

        print("Initializing user and item RNNs")
        self.item_rnn = nn.RNNCell(rnn_input_size_users, self.embedding_dim)
        self.user_rnn = nn.RNNCell(rnn_input_size_items, self.embedding_dim)

        print("Initializing linear layers")
        self.linear_layer1 = nn.Linear(self.embedding_dim, 50)
        self.linear_layer2 = nn.Linear(50, 2)
        self.prediction_layer = nn.Linear(self.user_static_embedding_size + self.item_static_embedding_size + self.embedding_dim * 2, self.item_static_embedding_size + self.embedding_dim)
        self.embedding_layer = NormalLinear(1, self.embedding_dim)
        
        # Gated Fusion for drop/swap original embeddings
        print("Initializing gated fusion layers")
        self.user_gate_fusion = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.item_gate_fusion = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        
        print("*** JODIE initialization complete ***\n\n")
        
    def forward(self, user_embeddings, item_embeddings, timediffs=None, features=None, select=None):
        # Embed timediffs based on layer configuration
        if self.timediff_embed_layers == 0:
            # No embedding: use scalar timediff directly
            timediff_embedded = timediffs
        else:
            # Use embedding layers
            if self.timediff_separate_encoder:
                if select == 'user_update':
                    timediff_embedded = self.user_timediff_embedding(timediffs)
                elif select == 'item_update':
                    timediff_embedded = self.item_timediff_embedding(timediffs)
            else:
                timediff_embedded = self.timediff_embedding(timediffs)
        
        if select == 'item_update':
            input1 = torch.cat([user_embeddings, timediff_embedded, features], dim=1)
            item_embedding_output = self.item_rnn(input1, item_embeddings)
            return F.normalize(item_embedding_output)

        elif select == 'user_update':
            input2 = torch.cat([item_embeddings, timediff_embedded, features], dim=1)
            user_embedding_output = self.user_rnn(input2, user_embeddings)
            return F.normalize(user_embedding_output)

        elif select == 'project':
            user_projected_embedding = self.context_convert(user_embeddings, timediffs, features)
            #user_projected_embedding = torch.cat([input3, item_embeddings], dim=1)
            return user_projected_embedding

    def context_convert(self, embeddings, timediffs, features):
        new_embeddings = embeddings * (1 + self.embedding_layer(timediffs))
        return new_embeddings

    def predict_label(self, user_embeddings):
        X_out = nn.ReLU()(self.linear_layer1(user_embeddings))
        X_out = self.linear_layer2(X_out)
        return X_out

    def predict_item_embedding(self, user_embeddings):
        X_out = self.prediction_layer(user_embeddings)
        return X_out
    
    def fuse_embeddings(self, embeddings_drop, embeddings_swap, gate_layer):
        """
        Gated fusion of drop and swap embeddings with normalization.
        embeddings_drop: (B, D) - drop view original embeddings
        embeddings_swap: (B, D) - swap view original embeddings
        gate_layer: nn.Linear layer for gating
        return: (B, D) normalized fused embeddings
        """
        # Concatenate drop and swap embeddings
        concat_emb = torch.cat([embeddings_drop, embeddings_swap], dim=1)  # (B, 2D)
        # Compute gate
        gate = torch.sigmoid(gate_layer(concat_emb))  # (B, D)
        # Fuse: gate * drop + (1 - gate) * swap
        fused = gate * embeddings_drop + (1 - gate) * embeddings_swap
        # Normalize for consistency
        fused = F.normalize(fused, dim=1)
        return fused
    
    def compute_cl_loss(self, anchor_embeddings, positive_embeddings, all_embeddings, anchor_indices, negative_indices, temperature=0.2):
        """
        InfoNCE loss for contrastive learning
        :param anchor_embeddings: (B, D)
        :param positive_embeddings: (B, D)
        :param all_embeddings: (N, D)
        :param anchor_indices: indices of anchor embeddings in all_embeddings
        :param negative_indices: indices of negative embeddings in all_embeddings
        :param temperature: scaling factor for softmax
        :return: scalar contrastive loss
        """
        # 1. Construct positive embeddings
        positive_embeddings = positive_embeddings  # (B, D)

        # 2. Normalize embeddings as well
        anchor_norm = F.normalize(anchor_embeddings, dim=1)  # (B, D)
        positive_norm = F.normalize(positive_embeddings, dim=1)  # (B, D)
        all_norm = F.normalize(all_embeddings, dim=1)  # (N, D)

        # 3. Compute similarity for positive pairs
        positive_logits = torch.sum(anchor_norm * positive_norm, dim=1, keepdim=True) / temperature  # (B, 1)

        # 4. Compute similarity matrix: anchor vs negatives
        negative_norm = all_norm[negative_indices]  # (M, D)
        negative_logits = torch.matmul(anchor_norm, negative_norm.T) / temperature  # (B, M)
        masks = (anchor_indices.unsqueeze(1) == negative_indices.unsqueeze(0))  # (B, M)
        negative_logits[masks] = float('-inf')  # Exclude anchor itself

        # 5. Concatenate positives with negatives
        logits = torch.cat([positive_logits, negative_logits], dim=1)  # (B, 1 + M)

        # 6. Create labels: positive is at index 0
        labels = torch.zeros(logits.size(0), dtype=torch.long).to(anchor_embeddings.device)  # (B,)

        # 7. Compute InfoNCE loss
        loss = F.cross_entropy(logits, labels)

        return loss


# INITIALIZE T-BATCH VARIABLES
def reinitialize_tbatches():
    global current_tbatches_interactionids, current_tbatches_user, current_tbatches_item, current_tbatches_timestamp, current_tbatches_feature, current_tbatches_label, current_tbatches_previous_item
    global tbatchid_user, tbatchid_item, current_tbatches_user_timediffs, current_tbatches_item_timediffs, current_tbatches_user_timediffs_next

    # list of users of each tbatch up to now
    current_tbatches_interactionids = defaultdict(list)
    current_tbatches_user = defaultdict(list)
    current_tbatches_item = defaultdict(list)
    current_tbatches_timestamp = defaultdict(list)
    current_tbatches_feature = defaultdict(list)
    current_tbatches_label = defaultdict(list)
    current_tbatches_previous_item = defaultdict(list)
    current_tbatches_user_timediffs = defaultdict(list)
    current_tbatches_item_timediffs = defaultdict(list)
    current_tbatches_user_timediffs_next = defaultdict(list)

    # the latest tbatch a user is in
    tbatchid_user = defaultdict(lambda: -1)

    # the latest tbatch a item is in
    tbatchid_item = defaultdict(lambda: -1)

    global total_reinitialization_count
    total_reinitialization_count +=1

# Initialize t-batch variable for Drop View
def reinitialize_tbatches_drop_view():
    global current_tbatches_interactionids_drop_view, current_tbatches_user_drop_view, current_tbatches_item_drop_view
    global current_tbatches_timestamp_drop_view, current_tbatches_feature_drop_view, current_tbatches_label_drop_view
    global current_tbatches_previous_item_drop_view, current_tbatches_user_timediffs_drop_view
    global current_tbatches_item_timediffs_drop_view, current_tbatches_user_timediffs_next_drop_view
    global tbatchid_user_drop_view, tbatchid_item_drop_view

    # list of users of each tbatch up to now
    current_tbatches_interactionids_drop_view = defaultdict(list)
    current_tbatches_user_drop_view = defaultdict(list)
    current_tbatches_item_drop_view = defaultdict(list)
    current_tbatches_timestamp_drop_view = defaultdict(list)
    current_tbatches_feature_drop_view = defaultdict(list)
    current_tbatches_label_drop_view = defaultdict(list)
    current_tbatches_previous_item_drop_view = defaultdict(list)
    current_tbatches_user_timediffs_drop_view = defaultdict(list)
    current_tbatches_item_timediffs_drop_view = defaultdict(list)
    current_tbatches_user_timediffs_next_drop_view = defaultdict(list)

    # the latest tbatch a user is in
    tbatchid_user_drop_view = defaultdict(lambda: -1)

    # the latest tbatch a item is in
    tbatchid_item_drop_view = defaultdict(lambda: -1)


# Initialize t-batch variable for Swap View
def reinitialize_tbatches_swap_view():
    global current_tbatches_interactionids_swap_view, current_tbatches_user_swap_view, current_tbatches_item_swap_view
    global current_tbatches_timestamp_swap_view, current_tbatches_feature_swap_view, current_tbatches_label_swap_view
    global current_tbatches_previous_item_swap_view, current_tbatches_user_timediffs_swap_view
    global current_tbatches_item_timediffs_swap_view, current_tbatches_user_timediffs_next_swap_view
    global tbatchid_user_swap_view, tbatchid_item_swap_view

    # list of users of each tbatch up to now
    current_tbatches_interactionids_swap_view = defaultdict(list)
    current_tbatches_user_swap_view = defaultdict(list)
    current_tbatches_item_swap_view = defaultdict(list)
    current_tbatches_timestamp_swap_view = defaultdict(list)
    current_tbatches_feature_swap_view = defaultdict(list)
    current_tbatches_label_swap_view = defaultdict(list)
    current_tbatches_previous_item_swap_view = defaultdict(list)
    current_tbatches_user_timediffs_swap_view = defaultdict(list)
    current_tbatches_item_timediffs_swap_view = defaultdict(list)
    current_tbatches_user_timediffs_next_swap_view = defaultdict(list)

    # the latest tbatch a user is in
    tbatchid_user_swap_view = defaultdict(lambda: -1)

    # the latest tbatch a item is in
    tbatchid_item_swap_view = defaultdict(lambda: -1)


# CALCULATE LOSS FOR THE PREDICTED USER STATE 
def calculate_state_prediction_loss(model, tbatch_interactionids, user_embeddings_time_series, y_true, loss_function):
    # PREDCIT THE LABEL FROM THE USER DYNAMIC EMBEDDINGS
    prob = model.predict_label(user_embeddings_time_series[tbatch_interactionids,:])
    y = Variable(torch.LongTensor(y_true).cuda()[tbatch_interactionids])
    
    loss = loss_function(prob, y)

    return loss


# SAVE TRAINED MODEL TO DISK
def save_model(model, optimizer, args, epoch, user_embeddings, item_embeddings, train_end_idx, user_embeddings_time_series=None, item_embeddings_time_series=None, path=PATH):
    print("*** Saving embeddings and model ***")
    state = {
            'user_embeddings': user_embeddings.data.cpu().numpy(),
            'item_embeddings': item_embeddings.data.cpu().numpy(),
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer' : optimizer.state_dict(),
            'train_end_idx': train_end_idx
            }

    if user_embeddings_time_series is not None:
        state['user_embeddings_time_series'] = user_embeddings_time_series.data.cpu().numpy()
        state['item_embeddings_time_series'] = item_embeddings_time_series.data.cpu().numpy()

    directory = os.path.join(path, 'saved_models/%s/' % args.network)
    if not os.path.exists(directory):
        os.makedirs(directory)

    filename = (
        f'saved_models/{args.network}/{args.model}_{epoch}_dr{args.drop_rate}'
        f'_dclw{args.drop_cl_weight}_sclw{args.swap_cl_weight}_clt{args.tau}.pth.tar'
    )
    torch.save(state, filename)
    print(f"*** Saved embeddings and model to file: {filename} ***\n\n")


# LOAD PREVIOUSLY TRAINED AND SAVED MODEL
def load_model(model, optimizer, args, epoch):
    modelname = args.model
    filename = (
        f'saved_models/{args.network}/{modelname}_{epoch}_dr{args.drop_rate}'
        f'_dclw{args.drop_cl_weight}_sclw{args.swap_cl_weight}_clt{args.tau}.pth.tar'
    )
    try:
        checkpoint = torch.load(filename, weights_only=False)
    except:
        checkpoint = torch.load(filename)
    
    print(f"Loading saved embeddings and model: {filename}")
    args.start_epoch = checkpoint['epoch']
    user_embeddings = Variable(torch.from_numpy(checkpoint['user_embeddings']).cuda())
    item_embeddings = Variable(torch.from_numpy(checkpoint['item_embeddings']).cuda())
    try:
        train_end_idx = checkpoint['train_end_idx'] 
    except KeyError:
        train_end_idx = None

    try:
        user_embeddings_time_series = Variable(torch.from_numpy(checkpoint['user_embeddings_time_series']).cuda())
        item_embeddings_time_series = Variable(torch.from_numpy(checkpoint['item_embeddings_time_series']).cuda())
    except:
        user_embeddings_time_series = None
        item_embeddings_time_series = None

    model.load_state_dict(checkpoint['state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer'])

    return [model, optimizer, user_embeddings, item_embeddings, user_embeddings_time_series, item_embeddings_time_series, train_end_idx]


# SET USER AND ITEM EMBEDDINGS TO THE END OF THE TRAINING PERIOD 
def set_embeddings_training_end(user_embeddings, item_embeddings, user_embeddings_time_series, item_embeddings_time_series, user_data_id, item_data_id, train_end_idx):
    userid2lastidx = {}
    for cnt, userid in enumerate(user_data_id[:train_end_idx]):
        userid2lastidx[userid] = cnt
    itemid2lastidx = {}
    for cnt, itemid in enumerate(item_data_id[:train_end_idx]):
        itemid2lastidx[itemid] = cnt

    try:
        embedding_dim = user_embeddings_time_series.size(1)
    except:
        embedding_dim = user_embeddings_time_series.shape[1]
    for userid in userid2lastidx:
        user_embeddings[userid, :embedding_dim] = user_embeddings_time_series[userid2lastidx[userid]]
    for itemid in itemid2lastidx:
        item_embeddings[itemid, :embedding_dim] = item_embeddings_time_series[itemid2lastidx[itemid]]

    user_embeddings.detach_()
    item_embeddings.detach_()


# SELECT THE GPU WITH MOST FREE MEMORY TO SCHEDULE JOB 
def select_free_gpu():
    mem = []
    gpus = list(set(range(torch.cuda.device_count()))) # list(set(X)) is done to shuffle the array
    for i in gpus:
        gpu_stats = gpustat.GPUStatCollection.new_query()
        mem.append(gpu_stats.jsonify()["gpus"][i]["memory.used"])
    return str(gpus[np.argmin(mem)])

def compute_metrics(ranks, relevances=None, k_list=[1, 5, 10]):
    metrics = []
    ranks = np.array(ranks)

    # If no relevance scores are provided, assume binary relevance (1 for correct item)
    if relevances is None:
        relevances = np.ones_like(ranks)

    # MRR
    metrics.append(np.mean(1.0 / ranks))

    # Recall @k
    for k in k_list:
        metrics.append(np.mean(ranks <= k))

    # NDCG @k
    for k in k_list:
        ndcgs = []
        for rank, rel in zip(ranks, relevances):
            if rank <= k:
                dcg = rel / np.log2(rank + 1)
            else:
                dcg = 0.0
            idcg = rel / np.log2(1 + 1) if rel > 0 else 1e-10
            ndcg = dcg / idcg
            ndcgs.append(ndcg)
        metrics.append(np.mean(ndcgs))

    return metrics

def eval_model(args, model, user_embeddings, item_embeddings, user_embeddings_static, item_embeddings_static, 
              start_idx, end_idx,
              
              num_users, num_items, user_sequence_id, item_sequence_id, feature_sequence,
              user_timediffs_sequence, item_timediffs_sequence, timestamp_sequence, user_previous_itemid_sequence):
    
    # Performance record
    ranks = []
    model.eval()
    with torch.no_grad():
        for j in trange(start_idx, end_idx, ncols = 50):
            # LOAD INTERACTION J
            userid = user_sequence_id[j]
            itemid = item_sequence_id[j]
            feature = feature_sequence[j]
            user_timediff = user_timediffs_sequence[j]
            item_timediff = item_timediffs_sequence[j]
            timestamp = timestamp_sequence[j]
            itemid_previous = user_previous_itemid_sequence[j]

            # LOAD USER AND ITEM EMBEDDING
            user_embedding_input = user_embeddings[torch.LongTensor([userid]).cuda()]
            user_embedding_static_input = user_embeddings_static[torch.LongTensor([userid]).cuda()]
            item_embedding_input = item_embeddings[torch.LongTensor([itemid]).cuda()]
            item_embedding_static_input = item_embeddings_static[torch.LongTensor([itemid]).cuda()]
            feature_tensor = torch.Tensor(feature).cuda().unsqueeze(0)
            user_timediffs_tensor = torch.Tensor([user_timediff]).cuda().unsqueeze(0)
            item_timediffs_tensor = torch.Tensor([item_timediff]).cuda().unsqueeze(0)
            item_embedding_previous = item_embeddings[torch.LongTensor([itemid_previous]).cuda()]

            # PROJECT USER EMBEDDING
            user_projected_embedding = model.forward(user_embedding_input, item_embedding_previous, timediffs=user_timediffs_tensor, features=feature_tensor, select='project')
            user_item_embedding = torch.cat([user_projected_embedding, item_embedding_previous, item_embeddings_static[torch.LongTensor([itemid_previous]).cuda()], user_embedding_static_input], dim=1)

            # PREDICT ITEM EMBEDDING
            predicted_item_embedding = model.predict_item_embedding(user_item_embedding)

            # CALCULATE DISTANCE OF PREDICTED ITEM EMBEDDING TO ALL ITEMS
            euclidean_distances = nn.PairwiseDistance()(predicted_item_embedding.repeat(num_items, 1), torch.cat([item_embeddings, item_embeddings_static], dim=1)).squeeze(-1)

            # CALCULATE RANK OF THE TRUE ITEM AMONG ALL ITEMS
            true_item_distance = euclidean_distances[itemid]
            euclidean_distances_smaller = (euclidean_distances < true_item_distance).data.cpu().numpy()
            true_item_rank = np.sum(euclidean_distances_smaller) + 1

            ranks.append(true_item_rank)

            user_embedding_output = model.forward(user_embedding_input, item_embedding_input,
                                                timediffs=user_timediffs_tensor, features=feature_tensor,
                                                select='user_update')
            item_embedding_output = model.forward(user_embedding_input, item_embedding_input,
                                                timediffs=item_timediffs_tensor, features=feature_tensor,
                                                select='item_update')

            # SAVE EMBEDDINGS
            item_embeddings[itemid,:] = item_embedding_output.squeeze(0)
            user_embeddings[userid,:] = user_embedding_output.squeeze(0)

            item_embeddings.detach_()
            user_embeddings.detach_()

    return compute_metrics(ranks)