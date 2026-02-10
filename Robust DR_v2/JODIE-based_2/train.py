'''
This code trains the JODIE model for the given dataset. 
The task is: interaction prediction.

How to run: 
$ python jodie.py --network reddit --model jodie --epochs 50

Paper: Predicting Dynamic Embedding Trajectory in Temporal Interaction Networks. S. Kumar, X. Zhang, J. Leskovec. ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), 2019. 
'''

import time
from datetime import datetime
import wandb

from library_data import *
import library_models as lib
from library_models import *
from copy import deepcopy

# Set Seed
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)  # GPU 시드 고정
    torch.cuda.manual_seed_all(seed)  # 다중 GPU 시드 고정
    torch.backends.cudnn.deterministic = True  # 연산을 결정적으로
    torch.backends.cudnn.benchmark = False  # 성능을 희생하더라도 결과 재현 가능하게
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# INITIALIZE PARAMETERS
parser = argparse.ArgumentParser()
parser.add_argument('--network', required=True, help='Name of the network/dataset')
parser.add_argument('--model', default="jodie", help='Model name to save output in file')
parser.add_argument('--gpu', default=-1, type=int, help='ID of the gpu to run on. If set to -1 (default), the GPU with most free memory will be chosen.')
parser.add_argument('--epochs', default=50, type=int, help='Number of epochs to train the model')
parser.add_argument('--embedding_dim', default=128, type=int, help='Number of dimensions of the dynamic embedding')
parser.add_argument('--train_proportion', default=0.8, type=float, help='Fraction of interactions (from the beginning) that are used for training.The next 10% are used for validation and the next 10% for testing')

# Noise-Augmented View CL parameters
parser.add_argument('--tau', default=0.2, type=float, help='Temperature parameter for the contrastive learning')
parser.add_argument('--drop_cl_weight', default=1, type=float, help='Weight for the drop-view contrastive learning loss')
parser.add_argument('--swap_cl_weight', default=1, type=float, help='Weight for the swap-view contrastive learning loss')
parser.add_argument('--drop_rate', default=0.1, type=float, help='Dropout rate for the structural contrastive learning')

# Timediff embedding parameters
parser.add_argument('--timediff_embed_dim', type=int, default=16, help='Dimension of timediff embedding')
parser.add_argument('--timediff_embed_layers', type=int, default=1, help='Number of layers in timediff embedding MLP')
parser.add_argument('--timediff_activation', type=str, default='relu', choices=['relu', 'leaky_relu'], help='Activation function for timediff embedding MLP')
parser.add_argument('--timediff_scale_method', type=str, default='log', choices=['standard', 'log', 'log_minmax'], help='Timediff scaling method: standard (scale), log (log1p), log_minmax (log1p then 0-1 normalize)')
parser.add_argument('--timediff_separate_encoder', action='store_true', help='Use separate encoders for user and item timediff embeddings')

args = parser.parse_args()
print(args)

# Initialize Weights & Biases
encoder_type = "sep_enc" if args.timediff_separate_encoder else "shared_enc"
wandb_run_name = (
    f"Robust_DR_v2__{args.network}__scale={args.timediff_scale_method}"
    f"__layers={args.timediff_embed_layers}__act={args.timediff_activation}"
    f"__enc={encoder_type}__dr{args.drop_rate}"
    f"__dclw{args.drop_cl_weight}__sclw{args.swap_cl_weight}__clt{args.tau}"
)

wandb.init(
    project="Robust_DR_v2",
    name=wandb_run_name,
    config={
        'dataset': args.network,
        'model': args.model,
        'timediff_embed_dim': args.timediff_embed_dim,
        'timediff_embed_layers': args.timediff_embed_layers,
        'timediff_activation': args.timediff_activation,
        'timediff_scale_method': args.timediff_scale_method,
        'timediff_separate_encoder': args.timediff_separate_encoder,
        'drop_rate': args.drop_rate,
        'drop_cl_weight': args.drop_cl_weight,
        'swap_cl_weight': args.swap_cl_weight,
        'tau': args.tau,
    },
    tags=[
        args.network,
        args.model,
    ]
)

# Early stopping parameters
patience_limit = 20
patience_counter = 0
best_val_mrr = float('-inf')

args.datapath = "data/%s.csv" % args.network
if args.train_proportion > 0.8:
    sys.exit('Training sequence proportion cannot be greater than 0.8.')

# SET GPU
if args.gpu == -1:
    args.gpu = select_free_gpu()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

# LOAD DATA
[user2id, user_sequence_id, user_timediffs_sequence, user_previous_itemid_sequence,
 item2id, item_sequence_id, item_timediffs_sequence, 
 timestamp_sequence, feature_sequence, y_true] = load_network(args)
num_interactions = len(user_sequence_id)
num_users = len(user2id) 
num_items = len(item2id) + 1 # one extra item for "none-of-these"
num_features = len(feature_sequence[0])
print("*** Network statistics:\n  %d users\n  %d items\n  %d interactions\n  %d/%d true labels ***\n\n" % (num_users, num_items, num_interactions, sum(y_true), len(y_true)))

# SET TRAINING, VALIDATION, TESTING, and TBATCH BOUNDARIES
train_end_idx = validation_start_idx = int(num_interactions * args.train_proportion) 
test_start_idx = int(num_interactions * (args.train_proportion+0.1))
test_end_idx = int(num_interactions * (args.train_proportion+0.2))

# SET BATCHING TIMESPAN
'''
Timespan is the frequency at which the batches are created and the JODIE model is trained. 
As the data arrives in a temporal order, the interactions within a timespan are added into batches (using the T-batch algorithm). 
The batches are then used to train JODIE. 
Longer timespans mean more interactions are processed and the training time is reduced, however it requires more GPU memory.
Longer timespan leads to less frequent model updates. 
'''
timespan = timestamp_sequence[-1] - timestamp_sequence[0]
tbatch_timespan = timespan / 500 

# INITIALIZE MODEL AND PARAMETERS
model = JODIE(args, num_features, num_users, num_items).cuda()
MSELoss = nn.MSELoss()

# INITIALIZE EMBEDDING
initial_user_embedding = nn.Parameter(F.normalize(torch.rand(args.embedding_dim).cuda(), dim=0)) # the initial user and item embeddings are learned during training as well
initial_item_embedding = nn.Parameter(F.normalize(torch.rand(args.embedding_dim).cuda(), dim=0))
model.initial_user_embedding = initial_user_embedding
model.initial_item_embedding = initial_item_embedding

# Helper function to create one-hot vectors on-the-fly (memory efficient)
def get_one_hot_user(indices, num_users):
    return F.one_hot(indices, num_users).float()

def get_one_hot_item(indices, num_items):
    return F.one_hot(indices, num_items).float()

# Static embeddings will be created only during validation/test
user_embedding_static = None
item_embedding_static = None

# INITIALIZE EMBEDDING for Drop View (original)
user_embeddings_drop_ori = initial_user_embedding.repeat(num_users, 1)
item_embeddings_drop_ori = initial_item_embedding.repeat(num_items, 1)

# INITIALIZE EMBEDDING for Swap View (original)
user_embeddings_swap_ori = initial_user_embedding.repeat(num_users, 1)
item_embeddings_swap_ori = initial_item_embedding.repeat(num_items, 1)

# INITIALIZE EMBEDDING for Drop/Swap Views (augmented)
user_embeddings_drop_view = initial_user_embedding.repeat(num_users, 1)
item_embeddings_drop_view = initial_item_embedding.repeat(num_items, 1)
user_embeddings_swap_view = initial_user_embedding.repeat(num_users, 1)
item_embeddings_swap_view = initial_item_embedding.repeat(num_items, 1)

# INITIALIZE MODEL
learning_rate = 1e-3
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)

# RUN THE JODIE MODEL
'''
THE MODEL IS TRAINED FOR SEVERAL EPOCHS. IN EACH EPOCH, JODIES USES THE TRAINING SET OF INTERACTIONS TO UPDATE ITS PARAMETERS.
'''
print("*** Training the JODIE model for %d epochs ***" % args.epochs)

with trange(args.epochs, ncols = 50) as progress_bar1:
    for ep in progress_bar1:
        progress_bar1.set_description('Epoch %d of %d' % (ep, args.epochs))

        epoch_start_time = time.time()

        model.train()
        optimizer.zero_grad()
        reinitialize_tbatches()
        reinitialize_tbatches_drop_view()
        reinitialize_tbatches_swap_view()
        total_loss = 0
        total_prediction_loss = 0
        total_smoothness_loss_user = 0
        total_smoothness_loss_item = 0
        loss = 0
        total_interaction_count = 0
        total_drop_cl_loss = 0
        total_swap_cl_loss = 0

        # Track nodes that have been updated in each view
        seen_users_drop_view = set()
        seen_items_drop_view = set()
        seen_users_swap_view = set()
        seen_items_swap_view = set()

        tbatch_start_time = None
        tbatch_to_insert = -1
        tbatch_full = False

        # Drop interactions for Drop View (exclude each user's first interaction)

        # # 유저 기준 10% drop
        # for u, idx_list in user_interactions.items():
        #     n = len(idx_list)
        #     k = int(n * args.drop_rate) if n >= 10 else 0
        #     if k > 0:
        #         drop_indices_list.extend(random.sample(idx_list, k))

        # 전체 10% drop
        first_interaction_indices = set()
        seen_users_first = set()
        for j in range(train_end_idx):
            u = int(user_sequence_id[j])
            if u not in seen_users_first:
                seen_users_first.add(u)
                first_interaction_indices.add(j)

        all_training_indices = [idx for idx in range(train_end_idx) if idx not in first_interaction_indices]
        print(f"Total training interactions: {train_end_idx}, First interactions: {len(first_interaction_indices)}, Eligible for drop: {len(all_training_indices)}")
        num_to_drop = int(train_end_idx * args.drop_rate)
        print(f"Dropping {num_to_drop} interactions for Drop View")
        num_to_drop = min(num_to_drop, len(all_training_indices)) # in case num_to_drop exceeds eligible interactions 
        drop_indices_list = random.sample(all_training_indices, num_to_drop)

        drop_indices_drop_view = np.array(drop_indices_list, dtype=int)
        keep_mask_drop_view = np.ones(train_end_idx, dtype=bool)
        keep_mask_drop_view[drop_indices_drop_view] = False

        # New timediff for Drop View (accumulate dropped interactions)
        # If log scaling is used, convert back to original scale before accumulation
        if args.timediff_scale_method == 'log':
            user_timediffs_original = np.expm1(user_timediffs_sequence)  # inverse of log1p
            item_timediffs_original = np.expm1(item_timediffs_sequence)
        else:
            user_timediffs_original = user_timediffs_sequence
            item_timediffs_original = item_timediffs_sequence

        user_timediffs_sequence_drop_view = deepcopy(user_timediffs_original)
        item_timediffs_sequence_drop_view = deepcopy(item_timediffs_original)

        # For each user: accumulate dropped interaction timediffs to next non-dropped interaction
        user_interactions_list = defaultdict(list)
        for j in range(train_end_idx):
            u = int(user_sequence_id[j])
            user_interactions_list[u].append(j)

        for user_id, idx_list in user_interactions_list.items():
            accumulated_timediffs = 0
            for idx in idx_list:
                if not keep_mask_drop_view[idx]:
                    accumulated_timediffs += user_timediffs_original[idx]
                else:
                    user_timediffs_sequence_drop_view[idx] += accumulated_timediffs
                    accumulated_timediffs = 0

        # For each item: accumulate dropped interaction timediffs to next non-dropped interaction
        item_interactions_list = defaultdict(list)
        for j in range(train_end_idx):
            i = int(item_sequence_id[j])
            item_interactions_list[i].append(j)

        for item_id, idx_list in item_interactions_list.items():
            accumulated_timediffs = 0
            for idx in idx_list:
                if not keep_mask_drop_view[idx]:
                    accumulated_timediffs += item_timediffs_original[idx]
                else:
                    item_timediffs_sequence_drop_view[idx] += accumulated_timediffs
                    accumulated_timediffs = 0

        # Apply log scaling to drop view timediffs if needed
        if args.timediff_scale_method == 'log':
            user_timediffs_sequence_drop_view = np.log1p(user_timediffs_sequence_drop_view)
            item_timediffs_sequence_drop_view = np.log1p(item_timediffs_sequence_drop_view)

        # Build Swap View sequences (swap dropped interactions to a random past item)
        item_sequence_id_swap_view = deepcopy(item_sequence_id)
        user_history_items = defaultdict(list)
        for j in range(train_end_idx):
            userid = int(user_sequence_id[j])
            if j in drop_indices_list:
                if len(user_history_items[userid]) > 0: # if user has history
                    item_sequence_id_swap_view[j] = random.choice(user_history_items[userid])
                else: # if no history, keep the same item
                    item_sequence_id_swap_view[j] = item_sequence_id[j]
            user_history_items[userid].append(item_sequence_id[j])

        item_timediffs_sequence_swap_view = np.zeros(train_end_idx, dtype=np.float32)
        last_item_timestamp_swap = defaultdict(float)  # Use defaultdict with default 0, same as library_data.py
        for j in range(train_end_idx):
            swap_item = int(item_sequence_id_swap_view[j])
            timestamp = timestamp_sequence[j]
            # First appearance: timestamp - 0 = timestamp (not 0!)
            item_timediffs_sequence_swap_view[j] = timestamp - last_item_timestamp_swap[swap_item]
            last_item_timestamp_swap[swap_item] = timestamp

        # Apply log scaling to swap view item timediffs if needed (same as original data loading)
        if args.timediff_scale_method == 'log':
            item_timediffs_sequence_swap_view = np.log1p(item_timediffs_sequence_swap_view)

        # TRAIN TILL THE END OF TRAINING INTERACTION IDX
        for j in trange(train_end_idx, ncols = 50):
            # READ INTERACTION J
            userid = user_sequence_id[j]
            itemid = item_sequence_id[j]
            feature = feature_sequence[j]
            user_timediff = user_timediffs_sequence[j]
            item_timediff = item_timediffs_sequence[j]
            
            # CREATE T-BATCHES: ADD INTERACTION J TO THE CORRECT T-BATCH
            tbatch_to_insert = max(lib.tbatchid_user[userid], lib.tbatchid_item[itemid]) + 1
            lib.tbatchid_user[userid] = tbatch_to_insert
            lib.tbatchid_item[itemid] = tbatch_to_insert

            lib.current_tbatches_user[tbatch_to_insert].append(userid)
            lib.current_tbatches_item[tbatch_to_insert].append(itemid)
            lib.current_tbatches_feature[tbatch_to_insert].append(feature)
            lib.current_tbatches_interactionids[tbatch_to_insert].append(j)
            lib.current_tbatches_user_timediffs[tbatch_to_insert].append(user_timediff)
            lib.current_tbatches_item_timediffs[tbatch_to_insert].append(item_timediff)
            lib.current_tbatches_previous_item[tbatch_to_insert].append(user_previous_itemid_sequence[j])

            # Add interaction to Drop View if not dropped
            if keep_mask_drop_view[j]:
                # Read interaction
                user_timediff_drop_view = user_timediffs_sequence_drop_view[j]
                item_timediff_drop_view = item_timediffs_sequence_drop_view[j]

                lib.current_tbatches_user_drop_view[tbatch_to_insert].append(userid)
                lib.current_tbatches_item_drop_view[tbatch_to_insert].append(itemid)
                lib.current_tbatches_feature_drop_view[tbatch_to_insert].append(feature)
                lib.current_tbatches_interactionids_drop_view[tbatch_to_insert].append(j)
                lib.current_tbatches_user_timediffs_drop_view[tbatch_to_insert].append(user_timediff_drop_view)
                lib.current_tbatches_item_timediffs_drop_view[tbatch_to_insert].append(item_timediff_drop_view)

            # Add interaction to Swap View (always, but swap item if dropped)
            swap_itemid = item_sequence_id_swap_view[j]
            item_timediff_swap_view = item_timediffs_sequence_swap_view[j]

            lib.current_tbatches_user_swap_view[tbatch_to_insert].append(userid)
            lib.current_tbatches_item_swap_view[tbatch_to_insert].append(swap_itemid)
            lib.current_tbatches_feature_swap_view[tbatch_to_insert].append(feature)
            lib.current_tbatches_interactionids_swap_view[tbatch_to_insert].append(j)
            lib.current_tbatches_user_timediffs_swap_view[tbatch_to_insert].append(user_timediff)
            lib.current_tbatches_item_timediffs_swap_view[tbatch_to_insert].append(item_timediff_swap_view)

            timestamp = timestamp_sequence[j]
            if tbatch_start_time is None:
                tbatch_start_time = timestamp

            # AFTER ALL INTERACTIONS IN THE TIMESPAN ARE CONVERTED TO T-BATCHES, FORWARD PASS TO CREATE EMBEDDING TRAJECTORIES AND CALCULATE PREDICTION LOSS
            if (timestamp - tbatch_start_time > tbatch_timespan) or (j == train_end_idx - 1): # if the next interaction is outside the timespan, or if we are at the last interaction
                tbatch_start_time = timestamp # RESET START TIME FOR THE NEXT TBATCHES

                # ITERATE OVER ALL T-BATCHES
                for i in range(len(lib.current_tbatches_user)):
                    total_interaction_count += len(lib.current_tbatches_interactionids[i])

                    # LOAD THE CURRENT TBATCH
                    tbatch_userids = torch.LongTensor(lib.current_tbatches_user[i]).cuda() # Recall "lib.current_tbatches_user[i]" has unique elements
                    tbatch_itemids = torch.LongTensor(lib.current_tbatches_item[i]).cuda() # Recall "lib.current_tbatches_item[i]" has unique elements
                    tbatch_interactionids = torch.LongTensor(lib.current_tbatches_interactionids[i]).cuda()
                    feature_tensor = Variable(torch.Tensor(lib.current_tbatches_feature[i]).cuda()) # Recall "lib.current_tbatches_feature[i]" is list of list, so "feature_tensor" is a 2-d tensor
                    user_timediffs_tensor = Variable(torch.Tensor(lib.current_tbatches_user_timediffs[i]).cuda()).unsqueeze(1)
                    item_timediffs_tensor = Variable(torch.Tensor(lib.current_tbatches_item_timediffs[i]).cuda()).unsqueeze(1)
                    tbatch_itemids_previous = torch.LongTensor(lib.current_tbatches_previous_item[i]).cuda()
                    # On-the-fly fused embeddings for prediction (pre-update)
                    item_embedding_previous_fused = model.fuse_embeddings(
                        item_embeddings_drop_ori[tbatch_itemids_previous,:],
                        item_embeddings_swap_ori[tbatch_itemids_previous,:],
                        model.item_gate_fusion
                    )
                    user_embedding_input_fused = model.fuse_embeddings(
                        user_embeddings_drop_ori[tbatch_userids,:],
                        user_embeddings_swap_ori[tbatch_userids,:],
                        model.user_gate_fusion
                    )
                    
                    # Generate on-the-fly one-hot vectors (memory efficient during training)
                    user_static_onehot = get_one_hot_user(tbatch_userids, num_users)
                    item_static_onehot_prev = get_one_hot_item(tbatch_itemids_previous, num_items)

                    # Load current t-batch for Drop View
                    if len(lib.current_tbatches_user_drop_view[i]) > 0:
                        tbatch_userids_drop_view = torch.LongTensor(lib.current_tbatches_user_drop_view[i]).cuda() # Recall "lib.current_tbatches_user[i]" has unique elements
                        tbatch_itemids_drop_view = torch.LongTensor(lib.current_tbatches_item_drop_view[i]).cuda() # Recall "lib.current_tbatches_item[i]" has unique elements
                        tbatch_interactionids_drop_view = torch.LongTensor(lib.current_tbatches_interactionids_drop_view[i]).cuda()
                        feature_tensor_drop_view = Variable(torch.Tensor(lib.current_tbatches_feature_drop_view[i]).cuda()) # Recall "lib.current_tbatches_feature[i]" is list of list, so "feature_tensor" is a 2-d tensor
                        user_timediffs_tensor_drop_view = Variable(torch.Tensor(lib.current_tbatches_user_timediffs_drop_view[i]).cuda()).unsqueeze(1)
                        item_timediffs_tensor_drop_view = Variable(torch.Tensor(lib.current_tbatches_item_timediffs_drop_view[i]).cuda()).unsqueeze(1)

                    # Load current t-batch for Swap View
                    if len(lib.current_tbatches_user_swap_view[i]) > 0:
                        tbatch_userids_swap_view = torch.LongTensor(lib.current_tbatches_user_swap_view[i]).cuda() # Recall "lib.current_tbatches_user[i]" has unique elements
                        tbatch_itemids_swap_view = torch.LongTensor(lib.current_tbatches_item_swap_view[i]).cuda() # Recall "lib.current_tbatches_item[i]" has unique elements
                        tbatch_interactionids_swap_view = torch.LongTensor(lib.current_tbatches_interactionids_swap_view[i]).cuda()
                        feature_tensor_swap_view = Variable(torch.Tensor(lib.current_tbatches_feature_swap_view[i]).cuda()) # Recall "lib.current_tbatches_feature[i]" is list of list, so "feature_tensor" is a 2-d tensor
                        user_timediffs_tensor_swap_view = Variable(torch.Tensor(lib.current_tbatches_user_timediffs_swap_view[i]).cuda()).unsqueeze(1)
                        item_timediffs_tensor_swap_view = Variable(torch.Tensor(lib.current_tbatches_item_timediffs_swap_view[i]).cuda()).unsqueeze(1)
                    

                    # PROJECT USER EMBEDDING TO CURRENT TIME (using fused embedding)
                    user_projected_embedding = model.forward(user_embedding_input_fused, item_embedding_previous_fused, timediffs=user_timediffs_tensor, features=feature_tensor, select='project')
                    user_item_embedding = torch.cat([user_projected_embedding, item_embedding_previous_fused, item_static_onehot_prev, user_static_onehot], dim=1)

                    # PREDICT NEXT ITEM EMBEDDING                            
                    predicted_item_embedding = model.predict_item_embedding(user_item_embedding)

                    # CALCULATE PREDICTION LOSS (using fused embedding)
                    item_embedding_input_fused = model.fuse_embeddings(
                        item_embeddings_drop_ori[tbatch_itemids,:],
                        item_embeddings_swap_ori[tbatch_itemids,:],
                        model.item_gate_fusion
                    )
                    item_static_onehot = get_one_hot_item(tbatch_itemids, num_items)
                    prediction_loss = MSELoss(predicted_item_embedding, torch.cat([item_embedding_input_fused, item_static_onehot], dim=1).detach())
                    loss += prediction_loss
                    total_prediction_loss += prediction_loss.item()

                    # # UPDATE DYNAMIC EMBEDDINGS AFTER INTERACTION
                    # user_embedding_output = model.forward(user_embedding_input, item_embedding_input, timediffs=user_timediffs_tensor, features=feature_tensor, select='user_update')
                    # item_embedding_output = model.forward(user_embedding_input, item_embedding_input, timediffs=item_timediffs_tensor, features=feature_tensor, select='item_update')

                    # Update drop_ori embeddings for users and items in current tbatch
                    user_embedding_input_drop_ori = user_embeddings_drop_ori[tbatch_userids,:]
                    item_embedding_input_drop_ori = item_embeddings_drop_ori[tbatch_itemids,:]
                    user_embedding_output_drop_ori = model.forward(
                        user_embedding_input_drop_ori,
                        item_embedding_input_drop_ori,
                        timediffs=user_timediffs_tensor,
                        features=feature_tensor,
                        select='user_update'
                    )
                    item_embedding_output_drop_ori = model.forward(
                        user_embedding_input_drop_ori,
                        item_embedding_input_drop_ori,
                        timediffs=item_timediffs_tensor,
                        features=feature_tensor,
                        select='item_update'
                    )

                    # Update swap_ori embeddings for users and items in current tbatch
                    user_embedding_input_swap_ori = user_embeddings_swap_ori[tbatch_userids,:]
                    item_embedding_input_swap_ori = item_embeddings_swap_ori[tbatch_itemids,:]
                    user_embedding_output_swap_ori = model.forward(
                        user_embedding_input_swap_ori,
                        item_embedding_input_swap_ori,
                        timediffs=user_timediffs_tensor,
                        features=feature_tensor,
                        select='user_update'
                    )
                    item_embedding_output_swap_ori = model.forward(
                        user_embedding_input_swap_ori,
                        item_embedding_input_swap_ori,
                        timediffs=item_timediffs_tensor,
                        features=feature_tensor,
                        select='item_update'
                    )

                    # Update embeddings
                    # item_embeddings[tbatch_itemids,:] = item_embedding_output
                    # user_embeddings[tbatch_userids,:] = user_embedding_output
                    
                    item_embeddings_drop_ori[tbatch_itemids,:] = item_embedding_output_drop_ori
                    user_embeddings_drop_ori[tbatch_userids,:] = user_embedding_output_drop_ori
                    
                    item_embeddings_swap_ori[tbatch_itemids,:] = item_embedding_output_swap_ori
                    user_embeddings_swap_ori[tbatch_userids,:] = user_embedding_output_swap_ori

                    # Update dynamic embeddings for Drop View
                    if len(lib.current_tbatches_user_drop_view[i]) > 0:
                        user_embedding_input_drop_view = user_embeddings_drop_view[tbatch_userids_drop_view, :].cuda()
                        item_embedding_input_drop_view = item_embeddings_drop_view[tbatch_itemids_drop_view, :].cuda()

                        user_embedding_output_drop_view = model.forward(user_embedding_input_drop_view, item_embedding_input_drop_view, timediffs=user_timediffs_tensor_drop_view, features=feature_tensor_drop_view, select='user_update')
                        item_embedding_output_drop_view = model.forward(user_embedding_input_drop_view, item_embedding_input_drop_view, timediffs=item_timediffs_tensor_drop_view, features=feature_tensor_drop_view, select='item_update')

                        item_embeddings_drop_view[tbatch_itemids_drop_view, :] = item_embedding_output_drop_view
                        user_embeddings_drop_view[tbatch_userids_drop_view, :] = user_embedding_output_drop_view

                        # Track nodes that have been updated in Drop View
                        seen_users_drop_view.update(tbatch_userids_drop_view.tolist())
                        seen_items_drop_view.update(tbatch_itemids_drop_view.tolist())

                    # Update dynamic embeddings for Swap View
                    if len(lib.current_tbatches_user_swap_view[i]) > 0:
                        user_embedding_input_swap_view = user_embeddings_swap_view[tbatch_userids_swap_view, :].cuda()
                        item_embedding_input_swap_view = item_embeddings_swap_view[tbatch_itemids_swap_view, :].cuda()

                        user_embedding_output_swap_view = model.forward(user_embedding_input_swap_view, item_embedding_input_swap_view, timediffs=user_timediffs_tensor_swap_view, features=feature_tensor_swap_view, select='user_update')
                        item_embedding_output_swap_view = model.forward(user_embedding_input_swap_view, item_embedding_input_swap_view, timediffs=item_timediffs_tensor_swap_view, features=feature_tensor_swap_view, select='item_update')

                        item_embeddings_swap_view[tbatch_itemids_swap_view, :] = item_embedding_output_swap_view
                        user_embeddings_swap_view[tbatch_userids_swap_view, :] = user_embedding_output_swap_view

                        # Track nodes that have been updated in Swap View
                        seen_users_swap_view.update(tbatch_userids_swap_view.tolist())
                        seen_items_swap_view.update(tbatch_itemids_swap_view.tolist())

                    # Drop View CL loss
                    user_valid_anchor_mask_drop_view = torch.tensor(
                        [uid.item() in seen_users_drop_view for uid in tbatch_userids],
                        dtype=torch.bool
                    ).cuda()
                    item_valid_anchor_mask_drop_view = torch.tensor(
                        [iid.item() in seen_items_drop_view for iid in tbatch_itemids],
                        dtype=torch.bool
                    ).cuda()

                    user_valid_anchor_indices_drop_view = tbatch_userids[user_valid_anchor_mask_drop_view]
                    item_valid_anchor_indices_drop_view = tbatch_itemids[item_valid_anchor_mask_drop_view]

                    user_negative_indices_drop_view = list(seen_users_drop_view)
                    item_negative_indices_drop_view = list(seen_items_drop_view)

                    if len(user_negative_indices_drop_view) > 100:
                        user_negative_indices_drop_view = random.sample(user_negative_indices_drop_view, 100)
                    if len(item_negative_indices_drop_view) > 100:
                        item_negative_indices_drop_view = random.sample(item_negative_indices_drop_view, 100)

                    user_negative_indices_drop_view = torch.LongTensor(user_negative_indices_drop_view).cuda() if len(user_negative_indices_drop_view) > 0 else torch.LongTensor([]).cuda()
                    item_negative_indices_drop_view = torch.LongTensor(item_negative_indices_drop_view).cuda() if len(item_negative_indices_drop_view) > 0 else torch.LongTensor([]).cuda()

                    drop_cl_loss_user = torch.tensor(0.0).cuda()
                    drop_cl_loss_item = torch.tensor(0.0).cuda()

                    if len(user_valid_anchor_indices_drop_view) > 0 and len(user_negative_indices_drop_view) > 1:
                        drop_cl_loss_user = model.compute_cl_loss(
                            anchor_embeddings = user_embeddings_drop_ori[user_valid_anchor_indices_drop_view, :],
                            positive_embeddings = user_embeddings_drop_view[user_valid_anchor_indices_drop_view, :],
                            all_embeddings = user_embeddings_drop_view.clone(),
                            anchor_indices = user_valid_anchor_indices_drop_view,
                            negative_indices = user_negative_indices_drop_view,
                            temperature = args.tau
                        )

                    if len(item_valid_anchor_indices_drop_view) > 0 and len(item_negative_indices_drop_view) > 1:
                        drop_cl_loss_item = model.compute_cl_loss(
                            anchor_embeddings = item_embeddings_drop_ori[item_valid_anchor_indices_drop_view, :],
                            positive_embeddings = item_embeddings_drop_view[item_valid_anchor_indices_drop_view, :],
                            all_embeddings = item_embeddings_drop_view.clone(),
                            anchor_indices = item_valid_anchor_indices_drop_view,
                            negative_indices = item_negative_indices_drop_view,
                            temperature = args.tau
                        )

                    drop_cl_loss = (args.drop_cl_weight) * (drop_cl_loss_user + drop_cl_loss_item)
                    loss += drop_cl_loss
                    total_drop_cl_loss += drop_cl_loss.item()

                    # Swap View CL loss
                    user_valid_anchor_mask_swap_view = torch.tensor(
                        [uid.item() in seen_users_swap_view for uid in tbatch_userids],
                        dtype=torch.bool
                    ).cuda()
                    item_valid_anchor_mask_swap_view = torch.tensor(
                        [iid.item() in seen_items_swap_view for iid in tbatch_itemids],
                        dtype=torch.bool
                    ).cuda()

                    user_valid_anchor_indices_swap_view = tbatch_userids[user_valid_anchor_mask_swap_view]
                    item_valid_anchor_indices_swap_view = tbatch_itemids[item_valid_anchor_mask_swap_view]

                    user_negative_indices_swap_view = list(seen_users_swap_view)
                    item_negative_indices_swap_view = list(seen_items_swap_view)

                    if len(user_negative_indices_swap_view) > 100:
                        user_negative_indices_swap_view = random.sample(user_negative_indices_swap_view, 100)
                    if len(item_negative_indices_swap_view) > 100:
                        item_negative_indices_swap_view = random.sample(item_negative_indices_swap_view, 100)

                    user_negative_indices_swap_view = torch.LongTensor(user_negative_indices_swap_view).cuda() if len(user_negative_indices_swap_view) > 0 else torch.LongTensor([]).cuda()
                    item_negative_indices_swap_view = torch.LongTensor(item_negative_indices_swap_view).cuda() if len(item_negative_indices_swap_view) > 0 else torch.LongTensor([]).cuda()

                    swap_cl_loss_user = torch.tensor(0.0).cuda()
                    swap_cl_loss_item = torch.tensor(0.0).cuda()

                    if len(user_valid_anchor_indices_swap_view) > 0 and len(user_negative_indices_swap_view) > 1:
                        swap_cl_loss_user = model.compute_cl_loss(
                            anchor_embeddings = user_embeddings_swap_ori[user_valid_anchor_indices_swap_view, :],
                            positive_embeddings = user_embeddings_swap_view[user_valid_anchor_indices_swap_view, :],
                            all_embeddings = user_embeddings_swap_view.clone(),
                            anchor_indices = user_valid_anchor_indices_swap_view,
                            negative_indices = user_negative_indices_swap_view,
                            temperature = args.tau
                        )

                    if len(item_valid_anchor_indices_swap_view) > 0 and len(item_negative_indices_swap_view) > 1:
                        swap_cl_loss_item = model.compute_cl_loss(
                            anchor_embeddings = item_embeddings_swap_ori[item_valid_anchor_indices_swap_view, :],
                            positive_embeddings = item_embeddings_swap_view[item_valid_anchor_indices_swap_view, :],
                            all_embeddings = item_embeddings_swap_view.clone(),
                            anchor_indices = item_valid_anchor_indices_swap_view,
                            negative_indices = item_negative_indices_swap_view,
                            temperature = args.tau
                        )

                    swap_cl_loss = (args.swap_cl_weight) * (swap_cl_loss_user + swap_cl_loss_item)
                    loss += swap_cl_loss
                    total_swap_cl_loss += swap_cl_loss.item()

                    # CALCULATE LOSS TO MAINTAIN TEMPORAL SMOOTHNESS (for drop_ori and swap_ori)
                    smoothness_loss_i_drop = MSELoss(item_embedding_output_drop_ori, item_embedding_input_drop_ori.detach())
                    smoothness_loss_u_drop = MSELoss(user_embedding_output_drop_ori, user_embedding_input_drop_ori.detach())
                    
                    smoothness_loss_i_swap = MSELoss(item_embedding_output_swap_ori, item_embedding_input_swap_ori.detach())
                    smoothness_loss_u_swap = MSELoss(user_embedding_output_swap_ori, user_embedding_input_swap_ori.detach())
                    
                    loss += smoothness_loss_i_drop + smoothness_loss_u_drop + smoothness_loss_i_swap + smoothness_loss_u_swap
                    total_smoothness_loss_item += (smoothness_loss_i_drop + smoothness_loss_i_swap).item()
                    total_smoothness_loss_user += (smoothness_loss_u_drop + smoothness_loss_u_swap).item()

                # BACKPROPAGATE ERROR AFTER END OF T-BATCH
                total_loss += loss.item()
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                # RESET LOSS FOR NEXT T-BATCH
                loss = 0
                item_embeddings_drop_ori.detach_()
                user_embeddings_drop_ori.detach_()
                item_embeddings_swap_ori.detach_()
                user_embeddings_swap_ori.detach_()
                item_embeddings_drop_view.detach_()
                user_embeddings_drop_view.detach_()
                item_embeddings_swap_view.detach_()
                user_embeddings_swap_view.detach_()
                
                # REINITIALIZE
                reinitialize_tbatches()
                reinitialize_tbatches_drop_view()
                reinitialize_tbatches_swap_view()
                tbatch_to_insert = -1

        print("Last epoch took {} minutes".format((time.time()-epoch_start_time)/60))
        # END OF ONE EPOCH
        print(f"\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - Epoch {ep+1} finished.")
        print("Loss breakdown:")
        print(f"  - Total Loss: {total_loss:.4f}")
        print(f"  - Prediction MSE Loss: {total_prediction_loss:.4f} ({(total_prediction_loss/total_loss)*100:.2f}%)")
        print(f"  - User Smoothness Loss: {total_smoothness_loss_user:.4f} ({(total_smoothness_loss_user/total_loss)*100:.2f}%)")
        print(f"  - Item Smoothness Loss: {total_smoothness_loss_item:.4f} ({(total_smoothness_loss_item/total_loss)*100:.2f}%)")
        print(f"  - Drop View CL Loss: {total_drop_cl_loss:.4f} ({(total_drop_cl_loss/total_loss)*100:.2f}%)")
        print(f"  - Swap View CL Loss: {total_swap_cl_loss:.4f} ({(total_swap_cl_loss/total_loss)*100:.2f}%)")

        # Refresh fused embeddings before validation
        user_embeddings_fused = model.fuse_embeddings(
            user_embeddings_drop_ori,
            user_embeddings_swap_ori,
            model.user_gate_fusion
        )
        item_embeddings_fused = model.fuse_embeddings(
            item_embeddings_drop_ori,
            item_embeddings_swap_ori,
            model.item_gate_fusion
        )

        # Create static embeddings for validation (temporary)
        print("\n***** Creating static embeddings for validation *****")
        user_embedding_static = Variable(torch.eye(num_users).cuda())
        item_embedding_static = Variable(torch.eye(num_items).cuda())

        # Validation
        print("***** Evaluating the model on the validation set (no t-batching) *****")
        val_mrr = eval_model(args, model, user_embeddings_fused, item_embeddings_fused, user_embedding_static, item_embedding_static,
                             validation_start_idx, test_start_idx,

                             num_users, num_items, user_sequence_id, item_sequence_id, feature_sequence,
                             user_timediffs_sequence, item_timediffs_sequence, timestamp_sequence, user_previous_itemid_sequence)[0]
        print("Validation MRR of %d epoch: %f" % (ep, val_mrr))
        
        # Free static embeddings memory immediately after validation
        del user_embedding_static
        del item_embedding_static
        torch.cuda.empty_cache()
        print("***** Static embeddings freed from GPU memory *****")

        # early stop
        improved = val_mrr > best_val_mrr
        if improved:
            best_val_mrr = val_mrr
            patience_counter = 0
            print(f"  ↳ New best! epoch={ep}, MRR={best_val_mrr:.6f}")
            # SAVE CURRENT MODEL TO DISK TO BE USED IN EVALUATION.
            save_model(model, optimizer, args, 'best', user_embeddings_fused, item_embeddings_fused, train_end_idx, None, None)
        
        else:
            patience_counter += 1
            print(f"  ↳ No improvement. Patience counter: {patience_counter}/{patience_limit}")
            if patience_counter >= patience_limit:
                print("\n***** Early stopping triggered.*****\n")
                break
        
        # Free fused embeddings after saving/validation
        del user_embeddings_fused
        del item_embeddings_fused
        torch.cuda.empty_cache()
        
        # RE-INITIALIZE USER AND ITEM EMBEDDINGS FOR NEXT EPOCH
        user_embeddings_drop_ori = initial_user_embedding.repeat(num_users, 1)
        item_embeddings_drop_ori = initial_item_embedding.repeat(num_items, 1)
        user_embeddings_swap_ori = initial_user_embedding.repeat(num_users, 1)
        item_embeddings_swap_ori = initial_item_embedding.repeat(num_items, 1)
        user_embeddings_drop_view = initial_user_embedding.repeat(num_users, 1)
        item_embeddings_drop_view = initial_item_embedding.repeat(num_items, 1)
        user_embeddings_swap_view = initial_user_embedding.repeat(num_users, 1)
        item_embeddings_swap_view = initial_item_embedding.repeat(num_items, 1)

        # Log to W&B
        wandb.log({
            'epoch': ep,
            'total_loss': total_loss,
            'prediction_loss': total_prediction_loss,
            'user_smoothness_loss': total_smoothness_loss_user,
            'item_smoothness_loss': total_smoothness_loss_item,
            'drop_cl_loss': total_drop_cl_loss,
            'swap_cl_loss': total_swap_cl_loss,
            'val_mrr': val_mrr,
        })

# END OF ALL EPOCHS. SAVE FINAL MODEL DISK TO BE USED IN EVALUATION.
print("\n\n*** Training complete. ***\n\n")
wandb.finish()
