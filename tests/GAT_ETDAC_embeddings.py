#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch_geometric.nn import GATConv
from torch_geometric.nn import GATv2Conv


# In[2]:


import numpy as np


# #### Technical functions

# In[3]:


import h5py
import numpy as np
import pandas as pd


# In[4]:


def load_nodesnedges_h5py(h5file, hash_mol):
    """
    Load data from one molecule (group) from a h5py
    file (h5file) using the specific hash (hash_mol).
    """
    # Load a specific molecule using the hash
    id_mol = f"sample_{hash_mol}"
    with h5py.File(h5file, 'r') as f:
        # Load global parameters
        global_params = dict(f.attrs)
        print("Global params:", global_params)

        # Access a specific sample using the hash
        sample = f[id_mol]
        # load arrays
        return [
            sample.attrs["name"],
            sample["Node_features"][:],
            sample["Edge_list"][:],
            sample["Edge_features"][:]
        ]


# In[5]:


def loadseveral_nodesnedges_h5py(h5file):
    """
    Load data from several molecules (groups) from a h5py
    file (h5file).
    Do not use this function for hundreds/thousands of 
    molecules.
    """
    data = {}
    with h5py.File(h5file, 'r') as mol:
        for group_name in mol.keys(): # iteration through groups (molecules)
            group = mol[group_name]
            data[group_name] = {
                "features" : {
                    "Node_features": group["Node_features"][:], # Shape (#atoms, 14)
                    "Edge_list": group["Edge_list"][:], # Shape (2, atoms*(atoms-1))
                    "Edge_features": group["Edge_features"][:], # Shape (atoms*(atoms-1), 8)
                },
                "metadata": dict(group.attrs), # Name, hash
            }
    return data


# In[6]:


def load_conditions(conditions_file):
    """
    Load conditions, those are pre-defined by the user
    in an external file and return a dictionary having this
    information.
    """
    parameters= {}
    with open(conditions_file, 'r', encoding="utf-8") as params:
        for param in params:
            param = param.strip()
            parameters[param.split(':')[0].strip()] = eval(param.split(':')[1].strip())
    return parameters


# In[7]:


def save_embeddings(mol_embeddings, list_dicts, gat_params, data_set_name="data_etdac_embeddings_spi.h5"):
    """
    Saves the GAT embeddings obtained using GatConv2 model witht the ETDAC matrix calculation
    Args:
    mol_embeddings (np.array): array of real values that represent the 
     embeddings from the GAT convolution.
    list_dicts (list): each element of the list is a dictionary having
     keys: 'hash' and 'name' and its corresponding values.
    The order of mol_embeddings and list_dicts should be the SAME cause
     is that default sorted used to save information in the .h5 file.
    gat_params (dict): global parameters considered important for the
     data file generated.
    data_set_name (str): the name of the new file, by default is
     "data_etdac_embeddings_spi.h5"
    """
    
    with h5py.File(data_set_name, 'w') as f:
        # Save the global parameters as attributes once for the file
        for key, value in gat_params.items():
            f.attrs[key] = value

        # Assuming both are in the same order
        for embeddings, dict in zip(mol_embeddings, list_dicts):

            # Create a group for the sample molecule
            mol_group = f.create_group(f"sample_{dict['hash']}")
            
            # Save arrays (with compression to reduce file size)
            mol_group.create_dataset("mol_embeddings", data=embeddings, compression="gzip")
            
            # Save individual attributes
            mol_group.attrs["name"] = dict['name']
            mol_group.attrs["hash"] = dict['hash']    


# ###### Load data

# In[8]:


#### Load H5PY file
h5file = 'data_etdac_features_spi.h5'


# In[9]:


# Load information from H5PY in a dictionary
raw_full_data = loadseveral_nodesnedges_h5py(h5file)
#raw_full_data['sample_f43']


# In[10]:


# Load and save all molecule node features in a single list
test_nodesfeat = [raw_data['features']['Node_features'] for raw_data in raw_full_data.values()]


# In[11]:


# Load and save all molecule edge list in a single list
# to correct in the previous code: all info is repeated, loading only one of them is enough
#test50_edgelist = [raw_data['features']['Edge_list'] for raw_data in raw_full_data.values()]
edgelist = raw_full_data['sample_f000']['features']['Edge_list']


# In[12]:


# Load and save all molecule feature edge in a single list
test_edgefeat = [raw_data['features']['Edge_features'] for raw_data in raw_full_data.values()]


# ##### Modification on data
# ###### Prepare input data

# In[13]:


# Highlight flagged nodes (cross-feature flag) multupliting by 10
#node_feats_test = [np.c_[nodefeat[:, :-1], nodefeat[:, -1:] * 1] for nodefeat in test_nodesfeat]
node_feats = [nodefeat for nodefeat in test_nodesfeat]


# In[14]:


# Highlight flagged edges (cross-feature flag) multupliting by 20 the second last column and by 15 the last one
#edge_feats_test = [np.c_[edge[:, :-2], edge[:, -2:-1] * 10, edge[:, -1:] * 2] for edge in test_edgefeat]
edge_feats = [edgefeat for edgefeat in test_edgefeat]


# In[15]:


# Use Pytorch to transform data into tensors
from torch_geometric.data import Data


# In[16]:


# Diagnosis of the node features
#total of data points in node_feats
total = node_feats[0].shape[0] * node_feats[0].shape[1] * len(node_feats)
print(f"Total number of points: {total}, 100%")
#one-value points in node_feats
val_tmp = np.sum(np.array([np.where(node_feat == 1)[0].shape[0] for node_feat in node_feats]))
print(f"Number of one-value points: {val_tmp}, {(100*val_tmp)/total:.2f}%")
#zero-value points in node_feats
val_tmp = np.sum(np.array([np.where(node_feat == 0)[0].shape[0] for node_feat in node_feats]))
print(f"Number of zero-value points: {val_tmp}, {(100*val_tmp)/total:.2f}%")


# In[17]:


# Diagnosis of the edge features
#total of data points in edge_feats
total = edge_feats[0].shape[0] * edge_feats[0].shape[1] * len(edge_feats)
print(f"Total number of points: {total}, 100%")
#one-value points in edge_feats
val_tmp = np.sum(np.array([np.where(edge_feat == 1)[0].shape[0] for edge_feat in edge_feats]))
print(f"Number of one-value points: {val_tmp}, {(100*val_tmp)/total:.2f}%")
#zero-value points in edge_feats
val_tmp = np.sum(np.array([np.where(edge_feat == 0)[0].shape[0] for edge_feat in edge_feats]))
print(f"Number of zero-value points: {val_tmp}, {(100*val_tmp)/total:.2f}%")
#three-value points in edge_feats
val_tmp = np.sum(np.array([np.where(edge_feat[:, -2:-1] == 1)[0].shape[0] for edge_feat in edge_feats]))
print(f"Number of cross-feature flag points part 1: {val_tmp}, {(100*val_tmp)/total:.5f}%")
#ten-value points in edge_feats
val_tmp = np.sum(np.array([np.where(edge_feat[:, -1:] == 1)[0].shape[0] for edge_feat in edge_feats]))
print(f"Number of cross-feature flag points part 2: {val_tmp}, {(100*val_tmp)/total:.5f}%")
#non-integer-value points in edge_feats
val_tmp = np.sum(np.array([np.where(
    (edge_feat != 1) & (edge_feat != 0) & (edge_feat != 10) & (edge_feat != 2)
)[0].shape[0] for edge_feat in edge_feats]))
print(f"Number of real-value points: {val_tmp}, {(100*val_tmp)/total:.2f}%")


# #### GAT model

# In[18]:


def set_seed(seed):
    """
    Receive an integer to set the seed for randomness before
    GAT procedure
    """
    torch.manual_seed(seed)  
    np.random.seed(seed)  
    if torch.cuda.is_available():  
        torch.cuda.manual_seed_all(seed)
    # Minor numerical differences in softmax accumulate across batches
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# In[19]:


# Create PyG Data object for more "molecules"
number_of_mol = len(node_feats) # total of group data
g = torch.Generator()
g.manual_seed(42)
pyg_data_list = [
    Data(
        x=torch.tensor(node_feats[i], dtype=torch.float32),
        edge_index=torch.tensor(edgelist, dtype=torch.long),
        edge_attr=torch.tensor(edge_feats[i], dtype=torch.float32),
        generator=g # to preserve reproducibility
    )
    for i in range(number_of_mol)  # For 100 molecules
]


# In[20]:


print("Number of edges:", pyg_data_list[0].edge_index.shape[1])  # Should be 810
print("Edge features shape:", pyg_data_list[0].edge_attr.shape)  # Must be [810, 6]
assert pyg_data_list[0].edge_index.shape[1] == pyg_data_list[0].edge_attr.shape[0]


# In[21]:


from torch_geometric.nn import LayerNorm  # PyG's built-in (for graph data)
import torch.nn as nn


# In[22]:

class MyGAT(torch.nn.Module):  
    def __init__(self):  
        super().__init__()
        #self.norm = LayerNorm(in_channels=9)  # Match node feature dim
        self.conv = GATv2Conv(
            in_channels=9,         # Matches node feature dim (9)
            out_channels=8,        # Embedding dimension
            heads=4,                # MULTI-HEAD ATTENTION CRITICAL for diverse representations
            edge_dim=6,             # Matches edge_attr dim (6)
            concat=True,            # Combines multi-head outputs (preserves all dimensions; required for sparse feature retention)
            add_self_loops=False,    # Disable if edges are already undirected. Edges are directed but the
             # architecture of the edge_list and adge values are fully connected (undirected)
            bias=True,  # Disable to prevent drowning sparse signals
            #negative_slope=0.5  # Less aggressive than default LeakyReLU (avoids over-squashing near-zero edges)
            negative_slope=0.05,    # to make attention more sensitive to small values.
            flow='target_to_source',  # Better handles directed edges
            dropout=0.2,             # (temporarily) to prevent masking rare flags
            share_weights=False  # Helps with directed edges
        )  # GATv2Conv for dynamic attention, less prone to softmax suppression
        
        # Learnable edge feature scalers
        # Initial scaling factors
        #self.edge_scalers = torch.nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 1.0, 6.0, 2.5]))
        # Additive boost
        #self.flag_boost = torch.nn.Parameter(torch.tensor([0.0, 0.0, 0.0, 0.0, 3.0, 1.5]))
        # Extreme boost test
        #self.flag_boost = torch.nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 1.0, 100.0, 50.0]))
        # Log-scale amplification factor (learnable)
        #self.log_scales = nn.Parameter(torch.tensor([1000.0, 500.0]))  # Different scales per flag
        #self.flag_indices = [4, 5]  # Indices of flag features
        
        # Replace log_scales with comprehensive boosts
        self.feature_boosts = nn.Parameter(torch.tensor([3.0, 1.0, 1.0, 1.0, 100.0, 50.0]))
        # Position 0: 10×, Position 1: 1×, Cat 2,3: 1×, Flags 4,5: 100×, 50×

        # Add attention temperature parameter
        self.attention_temp_scale = nn.Parameter(torch.tensor(1.5))

    def forward(self, x, edge_index, edge_attr):

        # feature boosting
        scaled_edge_attr = edge_attr * self.feature_boosts.abs()
        #scaled_edge_attr = edge_attr.clone()
        #scaled_edge_attr[:, 4] *= 100.0  # 100× boost for flag 1
        #scaled_edge_attr[:, 5] *= 50.0   # 50× boost for flag 2

        #Interaction term: position0 × flags
        flag_mask = (edge_attr[:, 4] > 0) | (edge_attr[:, 5] > 0)
        interaction_term = edge_attr[:, 0] * flag_mask.float()
        scaled_edge_attr[:, 0] += interaction_term * 5.0  # Amplify interaction

        # Temperature modulation
        temp_modulation = 1.0 + self.attention_temp_scale.abs() * scaled_edge_attr[:, 0].unsqueeze(1)
        scaled_edge_attr = scaled_edge_attr * temp_modulation

        # small noise
        if self.training:  # Only during forward pass, not evaluation
            scaled_edge_attr = scaled_edge_attr + torch.randn_like(scaled_edge_attr) * 0.01
        
        # For flag features (indices 4 and 5)
        #for i, idx in enumerate(self.flag_indices):
        #    # Log-scale: log(1 + scale * value) preserves continuity
        #    scaled_values = torch.log1p(self.log_scales[i].abs() * edge_attr[:, idx])
        #    scaled_edge_attr[:, idx] = scaled_values
        
        # Single forward pass with attention weights
        x, (edge_index, att_weights) = self.conv(
            x, edge_index, scaled_edge_attr, 
            return_attention_weights=True
        )
        
        # Apply non-linearity AFTER getting results
        x = torch.relu(x)

        # Save weights for later inspection
        self.att_weights = att_weights
    
        return x


# In[24]:


# to load and pool data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool, global_add_pool, global_max_pool


# In[25]:

set_seed(42)  # Call this before training
mol_embeddings = []  # Will store all molecule embeddings
# Data set is pyg_data_list
loader = DataLoader(pyg_data_list, batch_size=10)#, shuffle=False)

mygat_conv = MyGAT()  # Instantiate customized GAT

# Warm-up pass (only once) / lazy layers problem
dummy_x = torch.randn(5, pyg_data_list[0].x.shape[1], dtype=torch.float32)
dummy_edge_index = torch.randint(0, 5, np.array(pyg_data_list[0].edge_index).shape, dtype=torch.long)
dummy_edge_attr = torch.randint(0, 5, np.array(pyg_data_list[0].edge_attr).shape, dtype=torch.float32)
with torch.no_grad():
    mygat_conv(dummy_x, dummy_edge_index, dummy_edge_attr)

for batch in loader:

    node_embeddings = mygat_conv(batch.x, batch.edge_index, batch.edge_attr) # Forward pass (same as standalone conv)  
    print(node_embeddings.shape)

    #mol_embed = global_add_pool(node_embeddings, batch.batch) #Preserving total signal strength
    mol_embed = global_max_pool(node_embeddings, batch.batch)

    # Hybrid pooling strategy
    #mol_embed = (0.6 * global_add_pool(node_embeddings, batch.batch)) #Preserving total signal strength
    #mol_embed = mol_embed + (0.4 * global_max_pool(node_embeddings, batch.batch)) #Highlight max
    print(mol_embed.shape)
    mol_embeddings.append(mol_embed)

    active_dims = (torch.std(mol_embed, dim=0) > 0.1).sum().item()  
    print(f"Active dimensions: {active_dims}/{mol_embed.shape[1]}") #Dynamic
    
    # Step 1: Ensure edge_attr is compared per-edge (not per-feature)
    scaled_mask = (batch.edge_attr[:, 5] > 0.0)  # Assuming scaled value is in 6th column

    # Step 2: Select attention weights (shape: [num_edges, num_heads=2])
    # Adjust for multi-head attention:
    # att_weights shape: [num_edges, num_heads=4]
    if hasattr(mygat_conv, 'att_weights'):
        mean_attention = mygat_conv.att_weights[scaled_mask, :].mean().item()
        print(f"Mean attention across {scaled_mask.sum().item()} edges: {mean_attention:.4f}")

# In[26]:


# Concatenate all batches -> [num_molecules, 64]
mol_embeddings = torch.cat(mol_embeddings, dim=0)


# In[27]:


mol_embeddings.shape


# In[28]:


# If mol_embeddings is a torch.Tensor (shape [2, 64])
mol_embeddings_np = mol_embeddings.detach().cpu().numpy()  # Shape: [N, 64]


# In[29]:


mol_embeddings_np.shape


# ##### GAT diagnosis

# In[30]:


# Diagnosis of the GAT embeddings
print("max and min: ", mol_embeddings_np.max(), mol_embeddings_np.min())
print("std and mean: ", mol_embeddings_np.std(), mol_embeddings_np.mean())
print("data points inside range -2 < x < 2: ",
      (100 * np.where((mol_embeddings_np > -2) & (mol_embeddings_np < 2))[0].shape[0])
      / (mol_embeddings_np.shape[0] * mol_embeddings_np.shape[1]),"%")
print("data points inside range x < -3.5 or x > 4.5: ", 
      (100 * np.where((mol_embeddings_np < -3.5) | (mol_embeddings_np > 4.5))[0].shape[0])
      / (mol_embeddings_np.shape[0] * mol_embeddings_np.shape[1]),"%")
print("total data points: ",
      mol_embeddings_np.shape[0] * mol_embeddings_np.shape[1])


# In[31]:


print("Embedding variances:", np.var(mol_embeddings_np, axis=0))


# New In:

nonzero_dims = (np.std(mol_embeddings_np, axis=0) > 1e-3).sum()
print(f"Non-zero dimensions: {nonzero_dims}/32")

from sklearn.decomposition import PCA
pca = PCA()
pca.fit(mol_embeddings_np)
print(f"First PC variance: {pca.explained_variance_ratio_[0]:.2%}")
print(f"First 5 PCs cumulative: {pca.explained_variance_ratio_[:5].sum():.2%}")

# ##### Saving GAT embeddings data

# In[32]:


gat_params = load_conditions('gat_params_etdac.txt')
list_dicts = [raw_full_data[key]['metadata'] for key in raw_full_data.keys()]
save_embeddings(mol_embeddings_np, list_dicts, gat_params, data_set_name="data_etdac_embeddings_spi.h5")


### END PROGRAM
