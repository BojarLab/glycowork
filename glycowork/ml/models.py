from typing import Literal
import warnings
import numpy as np
try:
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import GraphConv, HeteroConv, GINConv, GINEConv
    from torch_geometric.nn import global_mean_pool as gap, global_max_pool
    from glycowork.ml.processing import HeteroDataBatch, GIFFLAR_EDGE_TYPES, atom_map, bond_map
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"
except ImportError:
    raise ImportError("<torch or torch_geometric missing; did you do 'pip install glycowork[ml]'?>")
from glycowork.glycan_data.loader import lib, download_model


class SweetNet(torch.nn.Module):
    def __init__(self, lib_size: int, # number of unique tokens for graph nodes
                 num_classes: int = 1, # number of output classes (>1 for multilabel)
                 hidden_dim: int = 128 # dimension of hidden layers
                 ) -> None:
        "given glycan graphs as input, predicts properties via a graph neural network"
        super(SweetNet, self).__init__()
        # Convolution operations on the graph
        self.conv1 = GraphConv(hidden_dim, hidden_dim)
        self.conv2 = GraphConv(hidden_dim, hidden_dim)
        self.conv3 = GraphConv(hidden_dim, hidden_dim)
        self.norms = torch.nn.ModuleList(torch.nn.BatchNorm1d(hidden_dim) for _ in range(3))
        # Node embedding
        self.item_embedding = torch.nn.Embedding(num_embeddings = lib_size + 1, embedding_dim = hidden_dim)
        # Fully connected part, fed with mean and max pooling side by side
        self.lin1 = torch.nn.Linear(2 * hidden_dim, 1024)
        self.lin2 = torch.nn.Linear(1024, 128)
        self.lin3 = torch.nn.Linear(128, num_classes)
        self.bn1 = torch.nn.BatchNorm1d(1024)
        self.bn2 = torch.nn.BatchNorm1d(128)
        self.act1 = torch.nn.LeakyReLU()
        self.act2 = torch.nn.LeakyReLU()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor,
                inference: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Getting node features
        x = self.item_embedding(x).squeeze(1)
        # Graph convolution operations, each normalized and added onto its input
        for conv, norm in zip((self.conv1, self.conv2, self.conv3), self.norms):
            x = x + F.leaky_relu(norm(conv(x, edge_index)))
        x = torch.cat([gap(x, batch), global_max_pool(x, batch)], dim = 1)
        # Fully connected part
        x = self.act1(self.bn1(self.lin1(x)))
        x_out = self.bn2(self.lin2(x))
        x = F.dropout(self.act2(x_out), p = 0.5, training = self.training)
        x = self.lin3(x).squeeze(1)
        if inference:
            return x, x_out
        else:
            return x


class NSequonPred(torch.nn.Module):
    def __init__(self) -> None:
        "given an ESM1b representation of N and 20 AA up + downstream, predicts whether it's a sequon"
        super(NSequonPred, self).__init__()
        self.fc1 = torch.nn.Linear(1280, 512)
        self.fc2 = torch.nn.Linear(512, 256)
        self.fc3 = torch.nn.Linear(256, 64)
        self.fc4 = torch.nn.Linear(64, 1)
        self.bn1 = torch.nn.BatchNorm1d(512)
        self.bn2 = torch.nn.BatchNorm1d(256)
        self.bn3 = torch.nn.BatchNorm1d(64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.dropout(F.rrelu(self.bn1(self.fc1(x))), p = 0.2, training = self.training)
        x = F.dropout(F.rrelu(self.bn2(self.fc2(x))), p = 0.2, training = self.training)
        x = F.dropout(F.rrelu(self.bn3(self.fc3(x))), p = 0.1, training = self.training)
        return self.fc4(x)


def sigmoid_range(x: torch.Tensor, # input tensor
                  low: float, # lower bound of range
                  high: float # upper bound of range
                  ) -> torch.Tensor: # sigmoid transformed tensor in range (low,high)
    "Sigmoid function with range `(low, high)`"
    return torch.sigmoid(x) * (high - low) + low


class SigmoidRange(torch.nn.Module):
    def __init__(self, low: float, # lower bound of range
                 high: float # upper bound of range
                 ) -> None:
        "Sigmoid module with range `(low, high)`"
        super(SigmoidRange, self).__init__()
        self.low, self.high = low, high

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sigmoid_range(x, self.low, self.high)


class LectinOracle(torch.nn.Module):
    def __init__(self, input_size_glyco: int, # number of unique tokens for graph nodes
                 hidden_size: int = 128, # layer size for graph convolutions
                 num_classes: int = 1, # number of output classes (>1 for multilabel)
                 data_min: float = -11.355, # minimum observed value in training data
                 data_max: float = 23.892, # maximum observed value in training data
                 input_size_prot: int = 960 # dimensionality of protein representations
                 ) -> None:
        "given glycan graphs and protein representations as input, predicts protein-glycan binding"
        super(LectinOracle, self).__init__()
        self.input_size_prot = input_size_prot
        self.input_size_glyco = input_size_glyco
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.data_min = data_min
        self.data_max = data_max
        # Graph convolution operations for the glycan
        self.conv1 = GraphConv(self.hidden_size, self.hidden_size)
        self.conv2 = GraphConv(self.hidden_size, self.hidden_size)
        self.conv3 = GraphConv(self.hidden_size, self.hidden_size)
        # Node embedding for the glycan
        self.item_embedding = torch.nn.Embedding(num_embeddings = self.input_size_glyco+1, embedding_dim = self.hidden_size)
        # Fully connected part for the protein
        self.prot_encoder1 = torch.nn.Linear(self.input_size_prot, 400)
        self.prot_encoder2 = torch.nn.Linear(400, 128)
        self.bn_prot1 = torch.nn.BatchNorm1d(400)
        self.bn_prot2 = torch.nn.BatchNorm1d(128)
        self.dp_prot1 = torch.nn.Dropout(0.2)
        self.dp_prot2 = torch.nn.Dropout(0.1)
        self.act_prot1 = torch.nn.LeakyReLU()
        self.act_prot2 = torch.nn.LeakyReLU()
        # Combined fully connected part
        self.fc1 = torch.nn.Linear(128+self.hidden_size, int(np.round(self.hidden_size/2)))
        self.fc2 = torch.nn.Linear(int(np.round(self.hidden_size/2)), self.num_classes)
        self.bn1 = torch.nn.BatchNorm1d(int(np.round(self.hidden_size/2)))
        self.dp1 = torch.nn.Dropout(0.5)
        self.act1 = torch.nn.LeakyReLU()
        self.sigmoid = SigmoidRange(self.data_min, self.data_max)

    def forward(self, prot: torch.Tensor, nodes: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor,
                inference: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Fully connected part for the protein
        embedded_prot = self.bn_prot1(self.act_prot1(self.dp_prot1(self.prot_encoder1(prot))))
        embedded_prot = self.bn_prot2(self.act_prot2(self.dp_prot2(self.prot_encoder2(embedded_prot))))
        # Getting glycan node features
        x = self.item_embedding(nodes)
        x = x.squeeze(1)
        # Glycan graph convolution operations
        x = F.leaky_relu(self.conv1(x, edge_index))
        x = F.leaky_relu(self.conv2(x, edge_index))
        x = F.leaky_relu(self.conv3(x, edge_index))
        x = gap(x, batch)
        # Combining results from protein and glycan
        h_n = torch.cat((embedded_prot, x), 1)
        # Fully connected part
        h_n = self.act1(self.bn1(self.fc1(h_n)))
        if self.training:
            out = self.sigmoid(torch.mean(torch.stack([self.fc2(self.dp1(h_n)) for _ in range(8)]), dim = 0))
        else:
            out = self.sigmoid(self.fc2(h_n))
        if inference:
            return out, embedded_prot, x
        else:
            return out


class LectinOracle_flex(torch.nn.Module):
    def __init__(self, input_size_glyco: int, # number of unique tokens for graph nodes
                 hidden_size: int = 128, # layer size for graph convolutions
                 num_classes: int = 1, # number of output classes (>1 for multilabel)
                 data_min: float = -11.355, # minimum observed value in training data
                 data_max: float = 23.892, # maximum observed value in training data
                 input_size_prot: int = 1000 # maximum protein sequence length for padding/cutting
                 ) -> None:
        "given glycan graphs and protein sequences as input, predicts protein-glycan binding"
        super(LectinOracle_flex, self).__init__()
        self.input_size_prot = input_size_prot
        self.input_size_glyco = input_size_glyco
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.data_min = data_min
        self.data_max = data_max
        # Graph convolution operations for the glycan
        self.conv1 = GraphConv(self.hidden_size, self.hidden_size)
        self.conv2 = GraphConv(self.hidden_size, self.hidden_size)
        self.conv3 = GraphConv(self.hidden_size, self.hidden_size)
        # Node embedding for the glycan
        self.item_embedding = torch.nn.Embedding(num_embeddings = self.input_size_glyco+1, embedding_dim = self.hidden_size)
        # ESM-1b mimicking
        self.fc1 = torch.nn.Linear(self.input_size_prot, 4000)
        self.fc2 = torch.nn.Linear(4000, 2000)
        self.fc3 = torch.nn.Linear(2000, 1280)
        self.dp1 = torch.nn.Dropout(0.3)
        self.dp2 = torch.nn.Dropout(0.2)
        self.act1 = torch.nn.LeakyReLU()
        self.act2 = torch.nn.LeakyReLU()
        self.bn1 = torch.nn.BatchNorm1d(4000)
        self.bn2 = torch.nn.BatchNorm1d(2000)
        # Fully connected part for the protein
        self.prot_encoder1 = torch.nn.Linear(1280, 400)
        self.prot_encoder2 = torch.nn.Linear(400, 128)
        self.dp_prot1 = torch.nn.Dropout(0.2)
        self.dp_prot2 = torch.nn.Dropout(0.1)
        self.bn_prot1 = torch.nn.BatchNorm1d(400)
        self.bn_prot2 = torch.nn.BatchNorm1d(128)
        self.act_prot1 = torch.nn.LeakyReLU()
        self.act_prot2 = torch.nn.LeakyReLU()
        # Combined fully connected part
        self.fc1_n = torch.nn.Linear(128+self.hidden_size, int(np.round(self.hidden_size/2)))
        self.fc2_n = torch.nn.Linear(int(np.round(self.hidden_size/2)), self.num_classes)
        self.bn1_n = torch.nn.BatchNorm1d(int(np.round(self.hidden_size/2)))
        self.act1_n = torch.nn.LeakyReLU()
        self.sigmoid = SigmoidRange(self.data_min, self.data_max)

    def forward(self, prot: torch.Tensor, nodes: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor,
                inference: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # ESM-1b mimicking
        prot = self.dp1(self.act1(self.bn1(self.fc1(prot))))
        prot = self.dp2(self.act2(self.bn2(self.fc2(prot))))
        prot = self.fc3(prot)
        # Fully connected part for the protein
        embedded_prot = self.dp_prot1(self.act_prot1(self.bn_prot1(self.prot_encoder1(prot))))
        embedded_prot = self.dp_prot2(self.act_prot2(self.bn_prot2(self.prot_encoder2(embedded_prot))))
        # Getting glycan node features
        x = self.item_embedding(nodes)
        x = x.squeeze(1)
        # Glycan graph convolution operations
        x = F.leaky_relu(self.conv1(x, edge_index))
        x = F.leaky_relu(self.conv2(x, edge_index))
        x = F.leaky_relu(self.conv3(x, edge_index))
        x = gap(x, batch)
        # Combining results from protein and glycan
        h_n = torch.cat((embedded_prot, x), 1)
        # Fully connected part
        h_n = self.act1_n(self.bn1_n(self.fc1_n(h_n)))
        if self.training:
            out = self.sigmoid(torch.mean(torch.stack([self.fc2_n(self.dp1(h_n)) for _ in range(8)]), dim = 0))
        else:
            out = self.sigmoid(self.fc2_n(h_n))
        if inference:
            return out, embedded_prot, x
        else:
            return out


def get_gin_layer(input_dim: int,  # input dimension of the GIN layer
                  output_dim: int,  # output dimension of the GIN layer
                  edge_dim: int | None = None  # dimension of edge features; if given, a GINEConv that adds them to every message
                  ) -> GINConv | GINEConv:  # GIN layer with the specified input and output dimensions
    """Get a GIN layer whose update is a two-layer MLP with a learnable self-weight, which is what makes GIN as expressive as the WL test"""
    mlp = torch.nn.Sequential(torch.nn.Linear(input_dim, output_dim), torch.nn.BatchNorm1d(output_dim), torch.nn.PReLU(), torch.nn.Linear(output_dim, output_dim))
    return GINConv(mlp, train_eps = True) if edge_dim is None else GINEConv(mlp, train_eps = True, edge_dim = edge_dim)


class GIFFLAR(torch.nn.Module):
    def __init__(self,
                 feat_dim: int,  # Dimension of initial atom/bond/monosacch features
                 embed_dim: int,  # Dimension of embeddings of each GNN layer
                 output_dim: int,  # Dimension of the output, e.g., num_classes for classification
                 num_layers: int,  # Number of GNN layers
                 dropout: float = 0.2  # Dropout after every GNN layer and in the prediction head
                 ):
        """Initialize the GIFFLAR model"""
        super(GIFFLAR, self).__init__()
        self.atom_embedding = torch.nn.Embedding(len(atom_map) + 1, feat_dim)
        self.bond_embedding = torch.nn.Embedding(len(bond_map) + 1, feat_dim)
        self.mono_embedding = torch.nn.Embedding(len(lib) + 1, feat_dim)
        self.link_embedding = torch.nn.Embedding(2 * (len(lib) + 1), embed_dim)  # second half for the acceptor-to-donor direction
        dims = [feat_dim] + [embed_dim] * num_layers
        self.convs = torch.nn.ModuleList(HeteroConv({key: get_gin_layer(dims[i], dims[i + 1], edge_dim = embed_dim if key == ("monosacchs", "boundary", "monosacchs") else None) for key in GIFFLAR_EDGE_TYPES}) for i in range(num_layers))
        self.norms = torch.nn.ModuleList(torch.nn.ModuleDict({key: torch.nn.BatchNorm1d(embed_dim) for key in ("atoms", "bonds", "monosacchs")}) for _ in range(num_layers))
        self.acts = torch.nn.ModuleList(torch.nn.ModuleDict({key: torch.nn.PReLU() for key in ("atoms", "bonds", "monosacchs")}) for _ in range(num_layers))
        self.dropout = dropout
        self.head = torch.nn.Sequential(
            torch.nn.Linear(3 * embed_dim, embed_dim // 2),
            torch.nn.PReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(embed_dim // 2, output_dim),
        )

    def forward(self,
                batch: HeteroDataBatch,  # batch of data to process
                embeddings: bool = False,  # Whether to return embeddings or predictions
                *args, **kwargs
                ) -> torch.Tensor | dict:  # node embeddings
        """Compute the node embeddings"""
        x_dict = {"atoms": self.atom_embedding(batch.x_dict["atoms"]),
                  "bonds": self.bond_embedding(batch.x_dict["bonds"]),
                  "monosacchs": self.mono_embedding(batch.x_dict["monosacchs"])}
        edge_attr_dict = {key: self.link_embedding(value) for key, value in batch.edge_attr_dict.items()}
        for conv, norms, acts in zip(self.convs, self.norms, self.acts):
            out = conv(x_dict, batch.edge_index_dict, edge_attr_dict = edge_attr_dict)
            out = {key: F.dropout(acts[key](norms[key](value)), p = self.dropout, training = self.training) for key, value in out.items()}
            # Residual updates keep message passing from washing out the input chemistry
            x_dict = {key: value + x_dict[key] if value.shape == x_dict[key].shape else value for key, value in out.items()}
        graph_embed = self.pool(x_dict, batch.batch_dict)
        pred = self.head(graph_embed).squeeze(-1)
        if embeddings:
            return {
                "node_embed": x_dict,
                "graph_embed": graph_embed,
                "pred": pred
            }
        return pred

    def pool(self,
             nodes: dict,  # node embeddings
             batch_ids: dict  # batch IDs for each node
             ) -> torch.Tensor:  # graph-level embedding
        """Pool each node type on its own, so that the hundreds of atoms cannot drown out the few monosaccharides"""
        size = int(batch_ids["monosacchs"].max()) + 1
        return torch.cat([gap(nodes[key], batch_ids[key], size = size) for key in ("atoms", "bonds", "monosacchs")], dim = 1)


def init_weights(model: torch.nn.Module, # neural network for analyzing glycans
                 mode: str = 'sparse', # initialization algorithm: 'sparse', 'kaiming', 'xavier'
                 sparsity: float = 0.1 # proportion of sparsity after initialization
                 ) -> None:
    "initializes linear layers of PyTorch model with a weight initialization"
    if isinstance(model, torch.nn.Linear):
        if mode == 'sparse':
            torch.nn.init.sparse_(model.weight, sparsity = sparsity)
        elif mode == 'kaiming':
            torch.nn.init.kaiming_uniform_(model.weight)
        elif mode == 'xavier':
            torch.nn.init.xavier_uniform_(model.weight)
        else:
            raise ValueError("This initialization option is not supported.")


def prep_model(model_type: Literal["SweetNet", "GIFFLAR", "LectinOracle", "LectinOracle_flex", "NSequonPred"], # type of model to create
               num_classes: int | None = None, # number of unique classes for classification; None takes it from a pretrained SweetNet's or GIFFLAR's weights
               libr: dict[str, int] | None = None, # dictionary of form glycoletter:index
               trained: bool = False, # whether to use pretrained model
               hidden_dim: int = 128 # hidden dimension for the model (SweetNet only)
               ) -> torch.nn.Module: # initialized PyTorch model
    "wrapper to instantiate model, initialize it, and put it on the GPU"
    if libr is None:
        libr = lib
    if num_classes is None and not (trained and model_type in ('SweetNet', 'GIFFLAR')):
        raise ValueError(f"num_classes is required for {model_type}; only a pretrained SweetNet or GIFFLAR carries its own class count.")
    if model_type == 'SweetNet':
        if trained:
            if hidden_dim != 128:
                raise ValueError("Hidden dimension must be 128 for pretrained model")
            # Every SweetNet architecture has its own weights file, so that older glycowork installs keep downloading the one that fits them
            state = torch.load(download_model("glycowork_sweetnet_species_v2.pt"), map_location = device, weights_only = True)
            if num_classes not in (None, state["lin3.weight"].shape[0]):
                warnings.warn(f"Trained SweetNet model uses {state['lin3.weight'].shape[0]} classes (multilabel setting). Overriding num_classes={num_classes} with {state['lin3.weight'].shape[0]}.")
            num_classes = state["lin3.weight"].shape[0]
        model = SweetNet(len(libr), num_classes = num_classes, hidden_dim = hidden_dim)
        model = model.apply(lambda module: init_weights(module, mode = 'sparse'))
        if trained:
            model.load_state_dict(state)
        model = model.to(device)
    elif model_type == 'GIFFLAR':
        if trained:
            state = torch.load(download_model("glycowork_gifflar_species.pt"), map_location = device,
                               weights_only = True)
            if num_classes not in (None, state["head.3.weight"].shape[0]):
                warnings.warn(
                    f"Trained GIFFLAR model uses {state['head.3.weight'].shape[0]} classes (multilabel setting). Overriding num_classes={num_classes} with {state['head.3.weight'].shape[0]}.")
            num_classes = state["head.3.weight"].shape[0]
        model = GIFFLAR(feat_dim = 128, embed_dim = 128, output_dim = num_classes, num_layers = 4)
        if trained:
            model.load_state_dict(state)
        model = model.to(device)
    elif model_type == 'LectinOracle':
        model = LectinOracle(len(libr), num_classes = num_classes)
        model = model.apply(lambda module: init_weights(module, mode = 'xavier'))
        if trained:
            model_path = download_model("glycowork_lectinoracle.pt")
            model.load_state_dict(torch.load(model_path, map_location = device, weights_only = True))
        model = model.to(device)
    elif model_type == 'LectinOracle_flex':
        model = LectinOracle_flex(len(libr), num_classes = num_classes)
        model = model.apply(lambda module: init_weights(module, mode = 'xavier'))
        if trained:
            model_path = download_model("glycowork_lectinoracle_flex.pt")
            model.load_state_dict(torch.load(model_path, map_location = device, weights_only = True))
        model = model.to(device)
    elif model_type == 'NSequonPred':
        model = NSequonPred()
        model = model.apply(lambda module: init_weights(module, mode = 'xavier'))
        if trained:
            model_path = download_model("NSequonPred_batch32.pt")
            model.load_state_dict(torch.load(model_path, map_location = device, weights_only = True))
        model = model.to(device)
    else:
        raise ValueError(f"Invalid model type: {model_type}")
    return model
