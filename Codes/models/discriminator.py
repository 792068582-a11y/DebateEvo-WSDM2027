import torch
from torch import nn
from torch_geometric.nn import RGCNConv
import torch.nn.functional as F
from trl import BasePairwiseJudge
import os
import sys
import importlib.util
from pathlib import Path
from sklearn.metrics import f1_score
from sklearn.metrics import matthews_corrcoef
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_curve,auc

class BotRGCN(nn.Module):
    def __init__(self, des_size=768, tweet_size=768, num_prop_size=5, cat_prop_size=3, embedding_dimension=128, dropout=0.3):
        super(BotRGCN, self).__init__()
        self.dropout = dropout
        self.linear_relu_des=nn.Sequential(
            nn.Linear(des_size,int(embedding_dimension/4)),
            nn.LeakyReLU()
        )
        self.linear_relu_tweet=nn.Sequential(
            nn.Linear(tweet_size,int(embedding_dimension/4)),
            nn.LeakyReLU()
        )
        self.linear_relu_num_prop=nn.Sequential(
            nn.Linear(num_prop_size,int(embedding_dimension/4)),
            nn.LeakyReLU()
        )
        self.linear_relu_cat_prop=nn.Sequential(
            nn.Linear(cat_prop_size,int(embedding_dimension/4)),
            nn.LeakyReLU()
        )
        
        self.linear_relu_input=nn.Sequential(
            nn.Linear(embedding_dimension,embedding_dimension),
            nn.LeakyReLU()
        )
        
        # RGCNConv layer for relational graph convolution, num_relations=2 indicates two types of relations in the graph
        self.rgcn=RGCNConv(embedding_dimension,embedding_dimension,num_relations=2)
        
        self.linear_relu_output1=nn.Sequential(
            nn.Linear(embedding_dimension,int(embedding_dimension/2)),
            nn.LeakyReLU()
        )
        self.linear_output2=nn.Linear(int(embedding_dimension/2),2)
        
    def forward(self,des,tweet,num_prop,cat_prop,edge_index,edge_type):
        assert des.shape[0] == tweet.shape[0] == num_prop.shape[0] == cat_prop.shape[0], "All input tensors must have the same batch size"
        d=self.linear_relu_des(des)
        t=self.linear_relu_tweet(tweet)
        n=self.linear_relu_num_prop(num_prop)
        c=self.linear_relu_cat_prop(cat_prop)
        x=torch.cat((d,t,n,c),dim=1)
        
        x=self.linear_relu_input(x)
        x=self.rgcn(x,edge_index,edge_type)
        x=F.dropout(x,p=self.dropout,training=self.training)
        x=self.rgcn(x,edge_index,edge_type)
        x=self.linear_relu_output1(x)
        x=self.linear_output2(x)
            
        return x


_EXTERNAL_MODULE_CACHE = {}


def _load_module_from_file(module_key, file_path):
    """Load module once from a concrete .py file path."""
    if module_key in _EXTERNAL_MODULE_CACHE:
        return _EXTERNAL_MODULE_CACHE[module_key]
    fp = Path(file_path)
    if not fp.is_file():
        raise FileNotFoundError(f"missing external module file: {file_path}")
    mod_dir = str(fp.parent)
    inserted = False
    if mod_dir not in sys.path:
        # Keep external package resolution local to module loading.
        # Avoid polluting global sys.path (can break multiprocessing child imports, e.g. resolve `utils` to LMBot utils.py).
        sys.path.insert(0, mod_dir)
        inserted = True
    try:
        spec = importlib.util.spec_from_file_location(module_key, str(fp))
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load spec for {file_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if inserted:
            try:
                sys.path.remove(mod_dir)
            except ValueError:
                pass
    _EXTERNAL_MODULE_CACHE[module_key] = module
    return module


class BICDetector(nn.Module):
    """
    Adapter around BIC implementation under models/BIC-main.
    Forward signature is aligned with BotRGCN for drop-in usage.
    """

    def __init__(
        self,
        des_size=768,
        tweet_size=768,
        num_prop_size=5,
        cat_prop_size=3,
        embedding_dimension=128,
        dropout=0.3,
    ):
        super().__init__()
        bic_mod = _load_module_from_file(
            "external_bic_model",
            Path(__file__).resolve().parent / "BIC-main" / "TwiBot20" / "model.py",
        )
        self.model = bic_mod.BIC(
            hidden_dim=int(embedding_dimension),
            num_layers=2,
            des_dim=int(des_size),
            sta_dim=int(tweet_size),
            twe_dim=int(tweet_size),
            num_dim=int(num_prop_size),
            cat_dim=int(cat_prop_size),
            num_heads=4,
            fixed_size=8,
            graph_mode="rgcn",
            semantic_mode="mean",
            dropout=float(dropout),
        )

    def forward(self, des, tweet, num_prop, cat_prop, edge_index, edge_type):
        n = int(des.shape[0])
        text = tweet.unsqueeze(1)
        padding_mask = torch.zeros((n, 1), dtype=torch.bool, device=des.device)
        return self.model(
            text,
            padding_mask,
            edge_index,
            edge_type.long(),
            tweet,
            des,
            num_prop,
            cat_prop,
            n,
        )


class LMBotDetector(nn.Module):
    """
    Adapter around LMBot GNN branch.
    Uses feature fusion as LM embedding substitute to satisfy current pipeline inputs.
    """

    def __init__(
        self,
        des_size=768,
        tweet_size=768,
        num_prop_size=5,
        cat_prop_size=3,
        embedding_dimension=128,
        dropout=0.3,
    ):
        super().__init__()
        lmbot_gnns = _load_module_from_file(
            "external_lmbot_gnns",
            Path(__file__).resolve().parent / "LMBot-main" / "GNNs.py",
        )
        in_dim = int(des_size + tweet_size + num_prop_size + cat_prop_size)
        model_cfg = {
            "gnn_hidden_dim": int(embedding_dimension),
            "gnn_n_layers": 2,
            "lm_input_dim": int(in_dim),
            "n_relations": 2,
            "dropout": float(dropout),
            "activation": "leakyrelu",
        }
        self.model = lmbot_gnns.RGCN(model_cfg)

    def forward(self, des, tweet, num_prop, cat_prop, edge_index, edge_type):
        x = torch.cat((des, tweet, num_prop, cat_prop), dim=1)
        return self.model(x, edge_index, edge_type.long())


class SATARDetector(nn.Module):
    """
    SATAR-style detector adapter for current tensorized pipeline.
    Keeps tri-modal idea (semantic/property/neighbor) with BotRGCN-compatible I/O.
    """

    def __init__(
        self,
        des_size=768,
        tweet_size=768,
        num_prop_size=5,
        cat_prop_size=3,
        embedding_dimension=128,
        dropout=0.3,
    ):
        super().__init__()
        hid = int(embedding_dimension)
        self.semantic_proj = nn.Sequential(
            nn.Linear(int(des_size + tweet_size), hid),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
        )
        self.property_proj = nn.Sequential(
            nn.Linear(int(num_prop_size + cat_prop_size), hid),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
        )
        self.neighbor_rgcn = RGCNConv(hid * 2, hid * 2, num_relations=2)
        self.out = nn.Sequential(
            nn.Linear(hid * 2, hid),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hid, 2),
        )

    def forward(self, des, tweet, num_prop, cat_prop, edge_index, edge_type):
        sem = self.semantic_proj(torch.cat((des, tweet), dim=1))
        prop = self.property_proj(torch.cat((num_prop, cat_prop), dim=1))
        rep = torch.cat((sem, prop), dim=1)
        rep = self.neighbor_rgcn(rep, edge_index, edge_type.long())
        return self.out(rep)


def detector_type_from_config(config):
    disc = (config or {}).get("discriminator") or {}
    return str(disc.get("type", "botrgcn")).strip().lower()


def detector_ckpt_name(comm, epoch, detector_type):
    dt = str(detector_type).strip().lower()
    if dt == "botrgcn":
        return f"comm_{comm}_ep{epoch}_detector.pt"
    return f"comm_{comm}_ep{epoch}_{dt}_detector.pt"


def detector_ckpt_candidates(comm, epoch, detector_type):
    """Preferred new name first, then legacy BotRGCN-compatible name."""
    primary = detector_ckpt_name(comm, epoch, detector_type)
    legacy = f"comm_{comm}_ep{epoch}_detector.pt"
    return [primary] if primary == legacy else [primary, legacy]


def build_detector(config, device=None):
    disc = (config or {}).get("discriminator") or {}
    detector_type = detector_type_from_config(config)
    cat_prop_size = disc.get("cat_prop_size", 3)
    emb_dim = disc.get("embedding_dimension", 128)
    dropout = disc.get("dropout", 0.3)
    kwargs = {"cat_prop_size": cat_prop_size, "embedding_dimension": emb_dim, "dropout": dropout}
    if detector_type in ("botgat", "gat"):
        raise ValueError(
            "BotGAT / GAT 检测器已移除，请改用 botrgcn、bic、lmbot、satar 之一。"
        )
    if detector_type == "botrgcn":
        model = BotRGCN(**kwargs)
    elif detector_type == "bic":
        model = BICDetector(**kwargs)
    elif detector_type == "lmbot":
        model = LMBotDetector(**kwargs)
    elif detector_type == "satar":
        model = SATARDetector(**kwargs)
    else:
        raise ValueError(
            f"unsupported detector type '{detector_type}', choose from "
            "botrgcn/bic/lmbot/satar"
        )
    if device is not None:
        model = model.to(device)
    return model

def accuracy(output, labels):
            preds = output.max(1)[1].type_as(labels)
            correct = preds.eq(labels).double()
            correct = correct.sum()
            return correct / len(labels)

def train_discrim(model, loss_func, optimizer, epochs, inputs):
    acc_train, loss_train = 0, 0
    for epoch in range(epochs):
        model.train()
        total_acc_train, total_acc_val, total_loss = 0, 0, 0
        for input in inputs.values():
            des_tensor,tweets_tensor,num_prop,category_prop,edge_index,edge_type,labels,train_idx,val_idx = input[0],input[1],input[2],input[3],input[4],input[5],input[6],input[7],input[8]
            output = model(des_tensor,tweets_tensor,num_prop,category_prop,edge_index,edge_type)
            loss_train = loss_func(output[train_idx], labels[train_idx])
            acc_train = accuracy(output[train_idx], labels[train_idx])
            acc_val = accuracy(output[val_idx], labels[val_idx])
            total_acc_train += acc_train.item()
            total_acc_val += acc_val.item()
            total_loss += loss_train

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        if epoch % 20 == 0:
            print('Epoch: {:04d}'.format(epoch+1),
                'loss_train: {:.4f}'.format(total_loss.item()/len(inputs)),
                'acc_train: {:.4f}'.format(total_acc_train/len(inputs)),
                'acc_val: {:.4f}'.format(total_acc_val/len(inputs)),)
    return acc_train,loss_train


def test_discrim(model, loss_func, inputs):
    avg_acc = 0
    avg_f1 = 0
    model.eval()
    for name, input in inputs.items():
        des_tensor,tweets_tensor,num_prop,category_prop,edge_index,edge_type,labels,train_idx,val_idx,test_idx = input[0],input[1],input[2],input[3],input[4],input[5],input[6],input[7],input[8], input[9]
        output = model(des_tensor,tweets_tensor,num_prop,category_prop,edge_index,edge_type)
        loss_test = loss_func(output[test_idx], labels[test_idx])
        acc_test = accuracy(output[test_idx], labels[test_idx])
        output=output.max(1)[1].to('cpu').detach().numpy()
        label=labels.to('cpu').detach().numpy()
        # test_idx 往往在 GPU 上；用其索引 numpy 会再次触发 cuda tensor -> numpy 而报错
        ti = test_idx.detach().cpu().numpy() if isinstance(test_idx, torch.Tensor) else test_idx
        f1=f1_score(label[ti],output[ti])
        precision=precision_score(label[ti],output[ti])
        recall=recall_score(label[ti],output[ti])
        fpr, tpr, thresholds = roc_curve(label[ti], output[ti], pos_label=1)
        Auc=auc(fpr, tpr)
        print(f"Test set results on {name}:",
                "test_loss= {:.4f}".format(loss_test.item()),
                "test_accuracy= {:.4f}".format(acc_test.item()),
                "precision= {:.4f}".format(float(precision)),
                "recall= {:.4f}".format(float(recall)),
                "f1_score= {:.4f}".format(float(f1)),
                #"mcc= {:.4f}".format(mcc.item()),
                "auc= {:.4f}".format(float(Auc)),
                )
        avg_acc += acc_test.item()
        avg_f1 += float(f1)
    return avg_acc / len(inputs), avg_f1 / len(inputs)