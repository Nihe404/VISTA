import torch
import torch.nn as nn

from torch_geometric.utils import scatter, softmax

from baselines.HyperAE.utils import create_activation, create_norm


class GAT(nn.Module):
    def __init__(self,
                 in_dim,
                 num_hidden,
                 out_dim,
                 num_layers,
                 nhead,
                 nhead_out,
                 activation,
                 feat_drop,
                 attn_drop,
                 negative_slope,
                 residual,
                 norm,
                 concat_out=False,
                 encoding=False,
                 ):
        super(GAT, self).__init__()
        self.out_dim = out_dim
        self.num_heads = nhead
        self.num_heads_out = nhead_out
        self.num_hidden = num_hidden
        self.num_layers = num_layers
        self.gat_layers = nn.ModuleList()
        self.activation = activation
        self.concat_out = concat_out

        last_activation = create_activation(activation) if encoding else None
        last_residual = (encoding and residual)
        last_norm = norm if encoding else None

        hidden_in = in_dim
        hidden_out = out_dim

        if num_layers == 1:
            self.gat_layers.append(GATConv(
                hidden_in, hidden_out, nhead_out,
                feat_drop, attn_drop, negative_slope, last_residual, norm=last_norm, concat_out=concat_out))
        else:
                                            
            self.gat_layers.append(GATConv(
                hidden_in, num_hidden, nhead,
                feat_drop, attn_drop, negative_slope, residual, create_activation(activation), norm=norm, concat_out=concat_out))
                           

            for l in range(1, num_layers - 1):
                                                                        
                self.gat_layers.append(GATConv(
                    num_hidden * nhead, num_hidden, nhead,
                    feat_drop, attn_drop, negative_slope, residual, create_activation(activation), norm=norm, concat_out=concat_out))

                               
            self.gat_layers.append(GATConv(
                num_hidden * nhead, hidden_out, nhead_out,
                feat_drop, attn_drop, negative_slope, last_residual, activation=last_activation, norm=last_norm, concat_out=concat_out))
        self.head = nn.Identity()
        
    def forward(self, g, inputs):
        h = inputs

        for l in range(self.num_layers):
            h = self.gat_layers[l](g, h)

        if self.head is not None:
            return self.head(h)
        else:
            return h

    def inference(self, g, x, batch_size, device, emb=False):
        return self.forward(g.to(device), x.to(device)).cpu()

    def reset_classifier(self, num_classes):
        self.num_classes = num_classes
        self.is_pretraining = False
        self.head = nn.Linear(self.num_heads * self.out_dim, num_classes)



class GATConv(nn.Module):
    def __init__(self,
                 in_feats,
                 out_feats,
                 num_heads,
                 feat_drop=0.,
                 attn_drop=0.,
                 negative_slope=0.2,
                 residual=False,
                 activation=None,
                 allow_zero_in_degree=False,
                 bias=True,
                 norm=None,
                 concat_out=True):
        super(GATConv, self).__init__()
        self._num_heads = num_heads
        if isinstance(in_feats, tuple):
            self._in_src_feats, self._in_dst_feats = in_feats
        else:
            self._in_src_feats = self._in_dst_feats = in_feats
        self._out_feats = out_feats
        self._allow_zero_in_degree = allow_zero_in_degree
        self._concat_out = concat_out

        if isinstance(in_feats, tuple):
            self.fc_src = nn.Linear(
                self._in_src_feats, out_feats * num_heads, bias=False)
            self.fc_dst = nn.Linear(
                self._in_dst_feats, out_feats * num_heads, bias=False)
        else:
            self.fc = nn.Linear(
                self._in_src_feats, out_feats * num_heads, bias=False)
        self.attn_l = nn.Parameter(torch.FloatTensor(size=(1, num_heads, out_feats)))
        self.attn_r = nn.Parameter(torch.FloatTensor(size=(1, num_heads, out_feats)))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(size=(num_heads * out_feats,)))
        else:
            self.register_buffer('bias', None)
        if residual:
            if self._in_dst_feats != out_feats * num_heads:
                self.res_fc = nn.Linear(
                    self._in_dst_feats, num_heads * out_feats, bias=False)
            else:
                self.res_fc = None
        else:
            self.register_buffer('res_fc', None)
        self.reset_parameters()
        self.activation = activation
    
        self.norm = norm
        if norm is not None:
            self.norm = create_norm(norm)(num_heads * out_feats)
        self.set_allow_zero_in_degree(False)

    def reset_parameters(self):
           

                   
                   
                                          

            
            
                                                                                           
                                                                     
           
        gain = nn.init.calculate_gain('relu')
        if hasattr(self, 'fc'):
            nn.init.xavier_normal_(self.fc.weight, gain=gain)
        else:
            nn.init.xavier_normal_(self.fc_src.weight, gain=gain)
            nn.init.xavier_normal_(self.fc_dst.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_l, gain=gain)
        nn.init.xavier_normal_(self.attn_r, gain=gain)
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)
        if isinstance(self.res_fc, nn.Linear):
            nn.init.xavier_normal_(self.res_fc.weight, gain=gain)

    def set_allow_zero_in_degree(self, set_value):
        self._allow_zero_in_degree = set_value

    def forward(self, graph, feat, get_attention=False):
        if not self._allow_zero_in_degree and (graph.in_degrees() == 0).any():
            raise RuntimeError("The graph contains zero-in-degree nodes")

        if isinstance(feat, tuple):
            h_src = self.feat_drop(feat[0])
            h_dst = feat[1]
            if hasattr(self, "fc_src"):
                feat_src = self.fc_src(h_src)
                feat_dst = self.fc_dst(h_dst)
            else:
                feat_src = self.fc(h_src)
                feat_dst = self.fc(h_dst)
        else:
            h_src = h_dst = self.feat_drop(feat)
            feat_src = feat_dst = self.fc(h_src)

        feat_src = feat_src.view(-1, self._num_heads, self._out_feats)
        feat_dst = feat_dst.view(-1, self._num_heads, self._out_feats)
        src, dst = graph.edges()
        edge_logits = self.leaky_relu(
            (feat_src[src] * self.attn_l).sum(dim=-1)
            + (feat_dst[dst] * self.attn_r).sum(dim=-1)
        )
        attention = self.attn_drop(
            softmax(edge_logits, index=dst, num_nodes=graph.number_of_nodes())
        )
        messages = feat_src[src] * attention.unsqueeze(-1)
        rst = scatter(
            messages,
            dst,
            dim=0,
            dim_size=graph.number_of_nodes(),
            reduce="sum",
        )

        if self.bias is not None:
            rst = rst + self.bias.view(self._num_heads, self._out_feats)
        if self.res_fc is not None:
            rst = rst + self.res_fc(h_dst).view(
                -1, self._num_heads, self._out_feats
            )
        rst = rst.flatten(1) if self._concat_out else rst.mean(dim=1)
        if self.norm is not None:
            rst = self.norm(rst)
        if self.activation:
            rst = self.activation(rst)
        return (rst, attention) if get_attention else rst
