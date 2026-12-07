import torch
class Self_attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.Q_proj = torch.nn.Linear(11,4)
        self.K_proj = torch.nn.Linear(11, 4)
        self.V_proj = torch.nn.Linear(11, 4)
        self.distance_proj = torch.nn.Linear(4, 1, bias=False)
        self.virtual_q = torch.nn.Parameter(torch.full((1, 4), 0.1))
        self.regressor = torch.nn.Linear(4, 1)

    def forward(self,x,edge_index,contact_edge_index,contact_edge_attr,node_xyz):
        Q = self.Q_proj(x)
        K = self.K_proj(x)
        V = self.V_proj(x)
        scores = (Q @ K.T) / (K.shape[1] ** 0.5)
        src, dst = edge_index
        allowed = torch.eye(x.shape[0], dtype=torch.bool, device=x.device)
        allowed[dst, src] = True
        scores_mask = scores.masked_fill(~allowed, float("-inf"))
        # 特征间相关性矩阵
        weights = torch.softmax(scores_mask, dim=1)  # dim=1是指列变化，行固定，即每次处理[0,:] [1,:] 也就是按照行归一化
        outs = weights @ V
        # 找到两跳邻居，并加入注意力分数中
        adj = allowed.clone()
        adj.fill_diagonal_(False)  # 关闭对角的自相关
        adj_float = adj.float()
        two_step_paths = adj_float @ adj_float  # 矩阵相乘时，只有共存一个点的时候矩阵乘积会保留，可以测试
        is_two_step = two_step_paths > 0  # 布尔值获取存在两条的情况：两条矩阵中去掉自身和单跳
        two_hop = is_two_step & ~allowed
        allowed_up_to_two = allowed | two_hop  # 并集，将一跳和双跳合并
        scores_two_step = torch.where(two_hop, scores - 1, scores)  # 保留双跳处分数，但双跳偏好性低
        scores_two_step_mask = scores_two_step.masked_fill(~allowed_up_to_two, float("-inf"))
        # 特征间相关性矩阵
        weights_two_step = torch.softmax(scores_two_step_mask, dim=1)  # dim=1是指列变化，行固定，即每次处理[0,:] [1,:] 也就是按照行归一化
        outs_two_step = weights_two_step @ V

        #三维距离编码:通过高斯函数，将原本不连续的距离转化为连续矩阵
        distances = contact_edge_attr
        centers = distances.new_tensor([2., 3., 4., 5.])
        delta = distances - centers
        gaussian = torch.exp(-delta.square())
        distance_bias = self.distance_proj(gaussian)  # 执行多次采取上述执行后的初始化参数，只要上边不重复执行就不会初始化信息
        scores_with_distance = scores_two_step.clone()
        contact_src, contact_dst = contact_edge_index
        scores_with_distance[contact_src, contact_dst] += distance_bias.squeeze(-1)
        scores_with_distance[contact_dst, contact_src] += distance_bias.squeeze(-1)
        scores_with_distance_mask = scores_with_distance.masked_fill(~allowed_up_to_two, float("-inf"))
        weight_distance = torch.softmax(scores_with_distance_mask, dim=1)
        out_distance = weight_distance @ V

        ##将角度编码加入注意力分数中
        xyz = node_xyz
        angle_feature = torch.zeros_like(scores_with_distance)
        for a, c in two_hop.nonzero():
            middle_atoms = (adj[a, :] & adj[:, c]).nonzero(as_tuple=True)[0]
            cos_values = []
            for b in middle_atoms:
                v1 = xyz[a] - xyz[b]
                v2 = xyz[c] - xyz[b]
                cos_theta = torch.dot(v2, v1) / (v1.norm() * v2.norm())
                # theta = torch.acos(cos_theta).clamp(-1,1)  #clamp控制cos值在-1,1区间内
                cos_values.append(cos_theta.clamp(-1, 1))
            angle_feature[a, c] = torch.stack(cos_values).mean()
        scores_with_angle = scores_with_distance.clone()
        scores_with_angle += 0.5 * angle_feature  # 这个分数包含了特征间计算，三位距离，角度编码
        scores_with_angle_mask = scores_with_angle.masked_fill(~allowed_up_to_two, float("-inf"))
        weight_angle = torch.softmax(scores_with_angle_mask, dim=1)
        out_angle = weight_angle @ V

        #虚拟节点
        Q_vir = self.virtual_q
        K_vir = out_angle
        V_vir = out_angle
        score = Q_vir @ K_vir.T / (K_vir.shape[1] ** 0.5)
        weight = torch.softmax(score, dim=1)
        out = weight @ V_vir
        regressor = self.regressor(out)
        return regressor


