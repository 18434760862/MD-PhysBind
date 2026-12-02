import csv
from pathlib import Path
import numpy as np
from rdkit import Chem
import torch
base_dir = Path("D:/temp/MD-PhysBind")

def read_protein(pdb_path):
    coordinates = []
    residue = []
    atom_lines = []
    with open(pdb_path, encoding="utf-8") as protein_file:
        protein = protein_file.readlines()
        for line in protein:
            if line.startswith("ATOM  "):
                #print(line.rstrip("\n"))
                #break
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                residue_key = (
                    line[21],               #链ID
                    line[22:27].strip(),   #残基序号
                    line[17:20].strip(),  #残基名字
                )
                coordinates.append((x,y,z))
                residue.append(residue_key)
                atom_lines.append(line)
        protein_xyz = np.array(coordinates)
    return protein_xyz,residue,atom_lines

#RDkit 读取SDF配体格式，自动识别位置
def read_ligand(sdf_path):
    supplier = Chem.SDMolSupplier(sdf_path, removeHs=False) #保留原来的H
    ligand = supplier[0]  #第一个分子
    ligand_xyz = ligand.GetConformer().GetPositions()
    atom = []
    ligand_bonds = []
    sources = []
    targets = []
    count = 0
    for i in ligand.GetAtoms():
        atom.append(i.GetSymbol())
    element_to_col = {"C": 0, "N": 1, "O": 2, "H": 3, "P": 4}
    bond_to_col = {"SINGLE":0, "DOUBLE":1, "TRIPLE":2, "AROMATIC":3}
    one_hot = torch.zeros((len(atom), len(element_to_col)))
    #独热编码
    for i in range(len(atom)):
        one_hot[i][element_to_col[atom[i]]] = 1
    #有向边
    for i in ligand.GetBonds():
        bond = [i.GetBeginAtomIdx(),i.GetEndAtomIdx(),str(i.GetBondType())]
        ligand_bonds.append(bond)
    bond_edge_attr = torch.zeros((len(ligand_bonds)*2, len(bond_to_col)),dtype=torch.float32)
    for begin, end, bond_type in ligand_bonds:
        sources.extend([begin,end])
        targets.extend([end,begin])
        bond_edge_attr[count,bond_to_col[bond_type]] = 1
        bond_edge_attr[count+1,bond_to_col[bond_type]] = 1
        count += 2
    bond_edge_index = torch.tensor([sources,targets],dtype=torch.long)
    return ligand_xyz,one_hot,bond_edge_index,bond_edge_attr

def select_pocket(protein_xyz, ligand_xyz, residue, cutoff=5.0):
    displacements = np.subtract(ligand_xyz[:, None, :], protein_xyz[None, :, :])
    distances_matrix = np.linalg.norm(displacements, axis=-1)  # 沿着最后一个维度
    nearest = distances_matrix.min(axis=0)  # 找每个蛋白距离最近的配体的距离
    within_5a = nearest < cutoff  # 只输出布尔值，就是True False
    # nearest_xyz = protein_xyz2[within_5a]  #学习如何使用布尔值，快速做筛选
    count_pair_count = int((distances_matrix < cutoff).sum())  # 统计cutoff以内的接触数
    # 筛选符合条件的位置
    # ligand_idx2, protein_idx2 = torch.where(torch.as_tensor(distances_matrix) < 5.0)
    residue_5a = set()
    for i in np.flatnonzero(within_5a):
        residue_5a.add(residue[i])  # 先通过原子下标找到残基，再用集合去重
    # print(residue_5a)
    # print("5 Å 内的蛋白质原子数", within_5a.sum())
    # print("候选口袋残基数", len(residue_5a))
    pocket_mask = []
    protein_to_pocket = {}
    graph = {}
    for i in residue:
        pocket_mask.append(i in residue_5a)
    pocket_xyz = protein_xyz[pocket_mask]
    for new_idx, old_idx in enumerate(np.flatnonzero(pocket_mask)):  # 位置对应方法
        protein_to_pocket[old_idx] = new_idx
    ligand_idx, protein_idx = np.nonzero(distances_matrix < cutoff)  # 选出cutoff以内的残基和配体编号

    pocket_idx = [protein_to_pocket[old_idx] for old_idx in protein_idx]  # 更新序号
    edge_ligand = ligand_idx + len(pocket_xyz)  # 将配体编号后移，与口袋拼接
    edge_index = np.stack([pocket_idx, edge_ligand])
    node_xyz = np.concatenate([pocket_xyz, ligand_xyz], axis=0)  # 坐标的前后拼接
    src, dst = edge_index
    edge = np.linalg.norm(np.subtract(node_xyz[dst], node_xyz[src]), axis=-1)  # 配体坐标减口袋坐标
    # reference_distance = distances_matrix[ligand_idx,protein_idx] #验证计算正确性
    graph["node_xyz"] = node_xyz
    graph["edge_index"] = edge_index
    graph["edge_distance"] = edge
    return pocket_mask, pocket_xyz, count_pair_count, graph

def to_tensor_sample(sample):
    summary_sample = {}
    summary_sample["pdb_id"] = sample["pdb_id"]
    summary_sample["pk"] = torch.as_tensor(sample["pk"], dtype=torch.float32)
    summary_sample["node_xyz"] = torch.as_tensor(sample["graph"]["node_xyz"], dtype=torch.float32)
    summary_sample["edge_index"] = torch.as_tensor(sample["graph"]["edge_index"], dtype=torch.long)
    summary_sample["edge_distance"] = torch.as_tensor(sample["graph"]["edge_distance"], dtype=torch.float32)
    summary_sample["ligand_x"] = torch.as_tensor(sample["ligand_x"], dtype=torch.float32)
    summary_sample["bond_edge_index"] = torch.as_tensor(sample["bond_edge_index"], dtype=torch.long)
    summary_sample['bond_edge_attr'] = torch.as_tensor(sample["bond_edge_attr"], dtype=torch.float32)
    return summary_sample

def summarize_sample(sample, base_dir, cutoff=5.0):
    dir_pocket = {}
    protein_path = (base_dir / sample["protein_file"]).resolve()
    #print(protein_path, protein_path.is_file())
    ligand_path = (base_dir / sample["ligand_file"]).resolve() #resolve：绝对路径
    #print(ligand_path, ligand_path.is_file())
    protein_xyz,residue,atom_lines = read_protein(protein_path)
    ligand_xyz, ligand_one_hot, bond_edge_index, bond_edge_attr = read_ligand(ligand_path)
    pocket_mask, pocket_xyz, count_pair_count, graph = select_pocket(protein_xyz, ligand_xyz, residue, cutoff=cutoff)
    dir_pocket["pdb_id"] = sample["pdb_id"]
    dir_pocket["pk"] = sample["pk"]
    dir_pocket["pocket_atom_count"] = pocket_xyz.shape[0]
    dir_pocket["count_pair"] = count_pair_count
    dir_pocket["graph"]=graph
    dir_pocket["ligand_x"]=ligand_one_hot
    dir_pocket["bond_edge_index"] = bond_edge_index
    dir_pocket["bond_edge_attr"] = bond_edge_attr
    return dir_pocket

if __name__ == "__main__":
    filename = (base_dir / "./data/raw/example.csv" ).resolve()
    samples=[]
    with open(filename, encoding="utf-8") as file:
        label = csv.DictReader(file)
        for row in label:
            samples2={}
            samples2["pdb_id"]=row["name"]
            samples2["protein_file"] = row["receptor"]
            samples2["ligand_file"] = row["ligand"]
            samples2["pk"] = float(row["pk"])
            samples.append(samples2)
    #未来判断数据的存在情况
    for sample in samples:
        protein_path = base_dir / sample["protein_file"]
        ligand_path = base_dir / sample["ligand_file"]
        print(f"蛋白质{sample['pdb_id']} {protein_path.is_file()} 存在")
        print(f"配体{sample['pdb_id']} {ligand_path.is_file()} 存在")
    valid_samples = []
    for sample in samples:
        protein_path = base_dir / sample["protein_file"]
        ligand_path = base_dir / sample["ligand_file"]
        if protein_path.is_file() and ligand_path.is_file() == True :
            valid_samples.append(sample)

    results = []
    for sample in valid_samples:
        try:
            dir_pocket = summarize_sample(sample, base_dir, cutoff=5.0)
            model_sample = to_tensor_sample(dir_pocket)
            results.append(model_sample)
        except FileNotFoundError as error:
            print(f"跳过 {sample['pdb_id']}，找不到文件 {error.filename}")
            continue

    distance_sum = 0
    max_node = max(result["node_xyz"].shape[0] for result in results)
    mean_distance = torch.zeros(len(results), max_node)
    for i in range(len(results)):
        src, dst = results[i]["edge_index"]
        num_nodes = results[i]["node_xyz"].shape[0]
        contact_num = torch.bincount(dst, minlength=num_nodes)  # 统计每个配体节点周围的边数目
        print(results[i]["pdb_id"], contact_num.shape, contact_num.sum().item())
        #特征1和2：口袋与配体平均接触距离，和平均接触数目
        distance_sum = torch.zeros(num_nodes)
        distance_sum.index_add_(0, dst, results[i]["edge_distance"])  # 距离之和.index_add_
        contact_bool = contact_num > 0
        row = mean_distance[i, :num_nodes]
        row[contact_bool] = distance_sum[contact_bool] / contact_num[contact_bool]
        results[i]["x"] = torch.stack([contact_num, row], dim=1)  # 拼接平均数和平均距离
        #特征2：配体元素的独热编码
        results[i]["ligand_mean_one_hot"] = results[i]["ligand_x"].mean(dim=0)
        #atom_bond_counts 收集每个配体原子节点的有向边的类型和数量
        atom_bond_counts = torch.zeros([results[i]["ligand_x"].size(0), 4])
        atom_bond_counts.index_add_(0, results[i]["bond_edge_index"][1], results[i]["bond_edge_attr"])
        results[i]["atom_bond_counts"] = atom_bond_counts
        results[i]["ligand_feature"] = torch.cat([results[i]["ligand_x"], results[i]["atom_bond_counts"]], dim=1)
        #特征3：口袋节点周围的消息汇聚：收集edge信息
        num_pocket_atoms = num_nodes - results[i]["ligand_feature"].shape[0]
        ligand_idx = dst - num_pocket_atoms  # dst是之前重新编号的成边的配体idx
        contact_ligand_features = results[i]["ligand_feature"][
            ligand_idx]  # results[i]["ligand_feature"]是集合了配体元素和有向边的信息
        contact_pocket_features = torch.zeros([num_pocket_atoms, results[i]["ligand_feature"].shape[1]])
        contact_pocket_features.index_add_(0, src, contact_ligand_features)
        contact_pocket_num = torch.bincount(src, minlength=num_pocket_atoms)
        has_contact = contact_pocket_num > 0
        contact_pocket_mean = torch.zeros_like(contact_pocket_features)
        contact_pocket_mean[has_contact] = (
                    contact_pocket_features[has_contact] / contact_pocket_num[has_contact].unsqueeze(1))
        pocket_graph_feature = contact_pocket_mean[has_contact].mean(dim=0)
        results[i]["pocket_graph_feature"] = pocket_graph_feature

    pooled_results = []
    for result in results:  # 计算平均接触距离和平均接触数（平均池化）
        mask = result["x"][:, 0] > 0
        if mask.any():
            result["graph_feature"] = result["x"][mask].mean(dim=0)
            pooled_results.append(result)
            print(result["pdb_id"], result["graph_feature"], result["graph_feature"].shape)
        else:
            print(f"蛋白质 {result['pdb_id']} 在5A内无接触。")
    if not pooled_results:
        raise ValueError("无可用于训练的复合物")
    X_temp = torch.stack([result["graph_feature"] for result in pooled_results], dim=0)  # stack成机器学习的输入
    Y = torch.stack([result["pk"] for result in pooled_results]).reshape(-1, 1)
    ligand_one_hot = torch.stack([result["ligand_mean_one_hot"] for result in pooled_results])
    pocket_graph_feature = torch.stack([result["pocket_graph_feature"] for result in pooled_results])
    X = torch.concatenate([X_temp, ligand_one_hot, pocket_graph_feature], dim=-1)

    database = []
    for result in pooled_results:
        data_dirc = {}
        data_dirc["pdb_id"] = result["pdb_id"]
        data_dirc["mean_contact_count"] = result["graph_feature"][0].item()
        data_dirc["mean_contact_distance"] = result["graph_feature"][1].item()
        data_dirc["ligand_c_fraction"] = result["ligand_mean_one_hot"][0].item()
        data_dirc["ligand_n_fraction"] = result["ligand_mean_one_hot"][1].item()
        data_dirc["ligand_o_fraction"] = result["ligand_mean_one_hot"][2].item()
        data_dirc["ligand_h_fraction"] = result["ligand_mean_one_hot"][3].item()
        data_dirc["ligand_p_fraction"] = result["ligand_mean_one_hot"][4].item()
        data_dirc["pk"] = float(result["pk"])
        database.append(data_dirc)
    with open(base_dir / "./data/processed/feature.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["pdb_id", "mean_contact_count", "mean_contact_distance",
                                                  "ligand_c_fraction", "ligand_n_fraction", "ligand_o_fraction",
                                                  "ligand_h_fraction", "ligand_p_fraction", "pk"])
        writer.writeheader()
        writer.writerows(database)
    print(f"原始样本 {len(samples)}，文件齐全 {len(valid_samples)}，导出 {len(database)}")