import csv
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import torch

def read_protein(pdb_path):
    coordinates = []
    residue = []
    atom_lines = []
    elements = []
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
                element = line[76:78].strip()
                coordinates.append((x,y,z))
                residue.append(residue_key)
                atom_lines.append(line)
                elements.append(element)
        protein_xyz = np.array(coordinates)
    return protein_xyz,residue,atom_lines,elements


# RDkit 读取SDF配体格式，自动识别位置
def read_ligand(sdf_path):
    supplier = Chem.SDMolSupplier(sdf_path, removeHs=False)  # 保留原来的H
    ligand = supplier[0]  # 第一个分子
    if ligand is None:
        raise ValueError(f"RDKit 无法读取 SDF 中的第一个分子：{sdf_path}")
    ligand_xyz = ligand.GetConformer().GetPositions()
    atom = []
    ligand_bonds = []
    sources = []
    targets = []
    count = 0
    for i in ligand.GetAtoms():
        atom.append(i.GetSymbol())
    element_to_col = {"C": 0, "N": 1, "O": 2, "H": 3, "P": 4, "S": 5, "Br": 6, "F": 7, "Cl": 8, "I": 9}
    bond_to_col = {"SINGLE": 0, "DOUBLE": 1, "TRIPLE": 2, "AROMATIC": 3}
    one_hot = torch.zeros((len(atom), len(element_to_col)))
    # 独热编码
    for i in range(len(atom)):
        one_hot[i][element_to_col[atom[i]]] = 1
    # 配体化学键计算
    for i in ligand.GetBonds():
        bond = [i.GetBeginAtomIdx(), i.GetEndAtomIdx(), str(i.GetBondType())]
        ligand_bonds.append(bond)
    bond_edge_attr = torch.zeros((len(ligand_bonds) * 2, len(bond_to_col)), dtype=torch.float32)
    for begin, end, bond_type in ligand_bonds:
        sources.extend([begin, end])
        targets.extend([end, begin])
        bond_edge_attr[count, bond_to_col[bond_type]] = 1
        bond_edge_attr[count + 1, bond_to_col[bond_type]] = 1
        count += 2
    bond_edge_index = torch.tensor([sources, targets], dtype=torch.long)

    # Morgan fingerprint
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = generator.GetFingerprint(Chem.RemoveHs(ligand))
    # print(fp.GetNumBits(),fp.GetNumOnBits())
    ligand_morgan_fp = torch.tensor(fp, dtype=torch.float32)
    return ligand_xyz, one_hot, bond_edge_index, bond_edge_attr, ligand_morgan_fp

def select_pocket(protein_xyz, ligand_xyz, elements, residue, cutoff=5.0):
    displacements = np.subtract(ligand_xyz[:, None, :],protein_xyz[None, :, :])
    distances_matrix = np.linalg.norm(displacements,axis=-1)   #沿着最后一个维度
    nearest = distances_matrix.min(axis=0)  #找每个蛋白距离最近的配体的距离
    within_5a = nearest < cutoff #只输出布尔值，就是True False
    #nearest_xyz = protein_xyz2[within_5a]  #学习如何使用布尔值，快速做筛选
    count_pair_count = int((distances_matrix < cutoff).sum())     #统计cutoff以内的距离矩阵
    if count_pair_count == 0 :
        raise ValueError(f"在当前cutoff={cutoff}内没有蛋白-配体接触")
    #筛选符合条件的位置
    #ligand_idx2, protein_idx2 = torch.where(torch.as_tensor(distances_matrix) < 5.0)
    residue_5a = set()
    for i in np.flatnonzero(within_5a):
        residue_5a.add(residue[i])   #先通过原子下标找到残基，再用集合去重
    #print(residue_5a)
    #print("5 Å 内的蛋白质原子数", within_5a.sum())
    #print("候选口袋残基数", len(residue_5a))
    pocket_mask = []
    protein_to_pocket = {}
    graph = {}
    for i in residue:
        pocket_mask.append(i in residue_5a)
    pocket_xyz = protein_xyz[pocket_mask]
    pocket_elements = np.asarray(elements)[pocket_mask]
    #print(np.unique(pocket_elements, return_counts=True))
    element_to_col = {"C": 0, "N": 1, "O": 2, "H": 3, "P": 4, "S": 5, "Br":6, "F":7, "Cl": 8, "I":9 }
    pocket_one_hot = torch.zeros((len(pocket_elements), len(element_to_col)))
    for i, element in enumerate(pocket_elements):
        if element not in element_to_col:
            raise ValueError(f"口袋原子下标 {i} 的元素无法编码：{element!r}")
        pocket_one_hot[i][element_to_col[pocket_elements[i]]] = 1
    for new_idx, old_idx in enumerate(np.flatnonzero(pocket_mask)):  #位置对应方法
        protein_to_pocket[old_idx] = new_idx
    ligand_idx, protein_idx = np.nonzero(distances_matrix < cutoff)  #选出cutoff以内的残基和配体编号
    pocket_idx = [protein_to_pocket[old_idx] for old_idx in protein_idx] #更新序号
    edge_ligand = ligand_idx + len(pocket_xyz)   #将配体编号后移，与口袋拼接
    edge_index = np.stack([pocket_idx, edge_ligand])
    node_xyz = np.concatenate([pocket_xyz, ligand_xyz],axis=0)  #坐标的前后拼接
    src,dst = edge_index
    edge = np.linalg.norm(np.subtract(node_xyz[dst],node_xyz[src]),axis=-1)  #配体坐标减口袋坐标
    #reference_distance = distances_matrix[ligand_idx,protein_idx] #验证计算正确性
    graph["node_xyz"] = node_xyz
    graph["edge_index"] = edge_index
    graph["edge_distance"] = edge
    graph["pocket_elements"] = pocket_elements
    graph["pocket_x"] = pocket_one_hot
    #assert np.isclose(edge, reference_distance)
    #assert np.allclose(edge,reference_distance)
    #print(distances_matrix[ligand_idx, protein_idx])
    #print(distances_matrix[ligand_idx,protein_idx].shape)
    return pocket_mask, pocket_xyz, count_pair_count,graph

def to_tensor_sample(sample):
    summary_sample = {}
    summary_sample["pdb_id"] = sample["pdb_id"]
    summary_sample["pk"] = torch.as_tensor(sample["pk"], dtype=torch.float32)
    summary_sample["node_xyz"] = torch.as_tensor(sample["graph"]["node_xyz"], dtype=torch.float32)
    summary_sample["edge_index"] = torch.as_tensor(sample["graph"]["edge_index"], dtype=torch.long)
    summary_sample["edge_distance"] = torch.as_tensor(sample["graph"]["edge_distance"], dtype=torch.float32)
    summary_sample["contact_edge_attr"] = summary_sample["edge_distance"].unsqueeze(1)
    summary_sample["node_x"] = torch.as_tensor(sample["node_x"], dtype=torch.float32)
    #print(summary_sample["edge_distance"].unsqueeze(1).shape,summary_sample["edge_index"].shape)
    summary_sample["ligand_x"] = torch.as_tensor(sample["ligand_x"], dtype=torch.float32)
    summary_sample["bond_edge_index"] = torch.as_tensor(sample["bond_edge_index"], dtype=torch.long)
    summary_sample['bond_edge_attr'] = torch.as_tensor(sample["bond_edge_attr"], dtype=torch.float32)
    summary_sample['ligand_morgan_fp'] = torch.as_tensor(sample["ligand_morgan_fp"], dtype=torch.float32)
    return summary_sample

def summarize_sample(sample, base_dir, cutoff=5.0):
    dir_pocket = {}
    protein_path = (base_dir / sample["protein_file"]).resolve()
    #print(protein_path, protein_path.is_file())
    ligand_path = (base_dir / sample["ligand_file"]).resolve() #resolve：绝对路径
    #print(ligand_path, ligand_path.is_file())
    protein_xyz,residue,atom_lines, elements = read_protein(protein_path)
    ligand_xyz, ligand_one_hot, bond_edge_index, bond_edge_attr,ligand_morgan_fp = read_ligand(ligand_path)
    pocket_mask, pocket_xyz, count_pair_count, graph = select_pocket(protein_xyz, ligand_xyz, elements, residue, cutoff=cutoff)
    node_element_x = torch.concatenate([graph["pocket_x"],ligand_one_hot])
    num_pocket_atoms = graph["pocket_x"].shape[0]
    is_ligand = torch.zeros((node_element_x.shape[0],1))
    is_ligand[num_pocket_atoms:] = 1
    dir_pocket["node_x"] = torch.concatenate([node_element_x,is_ligand],dim=1)
    dir_pocket["pdb_id"] = sample["pdb_id"]
    dir_pocket["pk"] = sample["pk"]
    dir_pocket["pocket_atom_count"] = pocket_xyz.shape[0]
    dir_pocket["count_pair"] = count_pair_count
    dir_pocket["graph"]=graph
    dir_pocket["ligand_x"]=ligand_one_hot
    dir_pocket["bond_edge_index"] = bond_edge_index
    dir_pocket["bond_edge_attr"] = bond_edge_attr
    dir_pocket["ligand_morgan_fp"] = ligand_morgan_fp
    dir_pocket["node_element_x"] = node_element_x
    return dir_pocket

