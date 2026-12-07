import csv
from pathlib import Path
import torch
import random
import sys
from src.features.Structure import summarize_sample, to_tensor_sample,read_ligand,read_protein,select_pocket

#filename = (base_dir / "./data/raw/example.csv" ).resolve()
#samples=[]
#with open(filename, encoding="utf-8") as file:
#    label = csv.DictReader(file)
#    for row in label:
#        samples2={}
#        samples2["pdb_id"]=row["name"]
#        samples2["protein_file"] = row["receptor"]
#        samples2["ligand_file"] = row["ligand"]
#        samples2["pk"] = float(row["pk"])
#        samples.append(samples2)
def main():
    base_dir = Path("D:/temp/MD-PhysBind")
    (base_dir / "data" / "processed").mkdir(parents=True, exist_ok=True)
    refined_dir = Path("data/raw/PDBbind_v2020_refined/refined-set")
    index_path = base_dir / refined_dir / "index" / "INDEX_refined_data.2020"
    samples=[]
    with index_path.open(encoding="utf-8") as file:
        label = file.readlines()
        for line in label:
            fields = line.split()
            if len(fields) >= 5 and not fields[0].startswith("#") and fields[4].startswith("Kd="):
                samples2={}
                samples2["pdb_id"]=fields[0]
                samples2["pk"]=float(fields[3])
                samples2["affinity_raw"] = fields[4]
                sample_dir = refined_dir / samples2["pdb_id"]
                samples2["protein_file"] = sample_dir / f"{samples2['pdb_id']}_protein.pdb"
                samples2["ligand_file"] = sample_dir / f"{samples2['pdb_id']}_ligand.sdf"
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

    random.Random(42).shuffle(valid_samples)
    results = []
    failed_samples = []
    for sample in valid_samples:
        try:
            dir_pocket = summarize_sample(sample, base_dir, cutoff=5.0)
            model_sample = to_tensor_sample(dir_pocket)
            model_sample["affinity_raw"] = sample["affinity_raw"]
            results.append(model_sample)
            if len(results) == 50:
                break
        except (FileNotFoundError,ValueError) as error:
            failed_samples.append({"pdb_id": sample["pdb_id"],"reason": str(error),})
            print(f"跳过 {sample['pdb_id']}，{error}")
            continue
    #print(results[0]["pdb_id"],results[0]["pk"])
    #print(results[0]["edge_index"].shape,results[0]["edge_index"].dtype)
    #print(results[0]["edge_distance"].shape,results[0]["edge_distance"].dtype)
    #print(results[0]["node_xyz"].shape,results[0]["node_xyz"].dtype)
    with open(base_dir / "./data/processed/failed_samples.csv", "w",encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["pdb_id", "reason"])
        writer.writeheader()
        writer.writerows(failed_samples)
    if not results:
        raise ValueError("没有成功构图的样本，请查看 failed_samples.csv")

    distance_sum = 0
    max_node = max(result["node_xyz"].shape[0] for result in results)
    mean_distance = torch.zeros(len(results),max_node)
    for i in range(len(results)):
        src,dst=results[i]["edge_index"]
        num_nodes = results[i]["node_xyz"].shape[0]
        contact_num = torch.bincount(dst,minlength=num_nodes)     #统计每个配体节点周围的边数目
        print(results[i]["pdb_id"], contact_num.shape, contact_num.sum().item())
        distance_sum = torch.zeros(num_nodes)
        distance_sum.index_add_(0, dst, results[i]["edge_distance"])   #距离之和.index_add_
        contact_bool = contact_num > 0
        row = mean_distance[i,:num_nodes]
        row[contact_bool] = distance_sum[contact_bool]/contact_num[contact_bool]
        results[i]["x"] = torch.stack([contact_num,row],dim=1)    #拼接平均数和平均距离
        results[i]["ligand_mean_one_hot"] = results[i]["ligand_x"].mean(dim=0)
        #atom_bond_counts 收集每个配体原子节点的有向边的类型和数量
        atom_bond_counts = torch.zeros([results[i]["ligand_x"].size(0),4])
        atom_bond_counts.index_add_(0,results[i]["bond_edge_index"][1],results[i]["bond_edge_attr"])
        results[i]["atom_bond_counts"] = atom_bond_counts
        results[i]["ligand_feature"] = torch.cat([results[i]["ligand_x"],results[i]["atom_bond_counts"]],dim=1)
        num_pocket_atoms = num_nodes - results[i]["ligand_feature"].shape[0]
        ligand_idx = dst - num_pocket_atoms  #dst是之前重新编号的成边的配体idx
        contact_ligand_features = results[i]["ligand_feature"][ligand_idx] #results[i]["ligand_feature"]是集合了配体元素和有向边的信息
        contact_pocket_features = torch.zeros([num_pocket_atoms,results[i]["ligand_feature"].shape[1]])
        contact_pocket_features.index_add_(0,src,contact_ligand_features)
        contact_pocket_num = torch.bincount(src,minlength=num_pocket_atoms)
        has_contact = contact_pocket_num > 0
        contact_pocket_mean = torch.zeros_like(contact_pocket_features)
        contact_pocket_mean[has_contact] = (contact_pocket_features[has_contact]/contact_pocket_num[has_contact].unsqueeze(1))
        pocket_graph_feature = contact_pocket_mean[has_contact].mean(dim=0)
        results[i]["pocket_graph_feature"]=pocket_graph_feature

    pooled_results = []
    for result in results:                                   #计算平均接触距离和平均接触数（平均池化）
        mask = result["x"][:,0] >0
        if mask.any():
            result["graph_feature"] = result["x"][mask].mean(dim=0)
            pooled_results.append(result)
            print(result["pdb_id"], result["graph_feature"], result["graph_feature"].shape)
        else:
            print(f"蛋白质 {result['pdb_id']} 在5A内无接触。")
    if not pooled_results:
        raise ValueError("无可用于训练的复合物")

    X_temp = torch.stack([result["graph_feature"] for result in pooled_results],dim=0)  #stack成机器学习的输入
    Y = torch.stack([result["pk"] for result in pooled_results]).reshape(-1,1)
    ligand_one_hot = torch.stack([result["ligand_mean_one_hot"] for result in pooled_results])
    pocket_graph_feature = torch.stack([result["pocket_graph_feature"] for result in pooled_results])
    X = torch.concatenate([X_temp,ligand_one_hot,pocket_graph_feature],dim=-1)
    X_morgan = torch.stack([result["ligand_morgan_fp"] for result in pooled_results],dim=0)

    graph_rows = []
    for result in pooled_results:
        graph_path = base_dir / "./data/processed" / f"{result['pdb_id']}.pt"
        torch.save(result, graph_path)
        graph_rows.append({
            "pdb_id": result["pdb_id"],
            "graph_file": graph_path.name,
            "num_nodes": result["node_x"].shape[0],
            "num_contact_edges": result["edge_index"].shape[1],
            "pk": float(result["pk"]),
        })

    with open(base_dir / "./data/processed/graph_path_name.csv","w",encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["pdb_id","graph_file","num_nodes","num_contact_edges","pk"])
        writer.writeheader()
        writer.writerows(graph_rows)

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
        data_dirc["ligand_s_fraction"] = result["ligand_mean_one_hot"][5].item()
        data_dirc["ligand_br_fraction"] = result["ligand_mean_one_hot"][6].item()
        data_dirc["ligand_f_fraction"] = result["ligand_mean_one_hot"][7].item()
        data_dirc["ligand_cl_fraction"] = result["ligand_mean_one_hot"][8].item()
        data_dirc["ligand_i_fraction"] = result["ligand_mean_one_hot"][9].item()
        data_dirc["ligand_c_percent"] = result["pocket_graph_feature"][0].item()
        data_dirc["ligand_n_percent"] = result["pocket_graph_feature"][1].item()
        data_dirc["ligand_o_percent"] = result["pocket_graph_feature"][2].item()
        data_dirc["ligand_h_percent"] = result["pocket_graph_feature"][3].item()
        data_dirc["ligand_p_percent"] = result["pocket_graph_feature"][4].item()
        data_dirc["ligand_s_percent"] = result["pocket_graph_feature"][5].item()
        data_dirc["ligand_br_percent"] = result["pocket_graph_feature"][6].item()
        data_dirc["ligand_f_percent"] = result["pocket_graph_feature"][7].item()
        data_dirc["ligand_cl_percent"] = result["pocket_graph_feature"][8].item()
        data_dirc["ligand_i_percent"] = result["pocket_graph_feature"][9].item()
        data_dirc["ligand_single_percent"] = result["pocket_graph_feature"][10].item()
        data_dirc["ligand_double_percent"] = result["pocket_graph_feature"][11].item()
        data_dirc["ligand_triple_percent"] = result["pocket_graph_feature"][12].item()
        data_dirc["ligand_aromatic_percent"] = result["pocket_graph_feature"][13].item()
        data_dirc["pk"] = float(result["pk"])
        database.append(data_dirc)
    with open(base_dir / "./data/processed/feature.csv", "w",encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["pdb_id", "mean_contact_count", "mean_contact_distance","ligand_c_fraction","ligand_n_fraction","ligand_o_fraction","ligand_h_fraction","ligand_p_fraction","ligand_s_fraction","ligand_br_fraction","ligand_f_fraction","ligand_cl_fraction","ligand_i_fraction","ligand_c_percent","ligand_n_percent","ligand_o_percent","ligand_h_percent","ligand_p_percent","ligand_s_percent","ligand_br_percent","ligand_f_percent","ligand_cl_percent","ligand_i_percent","ligand_single_percent","ligand_double_percent","ligand_triple_percent","ligand_aromatic_percent","pk"])
        writer.writeheader()
        writer.writerows(database)
    print(f"原始样本 {len(samples)}，文件齐全 {len(valid_samples)}，导出 {len(database)}")
    return X,Y,X_morgan,pooled_results,samples

if __name__ == "__main__":
    X,Y,X_morgan,pooled_results,samples=main()
    base_dir = Path("D:/temp/MD-PhysBind")
    filename = (base_dir / "./data/raw/example.csv").resolve()
    samples = []
    with open(filename, encoding="utf-8") as file:
        label = csv.DictReader(file)
        for row in label:
            samples2 = {}
            samples2["pdb_id"] = row["name"]
            samples2["protein_file"] = row["receptor"]
            samples2["ligand_file"] = row["ligand"]
            samples2["pk"] = float(row["pk"])
            samples.append(samples2)

    results = []
    for sample in samples:
        try:
            dir_pocket = summarize_sample(sample, base_dir, cutoff=5.0)
            results.append(dir_pocket)
        except FileNotFoundError as error:
            print(f"跳过 {sample['pdb_id']}，找不到文件 {error.filename}")
            continue
    # print(results)
    #with open(base_dir / "./data/processed/example_summary.csv", 'w', encoding="utf-8", newline="") as file:
        #writer = csv.DictWriter(file,fieldnames=[])
        #writer.writeheader()
        #writer.writerows(results)

    written_count = 0
    protein_path = (base_dir / sample["protein_file"]).resolve()
    ligand_path = (base_dir / sample["ligand_file"]).resolve()
    protein_xyz, residue, atom_lines, elements = read_protein(protein_path)
    ligand_xyz = read_ligand(ligand_path)
    pocket_mask, pocket_xyz = select_pocket(protein_xyz, ligand_xyz, residue, cutoff=5.0)
    with open(base_dir / "./data/processed/2v7a_protein_pocket.pdb", 'w', encoding="utf-8") as outfile:
        for atom_line, key in zip(atom_lines, pocket_mask):
            if key:
                outfile.write(atom_line)
                written_count += 1
    count = 0
    with open(base_dir / "./data/processed/2v7a_protein_pocket.pdb", 'r', encoding="utf-8") as infile:
        test = infile.readlines()
        for line in test:
            if line.startswith("ATOM  "):
                count += 1
    print("文件中的ATOM行数", count)
    print("写入的 ATOM 行数", written_count)
    print("口袋原子数", pocket_xyz.shape[0])

    test = []
    for i in range(4, 7):
        pocket_mask, pocket_xyz = select_pocket(protein_xyz, ligand_xyz, residue, cutoff=i)
        test.append(sum(pocket_mask))
    print(test)
    assert test[0] <= test[1] <= test[2], f"口袋原子数应保持不变或增加，实际为 {test}"