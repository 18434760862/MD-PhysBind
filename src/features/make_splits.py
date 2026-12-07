import csv
from pathlib import Path
import torch
from src.features.prepare_dataset import main as build_dataset

def make_splits(pdb_ids):
    order = torch.randperm(len(pdb_ids), generator=torch.Generator().manual_seed(42))
    n_train = int(0.8 * len(pdb_ids))
    return order[:n_train], order[n_train:]

if __name__ == '__main__':
    base_dir = Path("D:/temp/MD-PhysBind")
    processed_dir = base_dir / "data" / "processed"
    X,Y,X_morgan,pooled_results,samples = build_dataset()
    pdb_ids = [result["pdb_id"] for result in pooled_results]
    # 划分训练集和测试集
    train_idx, test_idx = make_splits(pdb_ids)
    X_train, Y_train = X[train_idx], Y[train_idx]
    X_test, Y_test = X[test_idx], Y[test_idx]
    X_morgan_train, Y_morgan_train = X_morgan[train_idx], Y[train_idx]
    X_morgan_test,Y_morgan_test = X_morgan[test_idx], Y[test_idx]
    X_combined_train = torch.cat([X_train, X_morgan_train], dim=1)
    X_combined_test = torch.cat([X_test, X_morgan_test], dim=1)
    Y_mean = Y_train.mean().expand_as(Y_test)

    # 固定选择1a0q为测试集
    test_mask = []
    for i in pooled_results:
        test_mask.append(i["pdb_id"] == "1a0q")
    test_mask = torch.tensor(test_mask, dtype=torch.bool)
    train_mask = ~test_mask
    X_train = X[train_mask]
    X_test = X[test_mask]
    Y_train = Y[train_mask]
    Y_test = Y[test_mask]
    print(test_mask)

    with open(base_dir / "./data/processed/RF_data_rank.csv","w",encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file,fieldnames=["pdb_id","split"])
        writer.writeheader()
        for idx in train_idx:
            row = {"pdb_id":pooled_results[idx]["pdb_id"],"split":"train"}
            writer.writerow(row)
        for idx in test_idx:
            row = {"pdb_id":pooled_results[idx]["pdb_id"],"split":"test"}
            writer.writerow(row)

