from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupShuffleSplit
from Bio.Align import PairwiseAligner

#读取配体结构输出SMILES
def get_scaffold(ligand_path):
    supplier = Chem.SDMolSupplier(str(ligand_path), removeHs=False)
    mol = next(iter(supplier),None)
    if mol is None:
        raise ValueError(f"无法读取配体{str(ligand_path)}")
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
#读取两段氨基酸序列，计算相似度
def sequence_identity(aligner, seq_a, seq_b):
    alignment = aligner.align(seq_a, seq_b)[0]
    matches = sum(
        a == b and a not in "-X"
        for a, b in zip(alignment[0], alignment[1])
    )
    return matches / alignment.length

if __name__ == "__main__":
    aligner = PairwiseAligner()
    # 全局对比，两条链从头到尾都纳入对齐
    aligner.mode = "global"
    # 氨基酸相同 +1
    aligner.match_score = 1
    # 氨基酸不同 -1
    aligner.mismatch_score = -1
    # 开一个缺口 -2
    aligner.open_gap_score = -2
    # 沿着同一段缺口 -0.5
    aligner.extend_gap_score = -0.5




