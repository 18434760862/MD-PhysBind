import csv
import math
from sklearn.preprocessing import StandardScaler

def kd_nm_to_pkd(kd_nm):
    kd_m = kd_nm * 1e-9
    pkd = -math.log10(kd_m)
    return pkd
kd_nm = 100
pkd = kd_nm_to_pkd(kd_nm)
sample = {
    "pdb_id": "demo02",
    "protein_file": "demo02_protein.pdb",
    "ligand_file": "demo02_ligand.sdf",
    "pkd": pkd,
}
print(sample)

structures = {
    "demo01":{
        "protein_file": "demo01_protein.pdb",
        "ligand_file": "demo01_ligand.sdf",
    },
    "demo02":{
        "protein_file": "demo02_protein.pdb",
        "ligand_file": "demo02_ligand.sdf",
    },
}
kd_by_id = {"demo02": 100, "demo01": 1000} #单位为nM
samples = []
for id in kd_by_id:
    samples2 = {}
    samples2["pdb_id"] = id
    samples2["protein_file"] = structures[id]["protein_file"]
    samples2["ligand_file"] = structures[id]["ligand_file"]
    pkd = kd_nm_to_pkd(kd_by_id[id])
    samples2["pkd"] = pkd
    samples.append(samples2)
print(samples)