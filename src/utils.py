import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem import MACCSkeys

def load_smiles(file_path):
    """
    Takes as input a .csv or .smi file and returns a list of RDKit molecules.
    """
    mols = []
    
    # csv file handling
    if file_path.lower().endswith(".csv"):
        df = pd.read_csv(file_path)
        
        # extract smiles column
        smiles_col = None
        for col in df.columns:
            if isinstance(col, str) and "smiles" in col.lower():
                smiles_col = col
                break
                
        if smiles_col is None:
            print(f"Error: Could not find a 'smiles' column in {file_path}")
            return []
            
        smiles_list = df[smiles_col].dropna().astype(str).tolist()
        
    # handling .smi files (txt should also work)
    else:
        df = pd.read_csv(file_path, header=None, names=["smiles"])
        smiles_list = df["smiles"].dropna().astype(str).tolist()
        
    for smi in smiles_list:
        # remove white spaces, sometimes breaks RDKit
        mol = Chem.MolFromSmiles(smi.strip())
        if mol is not None:
            mols.append(mol)
            
    return mols

def generate_fingerprints(mols, fp_type="maccs"):
    """
    Given a set of molecules, generates the fingerprints
    """
    fps = []
    
    for mol in mols:
        if fp_type == "mqn":
            # 42 integer counts describing the molecule globally
            arr = np.array(rdMolDescriptors.MQNs_(mol))
            
        elif fp_type == "descriptors":
            # based on physicochemical properties
            res = []
            for name, func in Descriptors._descList:
                try:
                    res.append(func(mol))
                except:
                    res.append(0.0)
            # replace nans with 0 to avoid crashing
            arr = np.nan_to_num(np.array(res))
            
        elif fp_type == "morgan_counts":
            # Count-based Morgan fingeprints
            fp = rdMolDescriptors.GetHashedMorganFingerprint(mol, radius=2, nFolded=64)
            arr = np.zeros((1,))
            Chem.DataStructs.ConvertToNumpyArray(fp, arr)
            
        elif fp_type == "maccs":
            fp = MACCSkeys.GenMACCSKeys(mol)
            arr = np.zeros((1,))
            Chem.DataStructs.ConvertToNumpyArray(fp, arr)
        else:
            raise ValueError(f"Feature type {fp_type} is not supported.")
            
        fps.append(arr)
        
    return np.array(fps)

def generate_faiss_vectors(mols, fp_type="maccs"):
    """
    Wrapper to generate features as float32 for FAISS indexing.
    """
    fps = generate_fingerprints(mols, fp_type=fp_type)
    return np.array(fps, dtype=np.float32)