"""
bit_descriptors.py

This module defines functions for computing bit-based molecular descriptors
for downstream analysis.

Author: Juan F. Avellaneda-Tamayo
PhD Student, IPB-Halle, UNAM.
"""
import pandas as pd

def smiles_embedding(smiles_list, model_name, max_length, padding = True, trust_remote_code = True):
    """
    Featurizes a list of SMILES strings using pretrained large larguage models  

    Args:
        smiles_list : list of str
            A list of SMILES strings representing molecular structures.
        model_name : str
            The name of the pre-trained model to use for featurization.
        max_length : int, optional (default=512)
            The maximum length of the tokenized input. Inputs longer than this will be truncate
    padding : bool, optional (default=True)
        Whether to pad the tokenized inputs to the same length. If True, the tokenizer will
        pad the inputs to the maximum sequence length in the batch. 
    trust_remote_code : bool, optional (default=False)
            Whether to trust custom code in the model repository (required for MolFormer).

    Returns:
    --------
    numpy.ndarray
        A 2D NumPy array of shape (number_of_smiles, max_lenth), where each row corresponds to
        the embedding of a SMILES string from the input list.
    """
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code = trust_remote_code)
    model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code = trust_remote_code)
    
    embeddings_cls = []
    
    with torch.no_grad():
        for smiles in tqdm(smiles_list):
            encoded_input = tokenizer(smiles, return_tensors = "pt", padding = padding, truncation = True, max_length = max_length)
            output = model(**encoded_input)
            cls_embedding = output[0][:, 0, :].squeeze().numpy()
            embeddings_cls.append(cls_embedding.tolist())
            
    column_name = model_name.split("/")[-1]
        
    return pd.DataFrame({column_name: embeddings_cls})



def fingerprints_calculation(row, smiles_column = "sugar_removed_curated_smiles"):

    smiles = row[smiles_column] # Extract SMILES from the row
    result = row.to_dict() # Start with the original row data
    
    mol = Chem.MolFromSmiles(smiles, sanitize = True)
    
    result.update({
        "maccs": MACCSkeys.GenMACCSKeys(mol).ToBitString(),
        "morgan2": rdFingerprintGenerator.GetMorganGenerator(radius = 2, fpSize = 1024, includeChirality = True).GetFingerprint(mol).ToBitString(),
        "morgan3": rdFingerprintGenerator.GetMorganGenerator(radius = 3, fpSize = 1024, includeChirality = True).GetFingerprint(mol).ToBitString(),
        "map4c": encode(mol, max_radius = 2, n_permutations = 2048)
    })
    
    return result


# Generate the fingerprints for the DataFrame parallelly through the rows
def fingerprints_dataframe(df, n_jobs = -1):
    results = Parallel(n_jobs = n_jobs)(delayed(fingerprints_calculation)(row) for _, row in df.iterrows())
    
    return pd.DataFrame(results)


### Non saved functions

# def smiles_embedding(smiles_list, model_name, max_length, padding = True, trust_remote_code = True):
#     """
#     Featurizes a list of SMILES strings using pretrained large larguage models  
# 
#     Args:
#         smiles_list : list of str
#             A list of SMILES strings representing molecular structures.
#         model_name : str
#             The name of the pre-trained model to use for featurization.
#         max_length : int, optional (default=512)
#             The maximum length of the tokenized input. Inputs longer than this will be truncate
#     padding : bool, optional (default=True)
#         Whether to pad the tokenized inputs to the same length. If True, the tokenizer will
#         pad the inputs to the maximum sequence length in the batch. 
#     trust_remote_code : bool, optional (default=False)
#             Whether to trust custom code in the model repository (required for MolFormer).
# 
#     Returns:
#     --------
#     numpy.ndarray
#         A 2D NumPy array of shape (number_of_smiles, max_lenth), where each row corresponds to
#         the embedding of a SMILES string from the input list.
#     """
#     
#     tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code = trust_remote_code)
#     model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code = trust_remote_code)
#     
#     embeddings_cls = []
#     
#     with torch.no_grad():
#         for smiles in tqdm(smiles_list):
#             encoded_input = tokenizer(smiles, return_tensors = "pt", padding = padding, truncation = True, max_length = max_length)
#             output = model(**encoded_input)
#             cls_embedding = output[0][:, 0, :].squeeze().numpy()
#             embeddings_cls.append(cls_embedding.tolist())
#             
#     column_name = model_name.split("/")[-1]
#         
#     return pd.DataFrame({column_name: embeddings_cls})
# 
# cubannpdb_descriptors_2 = pd.concat([cubannpdb_descriptors_1,
#                                     smiles_embedding(cubannpdb_descriptors_1["sugar_removed_curated_smiles"].tolist(),
#                                                     model_name = "seyonec/ChemBERTa-zinc-base-v1", max_length = 767),
#                                     smiles_embedding(cubannpdb_descriptors_1["sugar_removed_curated_smiles"].tolist(),
#                                                     model_name = "DeepChem/ChemBERTa-77M-MTR", max_length = 600),
#                                     smiles_embedding(cubannpdb_descriptors_1["sugar_removed_curated_smiles"].tolist(),
#                                                     model_name = "ibm/MolFormer-XL-both-10pct", max_length = 2362),
#                                     smiles_embedding(cubannpdb_descriptors_1["sugar_removed_curated_smiles"].tolist(),
#                                                     model_name = "ibm/MolFormer-XL-both-10pct", max_length = 2362)
#                                     ], axis = 1)
# 
# def fingerprints_calculation(row, smiles_column = "sugar_removed_curated_smiles"):
# 
#     smiles = row[smiles_column] # Extract SMILES from the row
#     result = row.to_dict() # Start with the original row data
#     
#     mol = Chem.MolFromSmiles(smiles, sanitize = True)
#     
#     result.update({
#         "maccs": MACCSkeys.GenMACCSKeys(mol).ToBitString(),
#         "morgan2": rdFingerprintGenerator.GetMorganGenerator(radius = 2, fpSize = 1024, includeChirality = True).GetFingerprint(mol).ToBitString(),
#         "morgan3": rdFingerprintGenerator.GetMorganGenerator(radius = 3, fpSize = 1024, includeChirality = True).GetFingerprint(mol).ToBitString(),
#         "map4c": encode(mol, max_radius = 2, n_permutations = 2048)
#     })
#     
#     return result
# 
# # Generate the fingerprints for the DataFrame parallelly through the rows
# def fingerprints_dataframe(df, n_jobs = -1):
#     results = Parallel(n_jobs = n_jobs)(delayed(fingerprints_calculation)(row) for _, row in df.iterrows())
#     
#     return pd.DataFrame(results)