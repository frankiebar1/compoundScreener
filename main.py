import os
import argparse
import numpy as np
import pandas as pd
from rdkit import Chem
import faiss
import time

# Place this at the start of your main() function
start_time = time.perf_counter()

from src.utils import load_smiles, generate_fingerprints, generate_faiss_vectors
from src.model import train_classifier, predict_scores

def parse_arguments():
    parser = argparse.ArgumentParser(description="Supervised Virtual Screening Ranker")
    parser.add_argument("-a", "--actives", required=True, help="Path to known actives")
    parser.add_argument("-i", "--inactives", required=True, help="Path to known inactives/background")
    parser.add_argument("-l", "--library", required=True, help="Path to screening library file or folder")
    parser.add_argument("-fp", "--fingerprint", choices=["mqn", "descriptors", "morgan_counts", "maccs", "morgan"], default="maccs")
    parser.add_argument("-k", "--top_k", type=int, default=20, help="Number of top scoring hits to return")
    parser.add_argument("-m", "--max_compounds", type=int, default=None, help="Stop screening after this many compounds")
    parser.add_argument("-o", "--output", required=True, help="Output CSV file")
    return parser.parse_args()

def stream_library_batches(file_path, batch_size=50000):
    """
    Reads massive files line-by-line and yields manageable batches
    """
    mols = []
    smiles_list = []
    
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.lower().startswith('smiles'): 
                continue 
            
            smi = line.split(',')[0].split()[0] 
            mol = Chem.MolFromSmiles(smi)
            
            if mol:
                mols.append(mol)
                smiles_list.append(smi)
            
            if len(mols) >= batch_size:
                yield mols, smiles_list
                mols = []
                smiles_list = []
                
    if mols:
        yield mols, smiles_list

def main():
    args = parse_arguments()

    print("Loading training data")
    active_mols = load_smiles(args.actives)
    inactive_mols = load_smiles(args.inactives)

    print(f"Generating {args.fingerprint.upper()} features")
    X_active = generate_fingerprints(active_mols, fp_type=args.fingerprint)
    X_inactive = generate_fingerprints(inactive_mols, fp_type=args.fingerprint)

    # Stack arrays and create labels
    X_train = np.vstack((X_active, X_inactive))
    y_train = np.concatenate((np.ones(len(X_active)), np.zeros(len(X_inactive))))

    print("Training the Random Forest Classifier")
    model = train_classifier(X_train, y_train)

    # ==========================================
    # FAISS PRE-FILTER SETUP
    # ==========================================
    print("Setting up FAISS pre-filter...")
    dimension = X_train.shape[1] 
    
    # Initialize L2 distance index
    index = faiss.IndexFlatL2(dimension)
    
    # Load actives into the index
    active_vectors = generate_faiss_vectors(active_mols, fp_type=args.fingerprint)
    index.add(active_vectors)
    
    # Threshold for L2 distance (adjust based on empirical testing)
    distance_threshold = 15.0 
    # ==========================================

    print("Screening library")
    
    total_screened = 0
    total_passed_filter = 0
    sum_scores = 0.0
    sum_sq_scores = 0.0
    
    top_k_df = pd.DataFrame(columns=['smiles', 'score'])

    if os.path.isdir(args.library):
        valid_extensions = ('.csv', '.smi', '.txt')
        files = [os.path.join(args.library, f) for f in os.listdir(args.library) if f.lower().endswith(valid_extensions)]
        print(f"Found {len(files)} files in directory.")
    else:
        files = [args.library]

    for file_path in files:
        print(f"Processing {os.path.basename(file_path)}...")
        
        for mols, smiles_list in stream_library_batches(file_path):
            total_screened += len(mols)
            
            # 1. Generate FAISS vectors for the batch
            X_screen_faiss = generate_faiss_vectors(mols, fp_type=args.fingerprint)
            
            # 2. FAISS similarity search against actives
            D, I = index.search(X_screen_faiss, 1)
            
            # 3. Filter batch based on distance threshold
            mask = D.flatten() < distance_threshold
            
            passed_mols = [mol for i, mol in enumerate(mols) if mask[i]]
            passed_smiles = [smi for i, smi in enumerate(smiles_list) if mask[i]]
            
            total_passed_filter += len(passed_mols)
            
            # 4. Run Random Forest ONLY on compounds that passed the filter
            if len(passed_mols) > 0:
                X_screen_rf = generate_fingerprints(passed_mols, fp_type=args.fingerprint)
                scores = predict_scores(model, X_screen_rf)
                
                # Update running math based only on scored compounds
                sum_scores += np.sum(scores)
                sum_sq_scores += np.sum(scores ** 2)

                batch_df = pd.DataFrame({
                    'smiles': passed_smiles,
                    'score': scores
                })
                
                if top_k_df.empty:
                    top_k_df = batch_df
                else:
                    top_k_df = pd.concat([top_k_df, batch_df], ignore_index=True)
                
                top_k_df = top_k_df.sort_values(by='score', ascending=False).head(args.top_k)

            if total_screened % 100000 == 0:
                print(f"Processed {total_screened} compounds... ({total_passed_filter} passed filter)")
                
            if args.max_compounds and total_screened >= args.max_compounds:
                print(f"Reached limit of {args.max_compounds}. Halting stream.")
                break
                
        if args.max_compounds and total_screened >= args.max_compounds:
            break

    print(f"Screened {total_screened} total compounds. {total_passed_filter} passed FAISS filter.")
    
    if total_passed_filter > 0:
        # Note: Mean and variance are now calculated against total_passed_filter
        mean_score = sum_scores / total_passed_filter
        variance = (sum_sq_scores / total_passed_filter) - (mean_score ** 2)
        std_score = np.sqrt(max(variance, 1e-10)) 
        
        print(f"Post-Filter Mean: {mean_score:.4f} | StdDev: {std_score:.4f}")
        
        z_scores = (top_k_df['score'] - mean_score) / std_score
        top_k_df['z_score'] = z_scores.round(2)
        top_k_df['weighted_score'] = (1 / (1 + np.exp(-(z_scores - 5) / 2))).round(3)
        
        top_k_df = top_k_df.reset_index(drop=True)
        top_k_df['library_rank'] = top_k_df.index + 1
        
        final_df = top_k_df[['smiles', 'score', 'z_score', 'weighted_score', 'library_rank']]
        final_df.to_csv(args.output, index=False)
        print(f"Saved top {len(final_df)} hits to {args.output}")
        end_time = time.perf_counter()
        total_duration = end_time - start_time
        print(f"Total screening time: {total_duration:.2f} seconds.")
        print(f"Throughput: {total_screened / total_duration:.2f} compounds/sec.")
    else:
        final_df = pd.DataFrame(columns=['smiles', 'score', 'z_score', 'weighted_score', 'library_rank'])
        final_df.to_csv(args.output, index=False)
        print("No valid compounds passed the FAISS filter.")

if __name__ == "__main__":
    main()