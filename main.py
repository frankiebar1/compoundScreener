import os
import argparse
import numpy as np
import pandas as pd
from rdkit import Chem
from src.utils import load_smiles, generate_fingerprints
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

    print(f"Screening library")
    
    # global statistics
    total_screened = 0
    sum_scores = 0.0
    sum_sq_scores = 0.0
    
    # initialize df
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
            
            X_screen = generate_fingerprints(mols, fp_type=args.fingerprint)
            scores = predict_scores(model, X_screen)
            
            # update running math
            sum_scores += np.sum(scores)
            sum_sq_scores += np.sum(scores ** 2)
            total_screened += len(scores)

            # print progress every 100,000 compounds
            if total_screened % 100000 == 0:
                print(f"Processed {total_screened} compounds...")
            
            batch_df = pd.DataFrame({
                'smiles': smiles_list,
                'score': scores
            })
            
            # combines all chunked results safely to avoid Pandas warning
            if top_k_df.empty:
                top_k_df = batch_df
            else:
                top_k_df = pd.concat([top_k_df, batch_df], ignore_index=True)
            
            # sort by score and keep the top k hits
            top_k_df = top_k_df.sort_values(by='score', ascending=False).head(args.top_k)

            # check for early stopping
            if args.max_compounds and total_screened >= args.max_compounds:
                print(f"Reached requested limit of {args.max_compounds} compounds. Halting stream.")
                break
                
        # break outer file loop if limit reached
        if args.max_compounds and total_screened >= args.max_compounds:
            break

    print(f"Screened {total_screened} total compounds.")
    
    if total_screened > 0:
        # global statistics
        mean_score = sum_scores / total_screened
        variance = (sum_sq_scores / total_screened) - (mean_score ** 2)
        std_score = np.sqrt(max(variance, 1e-10)) 
        
        print(f"Library Mean: {mean_score:.4f} | StdDev: {std_score:.4f}")
        
        # calculate both z-score and weighted score
        z_scores = (top_k_df['score'] - mean_score) / std_score
        top_k_df['z_score'] = z_scores.round(2)
        top_k_df['weighted_score'] = (1 / (1 + np.exp(-(z_scores - 5) / 2))).round(3)
        
        # sort by score
        top_k_df = top_k_df.reset_index(drop=True)
        
        # rank
        top_k_df['library_rank'] = top_k_df.index + 1
        final_df = top_k_df[['smiles', 'score', 'z_score', 'weighted_score', 'library_rank']]
        
        final_df.to_csv(args.output, index=False)
        print(f"Saved top {len(final_df)} hits to {args.output}")
    else:
        final_df = pd.DataFrame(columns=['smiles', 'score', 'z_score', 'weighted_score', 'library_rank'])
        final_df.to_csv(args.output, index=False)
        print("No valid compounds were found in the library.")

if __name__ == "__main__":
    main()