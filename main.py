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
    parser.add_argument("-o", "--output", required=True, help="Output CSV file")
    return parser.parse_args()

def process_file(file_path, model, args):
    """
    Loads and screens a file in the screening library
    """
    mols = load_smiles(file_path)
    if not mols:
        return pd.DataFrame(), 0

    X_screen = generate_fingerprints(mols, fp_type=args.fingerprint)
    scores = predict_scores(model, X_screen)

    df = pd.DataFrame({
        'smiles': [Chem.MolToSmiles(mol) for mol in mols],
        'score': scores
    })
    
    return df, len(mols)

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
    all_results = []
    total_screened = 0

    if os.path.isdir(args.library):
        valid_extensions = ('.csv', '.smi', '.txt')
        files = [os.path.join(args.library, f) for f in os.listdir(args.library) if f.lower().endswith(valid_extensions)]
        print(f"Found {len(files)} files in directory.")

        for file_path in files:
            print(f"Processing {os.path.basename(file_path)}...")
            chunk_df, chunk_size = process_file(file_path, model, args)
            all_results.append(chunk_df)
            total_screened += chunk_size
    else:
        chunk_df, chunk_size = process_file(args.library, model, args)
        all_results.append(chunk_df)
        total_screened += chunk_size

    # combines all chunked results
    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        
        # global statistics
        mean_score = final_df['score'].mean()
        std_score = final_df['score'].std()
        
        # z score calculation and adaption
        z_scores = (final_df['score'] - mean_score) / std_score
        final_df['weighted_score'] = (1 / (1 + np.exp(-(z_scores - 5) / 2))).round(3)
        
        # sort by score
        final_df = final_df.sort_values(by='score', ascending=False).reset_index(drop=True)
        
        # rank
        final_df['library_rank'] = final_df.index + 1
        final_df = final_df[['smiles', 'score', 'weighted_score', 'library_rank']]
        
        # keep the top k hits
        final_df = final_df.head(args.top_k)
    else:
        final_df = pd.DataFrame(columns=['smiles', 'score', 'weighted_score', 'library_rank'])

    final_df.to_csv(args.output, index=False)
    print(f"Screened {total_screened} total compounds.")
    print(f"Library Mean: {mean_score:.4f} | StdDev: {std_score:.4f}")
    print(f"Saved top {len(final_df)} hits to {args.output}")

if __name__ == "__main__":
    main()