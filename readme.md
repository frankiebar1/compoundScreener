# compoundScreener

A high-throughput supervised virtual screening pipeline designed to rank chemical libraries based on learned activity patterns. Utilizes a Random Forest classifier trained on known actives and decoys to identify high-probability hits from compound libraries.

## Usage

`python main.py -a <path_to_actives> -i <path_to_decoys/inactives> -l <path_to_library_folder> -fp <fingerprint_type> -k <top_k> -o <output_file>`

Arguments:
1. -a / --actives: Path to file containing known active compounds.
2. -i / --inactives: Path to file containing decoy/background compounds.
3. -l / --library: Path to screening library file (or folder if split among differnet files).
4. -fp: Fingerprint type (maccs, morgan, mqn, descriptors, morgan_counts).
5. -k: Number of top-scoring hits to return (e.g., 20).
6. -o: Output path for results CSV.
   
## Output interpretation
The output consists of:
1. score: the raw probability given by the rf classifier. Note that in case of very imbalanced datasets (like the example one) it may seem very low, that's why the weighted_score is provided
2. weighted_score: an adaptation of the z-score mapped to values between 0 and 1. Mostly useful when working with small libraries.
3. z_score: The number of standard deviations the compound is above the library mean. Use this for massive libraries (millions of compounds). In large datasets, true hits are extreme statistical outliers (Z > 20), making raw Z-scores the best way to separate top candidates.
4. library_rank: relative rank of the compound within the screened library
## Example dataset run
Example data is provided. The tool will screen a small library of compounds given some active compounds in chlamydia and some decoys generated with DUD•E (https://dude.docking.org/). The top 5 ranking hits are saved to `example_hits.csv`

`python main.py -a example_data/actives.smi -i example_data/decoys.smi -l screening_library -fp maccs -k 5 -o example_hits.csv`

Output:
|smiles|score|weighted_score|library_rank|
| -----|-----|-----|----|
|COc1ccccc1C1Sc2ccc(C(F)(F)F)cc2NC2=C1C(=O)c1ccccc12|0.41|0.984|1|
|O=C(Nc1cccc(-c2nc3ccccc3[nH]2)c1)c1cccc(C(F)(F)F)c1|0.32|0.929|2|
|COc1c2occc2c(OC)c2c(=O)cc(C)oc12|0.29|0.888|3|
|COc1c2occc2cc2ccc(=O)oc12|0.22|0.711|4|
|C=C(C)C1Cc2c(ccc3c2OC2COc4cc(OC)c(OC)cc4C2C3=O)O1|0.2|0.637|5|

Compounds with rank 1 and 2 are known actives and the only known actives within the screening library.
