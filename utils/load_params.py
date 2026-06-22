import yaml
import os

def load_params(dataset_name: str = None, filepath: str = "configs/best_params.yaml"):
    """
    Load parameters from a YAML file.

    Args:
        dataset_name: Dataset name. If None, returns all parameters.
        filepath: Path to the YAML file.

    Returns:
        Parameter dict for the specified dataset, or all parameters dict.
    """
    if not os.path.exists(filepath):
        print(f"File {filepath} does not exist")
        return {} if dataset_name is None else None

    with open(filepath, 'r', encoding='utf-8') as f:
        all_params = yaml.safe_load(f) or {}

    if dataset_name is None:
        return all_params
    else:
        return all_params.get(dataset_name)

if __name__ == "__main__":
    # Example usage
    # Load parameters for a specific dataset
    assistments_params = load_params("assistments09", "configs/best_params.yaml")
    print("assistments09 params:", assistments_params)

    # Load all dataset parameters
    all_params = load_params("assistments09", filepath="configs/best_params.yaml")
    print("\nAll params:", all_params)
