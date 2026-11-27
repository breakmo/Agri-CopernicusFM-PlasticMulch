"""Factory helpers to instantiate Agri-CopernicusFM models and datasets."""

from models import AgriCopernicusFMModel

model_registry = {
    "agri_copernicusfm": AgriCopernicusFMModel,
}

try:
    from datasets.custom_fuzzy_regression_wrapper import CustomFuzzyRegressionDatasetWrapper
    dataset_registry = {
        "custom_fuzzy_regression": CustomFuzzyRegressionDatasetWrapper,
    }
except ImportError:
    dataset_registry = {}


def create_dataset(config_data):
    dataset_type = config_data.dataset_type
    dataset_class = dataset_registry.get(dataset_type)
    if dataset_class is None:
        raise ValueError(f"Dataset type '{dataset_type}' not found.")
    return dataset_class(config_data).create_dataset()


def create_model(args, config_model, dataset_config=None):
    model_name = config_model.model_type
    model_class = model_registry.get(model_name)
    if model_class is None:
        raise ValueError(f"Model type '{model_name}' not found.")
    return model_class(args, config_model, dataset_config)
