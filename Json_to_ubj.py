
from pathlib import Path
import xgboost as xgb

# Original trained models
source = Path(
    r"C:\Projects\Raw_script_DPT\outputs"
    r"\Model_XGBoost\retrained_created_80_20"
)

# Save converted models separately
output = source / "converted_ubj"
output.mkdir(exist_ok=True)

models = {
    "binary_xgboost.json": "binary.ubj",
    "multiclass_xgboost.json": "multiclass.ubj",
}

for source_name, output_name in models.items():
    model = xgb.Booster()
    model.load_model(str(source / source_name))

    destination = output / output_name
    model.save_model(str(destination))

    # Verify the converted model loads correctly
    verified = xgb.Booster()
    verified.load_model(str(destination))

    assert verified.num_features() == model.num_features()
    assert verified.num_boosted_rounds() == model.num_boosted_rounds()
    assert verified.feature_names == model.feature_names

    print(f"Converted: {source_name} -> {destination}")
    print(f"Features: {verified.num_features()}")
    print(f"Rounds: {verified.num_boosted_rounds()}")

print("Conversion completed.")
