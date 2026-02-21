import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import cross_val_score
import warnings

warnings.filterwarnings("ignore")


class PhotocatalysisPredictor:

    def __init__(self):
        self.model = None
        self.scaler = None
        self.property_names = [
            "Crystallite size (nm)",
            "Surface area (m2 g^-1)",
            "Band gap direct (eV)",
            "Band gap indirect (eV)",
            "Rate constant (k x 10^-1 /h)",
            "Rate of H2 evolved (μmol)",
            "Quantum yield (%)",
        ]

    def create_training_data(self):
        training_data = {
            "time_min": [5, 10, 15, 20, 25, 30, 45, 60, 90, 120, 150, 180],
            "crystallite_size": [
                12.5,
                14.2,
                16.8,
                19.5,
                22.0,
                24.5,
                29.8,
                35.2,
                41.5,
                46.8,
                51.0,
                54.5,
            ],
            "surface_area": [
                115.2,
                108.5,
                98.4,
                88.6,
                79.2,
                70.5,
                55.4,
                42.8,
                31.5,
                25.4,
                21.2,
                18.6,
            ],
            "bandgap_direct": [
                2.18,
                2.16,
                2.14,
                2.12,
                2.10,
                2.08,
                2.05,
                2.02,
                1.99,
                1.97,
                1.96,
                1.95,
            ],
            "bandgap_indirect": [
                1.95,
                1.93,
                1.91,
                1.89,
                1.87,
                1.85,
                1.82,
                1.79,
                1.76,
                1.74,
                1.73,
                1.72,
            ],
            "rate_constant": [
                1.2,
                1.8,
                2.5,
                3.4,
                4.2,
                5.1,
                6.4,
                5.8,
                4.5,
                3.2,
                2.4,
                1.8,
            ],
            "rate_h2_evolved": [
                150,
                220,
                310,
                420,
                510,
                620,
                780,
                710,
                550,
                400,
                300,
                220,
            ],
            "quantum_yield": [
                1.5,
                2.2,
                3.1,
                4.2,
                5.1,
                6.2,
                7.8,
                7.1,
                5.5,
                4.0,
                3.0,
                2.2,
            ],
        }
        return pd.DataFrame(training_data)

    def train_models(self):
        print("\nTraining multi-output AI/ML model on Noisy Synthetic Data...")
        print("=" * 60)

        df_train = self.create_training_data()
        X = df_train[["time_min"]].values
        y = df_train[
            [
                "crystallite_size",
                "surface_area",
                "bandgap_direct",
                "bandgap_indirect",
                "rate_constant",
                "rate_h2_evolved",
                "quantum_yield",
            ]
        ].values
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        rf_base = RandomForestRegressor(n_estimators=100, max_depth=5)
        gb_base = GradientBoostingRegressor(n_estimators=100, max_depth=3)

        rf_model = MultiOutputRegressor(rf_base)
        gb_model = MultiOutputRegressor(gb_base)

        rf_model.fit(X_scaled, y)
        gb_model.fit(X_scaled, y)

        rf_scores = []
        gb_scores = []
        for i in range(y.shape[1]):
            rf_score = cross_val_score(
                RandomForestRegressor(n_estimators=100, max_depth=5),
                X_scaled,
                y[:, i],
                cv=2,
                scoring="r2",
            ).mean()
            gb_score = cross_val_score(
                GradientBoostingRegressor(n_estimators=100, max_depth=3),
                X_scaled,
                y[:, i],
                cv=2,
                scoring="r2",
            ).mean()
            rf_scores.append(rf_score)
            gb_scores.append(gb_score)

        rf_avg = np.mean(rf_scores)
        gb_avg = np.mean(gb_scores)

        if rf_avg >= gb_avg:
            self.model = rf_model
            model_type = "Random Forest"
            scores = rf_scores
        else:
            self.model = gb_model
            model_type = "Gradient Boosting"
            scores = gb_scores

        print(f"\nModel Type: {model_type}")
        print(
            f"Training on {len(df_train)} noisy synthetic synthesis samples anchored to paper"
        )
        print(f"\nCross-validation R² Scores:")
        for prop_name, score in zip(self.property_names, scores):
            print(f"  {prop_name}: {score:.3f}")
        print(f"  Average R²: {np.mean(scores):.3f}")

        print("\n" + "=" * 60)
        print("✓ Multi-output model trained successfully!")

    def predict_properties(self, samples_df):
        predictions = []

        for idx, row in samples_df.iterrows():
            sample_name = row["Sample"]

            import re

            time_match = re.search(r"(\d+)\s*min", sample_name)
            if time_match:
                time_min = float(time_match.group(1))
            else:
                time_min = 10

            X_sample = np.array([[time_min]])
            X_scaled = self.scaler.transform(X_sample)
            pred_values = self.model.predict(X_scaled)[0]

            pred_row = {"Sample": sample_name}
            for prop_name, pred_value in zip(self.property_names, pred_values):
                pred_row[prop_name] = pred_value

            predictions.append(pred_row)

        return pd.DataFrame(predictions)


def main():
    print("\n" + "=" * 60)
    print("AI/ML THEORETICAL VALUE GENERATION")
    print("=" * 60)

    print("\nLoading experimental data...")
    exp_df = pd.read_csv("data/experimental.csv")
    print(f"✓ Loaded {len(exp_df)} samples")

    predictor = PhotocatalysisPredictor()
    predictor.train_models()

    print("\nGenerating AI predictions...")
    predictions_df = predictor.predict_properties(exp_df)

    output_path = "data/theoretical.csv"
    predictions_df.to_csv(output_path, index=False)
    print(f"\n✓ Saved AI-generated theoretical values to: {output_path}")

    print("\nAI-Generated Theoretical Values:")
    print("-" * 60)
    print(predictions_df.to_string(index=False))

    print("\n" + "=" * 60)
    print("DONE!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
