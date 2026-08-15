from pathlib import Path

from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.predictor import Predictor
from src.shap_explainer import SHAPExplainer
from src.study_plan import StudyPlanner
from src.report_generator import ReportGenerator

print("Loading dataset...")

loader = DataLoader()

df = loader.load_csv(
    Path("data/raw/student_math.csv")
)

df = FeatureEngineer.transform(df)

# Use first student as sample
student_df = df.drop(columns=["g3"]).head(1)

print("Running Predictor...")

predictor = Predictor()

prediction = predictor.predict(student_df)

predicted_gpa = prediction["prediction"]

print("Running SHAP...")

explainer = SHAPExplainer()

explainer.explain(student_df)

top_features = explainer.get_top_features()

print("Generating Study Plan...")

planner = StudyPlanner()

study = planner.generate(
    student_df,
    career_goal="AI Engineer",
)

study_plan = study["study_plan"]

print("Generating PDF...")

generator = ReportGenerator()

pdf = generator.generate(
    student_df,
    predicted_gpa,
    top_features,
    study_plan,
)

print("\nSUCCESS!")
print(pdf)