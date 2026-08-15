from typing import Dict


class PlacementEstimator:

    @staticmethod
    def estimate(student: Dict, predicted_gpa: float) -> dict:
        """
        Estimate placement readiness using academic
        and extracurricular indicators.
        """

        score = 0

        # ----------------------------
        # GPA
        # ----------------------------
        if predicted_gpa >= 16:
            score += 4

        elif predicted_gpa >= 14:
            score += 3

        elif predicted_gpa >= 12:
            score += 2

        elif predicted_gpa >= 10:
            score += 1

        # ----------------------------
        # Previous Failures
        # ----------------------------
        failures = int(student.get("failures", 0))

        if failures == 0:
            score += 2

        elif failures == 1:
            score += 1

        # ----------------------------
        # Internet Access
        # ----------------------------
        if student.get("internet") == "yes":
            score += 1

        # ----------------------------
        # Activities
        # ----------------------------
        if student.get("activities") == "yes":
            score += 1

        # ----------------------------
        # Higher Education Goal
        # ----------------------------
        if student.get("higher") == "yes":
            score += 1

        # ----------------------------
        # Classification
        # ----------------------------
        if score >= 8:

            readiness = "High"
            stars = "★★★★★"

        elif score >= 5:

            readiness = "Moderate"
            stars = "★★★★☆"

        else:

            readiness = "Low"
            stars = "★★☆☆☆"

        return {

            "readiness": readiness,

            "stars": stars,

            "score": score,
        }