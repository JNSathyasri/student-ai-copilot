from typing import Dict


class BurnoutEstimator:

    @staticmethod
    def estimate(student: Dict) -> dict:
        """
        Estimate student burnout risk based on lifestyle
        and academic workload.
        """

        score = 0

        # ----------------------------
        # Study Time
        # ----------------------------
        study = int(student.get("studytime", 2))

        if study >= 4:
            score += 3
        elif study == 3:
            score += 2

        # ----------------------------
        # Failures
        # ----------------------------
        failures = int(student.get("failures", 0))

        score += failures * 2

        # ----------------------------
        # Absences
        # ----------------------------
        absences = int(student.get("absences", 0))

        if absences > 20:
            score += 3
        elif absences > 10:
            score += 2
        elif absences > 5:
            score += 1

        # ----------------------------
        # Health
        # ----------------------------
        health = int(student.get("health", 3))

        if health <= 2:
            score += 2
        elif health == 3:
            score += 1

        # ----------------------------
        # Social Activity
        # ----------------------------
        goout = int(student.get("goout", 3))

        if goout <= 2:
            score += 1

        # ----------------------------
        # Final Classification
        # ----------------------------
        if score >= 8:
            risk = "High"

        elif score >= 5:
            risk = "Medium"

        else:
            risk = "Low"

        return {
            "risk": risk,
            "score": score,
        }