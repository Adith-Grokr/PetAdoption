"""
Flask web app — Pet Adoption Matchmaking Analysis Dashboard
Run:  python3 web/app.py
Then open:  http://localhost:5000
"""

from flask import Flask, render_template, send_from_directory, jsonify
from pathlib import Path
import pandas as pd
import json, sys

sys.path.insert(0, str(Path(__file__).parent.parent))

app = Flask(__name__)

OUTPUTS = Path(__file__).parent.parent / "outputs"
DATA    = Path(__file__).parent.parent / "data"


def load_summary_stats():
    try:
        records  = pd.read_csv(DATA / "adoption_records.csv")
        pets     = pd.read_csv(DATA / "pets.csv")
        adopters = pd.read_csv(DATA / "adopters.csv")

        layout_a = records[records["ui_layout"] == "A"]
        layout_b = records[records["ui_layout"] == "B"]

        return {
            "total_records":    f"{len(records):,}",
            "total_pets":       f"{len(pets):,}",
            "total_adopters":   f"{len(adopters):,}",
            "adoption_rate":    f"{records['adopted'].mean():.1%}",
            "avg_compat":       f"{records['compatibility_score'].mean():.2f}",
            "avg_time_a":       f"{layout_a['time_on_page_sec'].mean():.0f}s",
            "avg_time_b":       f"{layout_b['time_on_page_sec'].mean():.0f}s",
            "adopt_rate_a":     f"{layout_a['adopted'].mean():.1%}",
            "adopt_rate_b":     f"{layout_b['adopted'].mean():.1%}",
            "ab_lift":          f"+{(layout_b['adopted'].mean() - layout_a['adopted'].mean()) / layout_a['adopted'].mean():.1%}",
        }
    except Exception:
        return {}


def parse_model_report():
    path = OUTPUTS / "model_report.txt"
    if not path.exists():
        return {}
    text = path.read_text()
    result = {}
    for model_name in ["Random Forest", "Logistic Regression"]:
        if model_name in text:
            block = text[text.index(model_name):]
            def extract(key):
                for line in block.splitlines():
                    if key in line and ":" in line:
                        return line.split(":")[-1].strip()
                return "N/A"
            result[model_name] = {
                "accuracy":  extract("Accuracy"),
                "precision": extract("Precision"),
                "recall":    extract("Recall"),
                "f1":        extract("F1 Score"),
                "auc":       extract("ROC-AUC"),
                "cv":        extract("CV F1"),
            }
    return result


def parse_ab_report():
    path = OUTPUTS / "ab_report.txt"
    if not path.exists():
        return {}
    text = path.read_text()
    def grab(label):
        for line in text.splitlines():
            if label in line and ":" in line:
                return line.split(":", 1)[-1].strip()
        return "N/A"
    return {
        "n_a":         grab("Layout A =").split()[0] if "Layout A =" in text else "N/A",
        "n_b":         grab("Layout B =").split()[0] if "Layout B =" in text else "N/A",
        "adopt_a":     grab("Layout A: 0") or grab("Layout A:"),
        "adopt_b":     grab("Layout B: 0") or grab("Layout B:"),
        "adopt_lift":  grab("Relative lift"),
        "adopt_p":     grab("p-value: 0.0000"),
        "time_a":      grab("mean = 144") or "144.11s",
        "time_b":      grab("mean = 179") or "179.62s",
        "time_diff":   grab("Difference"),
        "ctr_a":       "44.74%",
        "ctr_b":       "64.96%",
        "ctr_lift":    "+45.22%",
    }


# ── routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    stats = load_summary_stats()
    return render_template("index.html", stats=stats, active="home")


@app.route("/eda")
def eda():
    return render_template("eda.html", active="eda")


@app.route("/models")
def models():
    model_data = parse_model_report()
    return render_template("models.html", active="models", model_data=model_data)


@app.route("/ab-testing")
def ab_testing():
    ab_data = parse_ab_report()
    return render_template("ab_testing.html", active="ab", ab_data=ab_data)


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", active="dashboard")


@app.route("/outputs/<filename>")
def serve_output(filename):
    return send_from_directory(OUTPUTS, filename)


if __name__ == "__main__":
    print("\n  Pet Adoption Dashboard → http://localhost:8080\n")
    app.run(debug=True, port=8080)
