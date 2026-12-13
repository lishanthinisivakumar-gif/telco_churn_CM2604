"""Exploratory data analysis."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from data import OUT, load_data


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=150)
    plt.close()


def main():
    OUT.mkdir(exist_ok=True)
    df = load_data()
    print("Shape:", df.shape)
    print("Missing values:\n", df.isna().sum()[lambda s: s > 0])
    print("Class distribution:\n", df["Churn"].value_counts(normalize=True))
    df.describe().to_csv(OUT / "numeric_summary.csv")

    sns.countplot(data=df, x="Churn")
    plt.title("Class distribution (1 = churned)")
    save("class_distribution")

    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        sns.histplot(data=df, x=col, hue="Churn", stat="density",
                     common_norm=False, element="step")
        plt.title(f"{col} by churn")
        save(f"dist_{col}")

    for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                "OnlineSecurity", "SeniorCitizen", "gender"]:
        rate = df.groupby(col)["Churn"].mean().sort_values()
        print(f"\nChurn rate by {col}:\n{rate.round(3)}")
        rate.plot.barh()
        plt.xlabel("Churn rate")
        plt.title(f"Churn rate by {col}")
        save(f"rate_{col}")

    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation of numeric variables")
    save("correlation")


if __name__ == "__main__":
    main()
