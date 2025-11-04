import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_eda(df, output_dir="plots"):
    # Create plots folder
    os.makedirs(output_dir, exist_ok=True)

    # ======================================
    # 1. Age Distribution Histogram
    # ======================================
    plt.figure(figsize=(8, 5))
    df["age"].hist()
    plt.title("Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Count")
    plt.savefig(f"{output_dir}/1_age_distribution.png")
    plt.show()

    # ======================================
    # 2. Balance Boxplot
    # ======================================
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df["balance"])
    plt.title("Balance Distribution (Boxplot)")
    plt.savefig(f"{output_dir}/2_balance_boxplot.png")
    plt.show()

    # ======================================
    # 3. Deposit Count (Target Variable)
    # ======================================
    plt.figure(figsize=(6, 5))
    sns.countplot(x=df["deposit"])
    plt.title("Deposit Count (Yes / No)")
    plt.savefig(f"{output_dir}/3_deposit_count.png")
    plt.show()

    # ======================================
    # 4. Job Distribution (Top 10)
    # ======================================
    plt.figure(figsize=(10, 6))
    df["job"].value_counts().head(10).plot(kind="bar")
    plt.title("Top 10 Job Categories")
    plt.xlabel("Job Type")
    plt.ylabel("Count")
    plt.savefig(f"{output_dir}/4_job_top10.png")
    plt.show()

    # ======================================
    # 5. Education Level Distribution
    # ======================================
    plt.figure(figsize=(8, 5))
    sns.countplot(y=df["education"])
    plt.title("Education Level Distribution")
    plt.savefig(f"{output_dir}/5_education_distribution.png")
    plt.show()

    # ======================================
    # 6. Age vs Balance Scatter Plot
    # ======================================
    plt.figure(figsize=(8, 5))
    plt.scatter(df["age"], df["balance"], alpha=0.5)
    plt.title("Age vs Balance")
    plt.xlabel("Age")
    plt.ylabel("Balance")
    plt.savefig(f"{output_dir}/6_age_vs_balance.png")
    plt.show()

    print("\n✅ EDA complete. All 6 plots saved in:", output_dir)
